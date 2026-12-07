# Copyright 2026 D-Wave
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import inspect

import pytest
from pytest_mock import MockerFixture

import dwave.gate.implementations
from dwave.gate.qcdl import (
    QCDLModule,
    QCDLUserError,
    Register,
    Scope,
    operations,
    procedure,
    qcdl,
)
from dwave.gate.qcdl.operations import AngleType, ProbabilityType
from dwave.gate.qcdl.models import QCDLStatement

available_operations = [
    name
    for name, obj in inspect.getmembers(operations, inspect.isfunction)
    if obj.__module__ == operations.__name__ and not name.startswith("_")
]


def test_basis_gates():
    basis_gates = {"rz", "x", "sx", "rzz", "cz"}
    assert basis_gates.issubset(set(available_operations))


@pytest.mark.parametrize("op_name", available_operations)
def test_operations(op_name):
    f = getattr(operations, op_name)
    sig = inspect.signature(f)
    num_qubits = sum(
        [
            1
            for parameter in sig.parameters.values()
            if parameter.annotation == QCDLModule
        ]
    )

    assert num_qubits in [1, 2]
    num_angles = sum(
        [
            1
            for parameter in sig.parameters.values()
            if parameter.annotation == AngleType
        ]
    )

    num_registers = sum(
        [
            1
            for parameter in sig.parameters.values()
            if parameter.annotation in [Register, Register | None]
        ]
    )

    # probabilities have defaults, so the call below leaves them out but the
    # statement still records them, as a keyword
    num_probabilities = sum(
        [
            1
            for parameter in sig.parameters.values()
            if parameter.annotation == ProbabilityType
        ]
    )

    if num_angles or num_registers:
        assert bool(num_angles) != bool(num_registers)

    if op_name in ["measure", "mced"]:
        assert num_registers == 1
    else:
        assert num_registers == 0

    @qcdl(5)
    def main(**kwargs):
        qubits = list(kwargs.values())
        sc = Scope(*qubits)
        angles = [0.1] * num_angles
        for idx in range(3):
            kwargs = (
                dict(register=sc.Register(name=f"reg{idx}"))
                if num_registers == 1
                else {}
            )
            f(*qubits[:num_qubits], *angles, **kwargs)

    qcdl_dict = main().model_dump(exclude_unset=True)

    for stmt in qcdl_dict["program"]["statements"]:
        statement = QCDLStatement.model_validate(stmt)
        if statement.op == op_name:
            break
        if op_name in ["sy", "sydg"]:
            assert statement.op == "ry"
            break
    else:
        raise ValueError(f"couldn't find {op_name}")
    assert statement.op == op_name or (
        op_name in ["sy", "sydg"] and statement.op == "ry"
    )
    assert [m.name for m in statement.modules if m.is_qubit] == [
        f"q{i}" for i in range(num_qubits)
    ]
    assert len(statement.non_module_args) == num_angles or (
        op_name in ["sy", "sydg"] and len(statement.non_module_args) == 1
    )
    if num_registers:
        assert "register" in statement.kwargs
    if num_probabilities:
        assert "probability" in statement.kwargs


def _count_annotated(op_name, annotation):
    parameters = inspect.signature(getattr(operations, op_name)).parameters.values()
    return sum(1 for parameter in parameters if parameter.annotation == annotation)


def _qubit_parameters(op_name):
    parameters = inspect.signature(getattr(operations, op_name)).parameters.values()
    return [p for p in parameters if p.annotation == QCDLModule]


# Operations whose qubits are separate roles, so they have to be distinct.
two_qubit_operations = [
    name
    for name in available_operations
    if len([p for p in _qubit_parameters(name) if p.kind is not p.VAR_POSITIONAL]) == 2
]

# Operations taking a set of qubits, where naming one twice is harmless.
variadic_qubit_operations = [
    name
    for name in available_operations
    if any(p.kind is p.VAR_POSITIONAL for p in _qubit_parameters(name))
]


def test_module_only_exports_operations():
    """``import *`` should bring in operations, not our imports."""
    namespace = {}
    exec("from dwave.gate.qcdl.operations import *", namespace)
    exported = set(namespace) - {"__builtins__"}

    assert exported == set(operations.__all__)
    assert set(available_operations) <= exported
    for leaked in ("np", "implementations", "inspect", "functools", "Sequence"):
        assert leaked not in exported


def test_all_lists_every_operation():
    assert sorted(operations.__all__) == sorted(
        available_operations + ["AngleType", "ProbabilityType"]
    )


@pytest.mark.parametrize("op_name", ["leak", "seep"])
@pytest.mark.parametrize("probability", [0, 0.25, 1])
def test_probability_is_recorded(op_name, probability):
    @qcdl(1)
    def main(q0):
        getattr(operations, op_name)(q0, probability)

    statements = main().model_dump(exclude_unset=True)["program"]["statements"]
    statement = QCDLStatement.model_validate(statements[-1])
    assert statement.op == op_name
    # the service reads the probability only as a keyword; a positional one
    # is silently dropped and the default of 1.0 applies
    assert statement.non_module_args == []
    assert statement.kwargs == {"probability": probability}


@pytest.mark.parametrize("op_name", ["leak", "seep"])
def test_default_probability_is_recorded(op_name):
    @qcdl(1)
    def main(q0):
        getattr(operations, op_name)(q0)

    statements = main().model_dump(exclude_unset=True)["program"]["statements"]
    statement = QCDLStatement.model_validate(statements[-1])
    assert statement.non_module_args == []
    assert statement.kwargs == {"probability": 1.0}


@pytest.mark.parametrize("op_name", ["leak", "seep"])
def test_probability_can_be_passed_by_keyword(op_name):
    @qcdl(1)
    def main(q0):
        getattr(operations, op_name)(q0, probability=0.25)

    statements = main().model_dump(exclude_unset=True)["program"]["statements"]
    statement = QCDLStatement.model_validate(statements[-1])
    assert statement.non_module_args == []
    assert statement.kwargs == {"probability": 0.25}


@pytest.mark.parametrize("op_name", ["leak", "seep"])
@pytest.mark.parametrize("probability", [-0.1, 1.5, "half", None])
def test_invalid_probability_is_rejected(op_name, probability):
    @qcdl(1)
    def main(q0):
        getattr(operations, op_name)(q0, probability)

    with pytest.raises(QCDLUserError, match="'probability' must be a number"):
        main()


def test_reset_is_an_importable_operation():
    """``q0.reset()`` works only through __getattr__, so it has no signature."""
    assert callable(operations.reset)
    assert operations.reset.__doc__
    assert list(inspect.signature(operations.reset).parameters) == ["qubit"]


def test_reset_matches_the_statement_getattr_produces():
    """The operation must be an alias for what the guide teaches, not a variant."""

    @qcdl(1)
    def with_operation(q0):
        operations.x(q0)
        operations.reset(q0)
        operations.measure(q0)

    @qcdl(1)
    def with_getattr(q0):
        operations.x(q0)
        q0.reset()
        operations.measure(q0)

    assert with_operation().model_dump() == with_getattr().model_dump()


@pytest.mark.parametrize("op_name", available_operations)
def test_operations_reject_a_non_qubit(op_name):
    """Without this the failure is an AttributeError naming ``procedure``."""
    f = getattr(operations, op_name)
    num_qubits = _count_annotated(op_name, QCDLModule)
    num_angles = _count_annotated(op_name, AngleType)
    needs_register = op_name in ("measure", "mced")

    @qcdl(2)
    def main(q0, q1):
        args = [5] + [q1] * (num_qubits - 1) + [0.1] * num_angles
        kwargs = dict(register=q0.Register(name="reg")) if needs_register else {}
        f(*args, **kwargs)

    with pytest.raises(QCDLUserError, match="must be a qubit"):
        main()


@pytest.mark.parametrize("value", [5, "q0", None, 3.14, [1]])
def test_non_qubit_error_names_the_parameter_and_the_type(value):
    @qcdl(1)
    def main(q0):
        operations.h(value)

    with pytest.raises(QCDLUserError) as cm:
        main()
    message = str(cm.value)
    assert "h() parameter 'qubit'" in message
    assert type(value).__name__ in message


@pytest.mark.parametrize("op_name", two_qubit_operations)
def test_two_qubit_operations_need_distinct_qubits(op_name):
    """``cx(q0, q0)`` used to build cleanly and fail only at the service."""
    f = getattr(operations, op_name)
    num_angles = _count_annotated(op_name, AngleType)

    @qcdl(2)
    def main(q0, q1):
        f(q0, q0, *[0.1] * num_angles)

    with pytest.raises(QCDLUserError, match="needs distinct qubits"):
        main()


@pytest.mark.parametrize("op_name", two_qubit_operations)
def test_two_qubit_operations_accept_distinct_qubits(op_name):
    f = getattr(operations, op_name)
    num_angles = _count_annotated(op_name, AngleType)

    @qcdl(2)
    def main(q0, q1):
        f(q0, q1, *[0.1] * num_angles)

    assert main().program.statements[0].op in (op_name, "ry")


@pytest.mark.parametrize("op_name", variadic_qubit_operations)
def test_repeated_qubit_is_allowed_where_it_is_harmless(op_name):
    """A ``*qubits`` parameter is a set, so naming one twice is benign.

    This is the other half of the rule ``_validate_qubit_args`` derives from the
    signature: only *named* qubit parameters are separate roles.
    """
    f = getattr(operations, op_name)

    @qcdl(2)
    def main(q0, q1):
        f(q0, q1, q0)

    assert [s.op for s in main().program.statements] == [op_name]


@pytest.mark.parametrize("op_name", variadic_qubit_operations)
def test_variadic_operations_need_a_qubit(op_name):
    """``*qubits`` binds to nothing, so python raises no arity error for it.

    The empty call used to reach the operation and fail with an ``IndexError``.
    """
    f = getattr(operations, op_name)

    @qcdl(1)
    def main(q0):
        f()

    with pytest.raises(QCDLUserError, match="needs at least one qubit"):
        main()


@pytest.mark.parametrize("op_name", variadic_qubit_operations)
def test_variadic_operations_accept_a_single_qubit(op_name):
    f = getattr(operations, op_name)

    @qcdl(1)
    def main(q0):
        f(q0)

    assert [s.op for s in main().program.statements] == [op_name]


def test_variadic_and_two_qubit_operations_are_disjoint_and_complete():
    """Every multi-qubit operation falls under exactly one half of the rule."""
    assert set(two_qubit_operations).isdisjoint(variadic_qubit_operations)
    assert set(variadic_qubit_operations) == {"barrier", "initialize"}
    assert "cx" in two_qubit_operations and "swap" in two_qubit_operations


def test_every_operation_validates_its_arguments():
    """A new operation must not be able to skip the check by omitting a kwarg."""
    for name in available_operations:
        assert hasattr(getattr(operations, name), "__wrapped__"), name


def test_validation_does_not_change_the_arity_error():
    """A wrong number of arguments still reports against the real signature."""

    @qcdl(1)
    def main(q0):
        operations.cx(q0)

    with pytest.raises(TypeError, match="target_qubit"):
        main()


def test_operations_keep_their_metadata():
    """The validation wrapper must not hide the signature or docs from sphinx."""
    for name in available_operations:
        f = getattr(operations, name)
        assert f.__name__ == name
        assert f.__doc__, name
        assert f.__module__ == operations.__name__


@pytest.mark.parametrize("mirror", [True, False])
def test_measure_register(mirror, mocker: MockerFixture):
    @qcdl(10)
    def main(**kwargs):
        qubits = list(kwargs.values())
        scope = Scope(*qubits)
        register = scope.Register()
        operations.measure(qubit=qubits[0], register=register, mirror=mirror)

    spy = mocker.spy(dwave.gate.implementations, "mirror_measurement_register")
    _ = main().model_dump(exclude_unset=True)
    assert spy.called == mirror


def test_measure_passes_kwargs_through():
    @qcdl(1)
    def main(q0):
        operations.measure(q0, extra_option=2)

    dump = str(main().model_dump(exclude_unset=True))
    assert "extra_option" in dump


def test_initialize_passes_kwargs_through():
    @qcdl(1)
    def main(q0):
        operations.initialize(q0, extra_option=1)

    dump = str(main().model_dump(exclude_unset=True))
    assert "extra_option" in dump


def test_operations_without_kwargs():
    """No kwargs given should not add anything."""

    @qcdl(1)
    def main(q0):
        operations.initialize(q0)
        operations.measure(q0)

    assert "extra_option" not in str(main().model_dump(exclude_unset=True))


@pytest.mark.parametrize("mirror", [True, False])
def test_mced_register(mirror, mocker: MockerFixture):
    @qcdl(10)
    def main(**kwargs):
        qubits = list(kwargs.values())
        scope = Scope(*qubits)
        register = scope.Register()
        operations.mced(qubit=qubits[0], register=register, mirror=mirror)

    spy = mocker.spy(dwave.gate.implementations, "mirror_bool_register")
    _ = main().model_dump(exclude_unset=True)
    assert spy.called == mirror


@pytest.mark.parametrize("op_name", ["leak", "seep"])
@pytest.mark.parametrize(
    "args, kwargs", [((), {}), ((0.25,), {}), ((), {"probability": 0.25})]
)
def test_method_form_matches_operation(op_name, args, kwargs):
    """``q0.leak(p)`` must record what ``leak(q0, p)`` does, keyword and all."""

    @qcdl(1)
    def with_operation(q0):
        getattr(operations, op_name)(q0, *args, **kwargs)

    @qcdl(1)
    def with_method(q0):
        getattr(q0, op_name)(*args, **kwargs)

    def statements(program):
        return program.model_dump(exclude_unset=True)["program"]["statements"]

    assert statements(with_method()) == statements(with_operation())


@pytest.mark.parametrize("op_name", ["leak", "seep"])
@pytest.mark.parametrize("probability", [-0.1, 1.5, "half", None])
def test_method_form_rejects_invalid_probability(op_name, probability):
    @qcdl(1)
    def main(q0):
        getattr(q0, op_name)(probability)

    with pytest.raises(QCDLUserError, match="'probability' must be a number"):
        main()
