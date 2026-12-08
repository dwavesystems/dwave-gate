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

"""API for gates and measurements.

Because the transpiler used by both the compiler and the simulator is
implemented using `Qiskit <https://www.ibm.com/quantum/qiskit>`_, all
`QuantumCircuit <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.QuantumCircuit>`_
gates are supported.

The examples below illustrate operations.

Examples:
    This example uses the :mod:`~dwave.gate.qcdl.operations` API to add gates and
    measurements to a procedure.

    .. testcode::

        from dwave.gate.qcdl import qcdl
        from dwave.gate.qcdl.operations import cx, h, measure

        @qcdl()
        def operations_api(q0, q1):
            h(q0)
            cx(q0, q1)
            measure(q0)
            measure(q1)

        qcdl_program = operations_api()

    This example is equivalent to the above example.

    .. testcode::

        from dwave.gate.qcdl import qcdl

        @qcdl()
        def qcdl_module_methods(q0, q1):
            q0.h()
            q0.cx(q1)
            q0.measure()
            q1.measure()

        qcdl_program = qcdl_module_methods()
"""

import functools
import inspect
from collections.abc import Callable
from typing import Annotated, Any, TypeAlias, TypeVar

import numpy as np
from pydantic import Field, TypeAdapter, ValidationError

from .. import implementations
from .components import QCDLModule
from .exceptions import QCDLUserError
from .registers import FixedPointRegister, Register

AngleType: TypeAlias = float | FixedPointRegister
ProbabilityType: TypeAlias = Annotated[float, Field(ge=0.0, le=1.0)]

_probability_adapter = TypeAdapter(ProbabilityType)

__all__ = [
    "AngleType",
    "ProbabilityType",
    "barrier",
    "cp",
    "crx",
    "cry",
    "crz",
    "cu",
    "cx",
    "cy",
    "cz",
    "h",
    "initialize",
    "leak",
    "mced",
    "measure",
    "p",
    "reset",
    "rx",
    "rxx",
    "ry",
    "ryy",
    "rz",
    "rzz",
    "s",
    "sdg",
    "seep",
    "swap",
    "sx",
    "sxdg",
    "sy",
    "sydg",
    "t",
    "tdg",
    "u",
    "x",
    "y",
    "z",
]

_Operation = TypeVar("_Operation", bound=Callable[..., None])


def _is_qubit(value: Any) -> bool:
    """Whether ``value`` can carry a QCDL instruction.

    A machine may supply its own module type rather than a
    :class:`~dwave.gate.qcdl.QCDLModule`, so this also accepts anything that
    identifies itself as a QCDL module.
    """
    if isinstance(value, QCDLModule):
        return True
    return getattr(value, "_is_qcdl_module", False) is True


def _validate_qubit_args(operation: _Operation) -> _Operation:
    """Check the qubit arguments of an operation before it is recorded.

    Without this, a non-qubit argument surfaces much later as an
    ``AttributeError`` naming an internal attribute, and a two-qubit gate given
    the same qubit twice builds cleanly and is only rejected by the service.

    Whether the qubits have to be distinct follows from the signature: each
    named qubit parameter is a separate role in the operation, so two of them
    may not be the same module, whereas a ``*qubits`` parameter is a set of
    qubits to act on, where a repeat is harmless.

    A ``*qubits`` parameter also binds happily to nothing at all, so Python
    raises no arity error for it and the empty call fails later with an
    ``IndexError``; an operation with one is therefore also checked for having
    been given a qubit.

    Args:
        operation: The operation to wrap.

    Returns:
        The operation, wrapped in its argument check.
    """
    signature = inspect.signature(operation)
    names: list[str] = []
    variadic_name: str | None = None
    for name, parameter in signature.parameters.items():
        if parameter.annotation is not QCDLModule:
            continue
        if parameter.kind is parameter.VAR_POSITIONAL:
            # only one is possible
            variadic_name = name
        else:
            names.append(name)

    distinct = len(names) > 1

    @functools.wraps(operation)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            # let python report the arity error against the real signature
            return operation(*args, **kwargs)

        qubits = [
            (name, bound.arguments[name]) for name in names if name in bound.arguments
        ]
        if variadic_name is not None:
            qubits += [
                (f"{variadic_name}[{index}]", qubit)
                for index, qubit in enumerate(bound.arguments.get(variadic_name, ()))
            ]

        _check_qubit_args(
            operation.__name__,
            qubits,
            distinct=distinct,
            required=variadic_name is not None,
        )
        return operation(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def _check_qubit_args(
    op: str,
    qubits: list[tuple[str, Any]],
    distinct: bool = False,
    required: bool = False,
) -> None:
    """Validate the qubit arguments collected for operation ``op``.

    Args:
        op: Name of the operation, used in error messages.
        qubits: Pairs of parameter name and the value passed for it.
        distinct: If True, require every qubit to be a different module.
        required: If True, require at least one qubit.

    Raises:
        :exception:`~dwave.gate.qcdl.exceptions.QCDLUserError`: If no qubit is
            given and ``required``, if an argument is not a qubit, or if
            ``distinct`` and a qubit is repeated.
    """
    if required and not qubits:
        raise QCDLUserError(
            f"{op}() needs at least one qubit to act on, but none were given"
        )

    for name, value in qubits:
        if not _is_qubit(value):
            raise QCDLUserError(
                f"{op}() parameter {name!r} must be a qubit, not"
                f" {type(value).__name__} ({value!r}); the qcdl decorator passes"
                f" the qubits of a circuit in as its q0, q1, ... arguments"
            )

    if not distinct:
        return

    used: dict[str, str] = {}
    for name, value in qubits:
        module = value.qcdl_module_name
        if module in used:
            raise QCDLUserError(
                f"{op}() needs distinct qubits, but parameters {used[module]!r}"
                f" and {name!r} are both {module}"
            )
        used[module] = name


def _check_probability(op: str, probability: Any) -> float:
    """Validate the probability argument of operation ``op``.

    Args:
        op: Name of the operation, used in error messages.
        probability: The value passed as the probability.

    Returns:
        The probability as a float.

    Raises:
        :exception:`~dwave.gate.qcdl.exceptions.QCDLUserError`: If
            ``probability`` is not a number between 0 and 1.
    """
    try:
        return _probability_adapter.validate_python(probability)
    except ValidationError:
        raise QCDLUserError(
            f"{op}() parameter 'probability' must be a number between 0 and 1,"
            f" not {type(probability).__name__} ({probability!r})"
        ) from None


# Operations


@_validate_qubit_args
def initialize(*qubits: QCDLModule, **kwargs: Any) -> None:
    """Initialize qubits.

    This function has non-deterministic duration because the implementation is
    to loop until all qubits are reset. This means that currently all qubits in
    the program must be included in the call.

    .. note:: This function is implicitly added by default at the beginning of
        all programs.

    Args:
        *qubits (QCDLModule): Qubits to initialize, at least one. It is not an
            error to do so, but unused qubits should not be included.
        **kwargs: Additional keyword arguments passed to the instruction.

    """
    qubits[0].initialize(*qubits[1:], **kwargs)


@_validate_qubit_args
def reset(qubit: QCDLModule) -> None:
    r"""Reset a single qubit to :math:`|0\rangle`.

    Unlike :func:`initialize`, which ensures every qubit in the program is
    reset, this operation acts on one qubit. It has deterministic duration, so
    you can use it inside a conditional branch.

    Args:
        qubit: Qubit to reset.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, reset, x

            @qcdl(1)
            def reset_gate(q0):
                x(q0)
                reset(q0)
                measure(q0)

            qcdl_program = reset_gate()
    """
    qubit.procedure.add_statement(qubit.qcdl_module_name, "reset", None, None)


@_validate_qubit_args
def barrier(*qubits: QCDLModule, label: str | None = None) -> None:
    """Place a barrier on qubits.

    The transpiler does not combine gates across a barrier. This is a directive
    to the transpiler and for dynamical decoupling, and is otherwise handled
    like a comment.

    .. note:: This operation is different from a
        :meth:`~dwave.gate.qcdl.QCDLModuleContainer.sync` method, which is used
        to control the order that the compiler schedules operations.

    Args:
        *qubits (QCDLModule): The qubits to put a barrier on, at least one.
        label (str, optional): An annotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.utils.display import print_qcdl
            from dwave.gate.qcdl.operations import barrier, measure, x

            @qcdl()
            def use_barrier(q0):
                x(q0)
                barrier(q0, label="Separate two X gates")
                x(q0)
                measure(q0)

            qcdl_program = use_barrier()
            print_qcdl(qcdl_program)

        .. testcode::
            :hide:

            print(print_qcdl(qcdl_program))


        The code above prints the following QCDL.

        .. testoutput::
            :options: +NORMALIZE_WHITESPACE

            begin quantum
                x([q0], q0)
                q0.barrier(label="Separate two X gates")
                x([q0], q0)
                measure([q0], q0, log=True)
            end quantum
    """
    kwargs = {}
    if label is not None:
        kwargs["label"] = label
    qubits[0].barrier(*qubits[1:], **kwargs)


@_validate_qubit_args
def measure(
    qubit: QCDLModule,
    log: bool = True,
    tag: str | None = None,
    register: Register | None = None,
    mirror: bool = True,
    **kwargs: Any,
) -> None:
    """Measure a qubit.

    Args:
        qubit (QCDLModule): The qubit to measure.
        log (bool, optional): If True, the measurement result is logged, meaning
            it is included in the returned array for this qubit.
        tag (str | None, optional): Name for this measurement, used to organize the
            results. Tagging is not compatible with programs that do not
            generate the same number of measurements per shot, which requires
            real-time measurements.
        register (Register | None, optional): Register for storing the outcome.
            Supported values are :math:`0`, :math:`1`, or :math:`-1` (for
            splat). (See the :class:`~dwave.gate.qcdl.LogicalOutcomeToInteger`
            class.)
        mirror (bool): If True and if using a register, mirrors the outcome to
            all qubits in the register. If False, the register is updated only
            for the selected qubit. Mirroring may be skipped or deferred because
            it can be expensive.
        **kwargs: Additional keyword arguments passed to the measure statement.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure

            @qcdl(1)
            def measurement(q0):
                r0 = q0.Register(name="r0")
                h(q0)
                measure(q0, tag="my measurement", register=r0)

            qcdl_program = measurement()
    """
    statement_kwargs: dict[str, Any] = dict(log=log)
    if register:
        statement_kwargs["register"] = register
    if tag is not None:
        if not isinstance(tag, str):
            raise TypeError(
                f"tag must be a str, {tag=} of type {type(tag)} is not allowed"
            )
        statement_kwargs["tag"] = tag
    statement_kwargs.update(kwargs)
    qubit.procedure.add_statement(None, "measure", [qubit], statement_kwargs)

    if register and mirror and len(register.qcdl_modules) > 1:
        implementations.mirror_measurement_register(sender=qubit, register=register)


@_validate_qubit_args
def mced(qubit: QCDLModule, register: Register, mirror: bool = True) -> None:
    """Perform a non-destructive mid-circuit erasure detection (MCED).

    Args:
        qubit (QCDLModule): The qubit to inspect.
        register (Register): Register used for storing the outcome. Supported
            outcomes are:

            *   0: No erasure detected
            *   1: Erasure detected.
        mirror (bool): If True and if using a register, mirrors the outcome to
            all qubits in the register. If False, the register is updated only
            for the selected qubit. Mirroring may be skipped or deferred because
            it can be expensive.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, mced, measure, rx

            @qcdl(1)
            def mced_use(q0):
                r0 = q0.Register()
                h(q0)
                mced(q0, register=r0)
                rx(q0, phi=0.1)
                measure(q0)
                q0.append_table_row(r0)

            qcdl_program = mced_use()
    """
    qubit.procedure.add_statement(None, "mced", [qubit], dict(register=register))
    if register and mirror and len(register.qcdl_modules) > 1:
        implementations.mirror_bool_register(sender=qubit, register=register)


# 1 Qubit Non-Parameterized Gates


@_validate_qubit_args
def x(qubit: QCDLModule) -> None:
    """`X <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.XGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, x

            @qcdl(1)
            def x_gate(q0):
                x(q0)
                measure(q0)

            qcdl_program = x_gate()
    """
    qubit.procedure.add_statement(None, "x", [qubit], None)


@_validate_qubit_args
def sx(qubit: QCDLModule) -> None:
    r"""`Square-root of X <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.SXGate>`_
    (:math:`\sqrt X`) gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, sx

            @qcdl(1)
            def sx_gate(q0):
                sx(q0)
                measure(q0)

            qcdl_program = sx_gate()
    """
    qubit.procedure.add_statement(None, "sx", [qubit], None)


@_validate_qubit_args
def sxdg(qubit: QCDLModule) -> None:
    r"""`Square-root of X adjoint <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.SXdgGate>`_
    (:math:`\sqrt X^\dagger`) gate.

    The inverse of the :func:`.sx` gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, sx, sxdg

            @qcdl(1)
            def sxdg_gate(q0):
                sx(q0)
                sxdg(q0)        # returns the qubit to its initial state
                measure(q0)

            qcdl_program = sxdg_gate()
    """
    qubit.procedure.add_statement(None, "sxdg", [qubit], None)


@_validate_qubit_args
def y(qubit: QCDLModule) -> None:
    """`Y <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.YGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, y

            @qcdl(1)
            def y_gate(q0):
                y(q0)
                measure(q0)

            qcdl_program = y_gate()
    """
    qubit.procedure.add_statement(None, "y", [qubit], None)


@_validate_qubit_args
def sy(qubit: QCDLModule) -> None:
    r"""SQRT of Y gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, sy

            @qcdl(1)
            def sy_gate(q0):
                sy(q0)
                measure(q0)

            qcdl_program = sy_gate()
    """
    qubit.procedure.add_statement(None, "ry", [qubit, np.pi / 2], None)


@_validate_qubit_args
def sydg(qubit: QCDLModule) -> None:
    r"""SQRT of Y_adjoint gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, sydg

            @qcdl(1)
            def sydg_gate(q0):
                sydg(q0)
                measure(q0)

            qcdl_program = sydg_gate()
    """
    qubit.procedure.add_statement(None, "ry", [qubit, -np.pi / 2], None)


@_validate_qubit_args
def z(qubit: QCDLModule) -> None:
    """`Z <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.ZGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, z

            @qcdl(1)
            def z_gate(q0):
                z(q0)
                measure(q0)

            qcdl_program = z_gate()
    """
    qubit.procedure.add_statement(None, "z", [qubit], None)


@_validate_qubit_args
def s(qubit: QCDLModule) -> None:
    """`S <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.SGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, s

            @qcdl(1)
            def s_gate(q0):
                s(q0)
                measure(q0)

            qcdl_program = s_gate()
    """
    qubit.procedure.add_statement(None, "s", [qubit], None)


@_validate_qubit_args
def sdg(qubit: QCDLModule) -> None:
    r"""`S-adjoint <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.SdgGate>`_
    (:math:`S^\dagger`) gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, sdg

            @qcdl(1)
            def sdg_gate(q0):
                sdg(q0)
                measure(q0)

            qcdl_program = sdg_gate()

    """
    qubit.procedure.add_statement(None, "sdg", [qubit], None)


@_validate_qubit_args
def t(qubit: QCDLModule) -> None:
    r"""`T <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.TGate>`_
    (:math:`\sqrt[4]{Z}`) gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, t

            @qcdl(1)
            def t_gate(q0):
                t(q0)
                measure(q0)

            qcdl_program = t_gate()
    """
    qubit.procedure.add_statement(None, "t", [qubit], None)


@_validate_qubit_args
def tdg(qubit: QCDLModule) -> None:
    r"""`T-adjoint <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.TdgGate>`_
    (:math:`T^\dagger`) gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, tdg

            @qcdl(1)
            def tdg_gate(q0):
                tdg(q0)
                measure(q0)

            qcdl_program = tdg_gate()
    """
    qubit.procedure.add_statement(None, "tdg", [qubit], None)


@_validate_qubit_args
def h(qubit: QCDLModule) -> None:
    """`Hadamard <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.HGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure

            @qcdl(1)
            def h_gate(q0):
                h(q0)
                measure(q0)

            qcdl_program = h_gate()
    """
    qubit.procedure.add_statement(None, "h", [qubit], None)


# 1 Qubit Parameterized Gates


@_validate_qubit_args
def rx(qubit: QCDLModule, phi: AngleType) -> None:
    r"""Single-qubit
    `X-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RXGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.
        phi: :math:`\phi` angle of rotation about the X axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, rx

            @qcdl(1)
            def rx_gate(q0):
                h(q0)
                rx(q0, phi=0.1)
                measure(q0)

            qcdl_program = rx_gate()
    """
    qubit.procedure.add_statement(None, "rx", [qubit, phi], None)


@_validate_qubit_args
def ry(qubit: QCDLModule, phi: AngleType) -> None:
    r"""Single-qubit
    `Y-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RYGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.
        phi: :math:`\phi` angle of rotation about the Y axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, ry

            @qcdl(1)
            def ry_gate(q0):
                h(q0)
                ry(q0, phi=0.1)
                measure(q0)

            qcdl_program = ry_gate()
    """
    qubit.procedure.add_statement(None, "ry", [qubit, phi], None)


@_validate_qubit_args
def rz(qubit: QCDLModule, phi: AngleType) -> None:
    r"""Single-qubit
    `Z-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RZGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.
        phi: :math:`\phi` angle of rotation about the Z axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, rz

            @qcdl(1)
            def rz_gate(q0):
                h(q0)
                rz(q0, phi=0.1)
                measure(q0)

            qcdl_program = rz_gate()
    """
    qubit.procedure.add_statement(None, "rz", [qubit, phi], None)


@_validate_qubit_args
def p(qubit: QCDLModule, theta: AngleType) -> None:
    r"""`Phase <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.PhaseGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.
        theta: :math:`\theta` angle of rotation about the Z axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, p

            @qcdl(1)
            def p_gate(q0):
                h(q0)
                p(q0, theta=0.1)
                measure(q0)

            qcdl_program = p_gate()
    """
    qubit.procedure.add_statement(None, "p", [qubit, theta], None)


@_validate_qubit_args
def u(qubit: QCDLModule, theta: AngleType, phi: AngleType, lam: AngleType) -> None:
    r"""Single-qubit
    `generic U <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.UGate>`_
    gate.

    Args:
        qubit: Qubit on which to apply the gate.
        theta: :math:`\theta` angle of rotation.
        phi: :math:`\phi` angle of rotation.
        lam: :math:`\lambda` angle of rotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import measure, u

            @qcdl(1)
            def u_gate(q0):
                u(q0, theta=0.1, phi=0.2, lam=0.3)
                measure(q0)

            qcdl_program = u_gate()
    """
    qubit.procedure.add_statement(None, "u", [qubit, theta, phi, lam], None)


# 2 Qubit Non-Parameterized Gates


@_validate_qubit_args
def swap(qubit1: QCDLModule, qubit2: QCDLModule) -> None:
    """`Swap <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.SwapGate>`_
    gate.

    Swaps quantum states between ``qubit1`` and ``qubit2``.

    Args:
        qubit1: A qubit.
        qubit2: A qubit.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, swap

            @qcdl(2)
            def swap_gate(q0, q1):
                h(q0)
                swap(q0, q1)
                measure(q1)

            qcdl_program = swap_gate()
    """
    qubit1.procedure.add_statement(None, "swap", [qubit1, qubit2], None)


@_validate_qubit_args
def cx(control_qubit: QCDLModule, target_qubit: QCDLModule) -> None:
    """`Controlled-X <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CXGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cx, h, measure

            @qcdl(2)
            def cx_gate(q0, q1):
                h(q0)
                cx(control_qubit=q0, target_qubit=q1)
                measure(q1)

            qcdl_program = cx_gate()
    """
    control_qubit.procedure.add_statement(
        None, "cx", [control_qubit, target_qubit], None
    )


@_validate_qubit_args
def cy(control_qubit: QCDLModule, target_qubit: QCDLModule) -> None:
    """`Controlled-Y <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CYGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cy, h, measure

            @qcdl(2)
            def cy_gate(q0, q1):
                h(q0)
                cy(control_qubit=q0, target_qubit=q1)
                measure(q1)

            qcdl_program = cy_gate()
    """
    control_qubit.procedure.add_statement(
        None, "cy", [control_qubit, target_qubit], None
    )


@_validate_qubit_args
def cz(control_qubit: QCDLModule, target_qubit: QCDLModule) -> None:
    """`Controlled-Z <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CZGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cz, h, measure

            @qcdl(2)
            def cz_gate(q0, q1):
                h(q0)
                cz(control_qubit=q0, target_qubit=q1)
                measure(q1)

            qcdl_program = cz_gate()
    """
    control_qubit.procedure.add_statement(
        None, "cz", [control_qubit, target_qubit], None
    )


# 2 Qubit Parameterized Gates


@_validate_qubit_args
def crx(control_qubit: QCDLModule, target_qubit: QCDLModule, theta: AngleType) -> None:
    r"""`Controlled-RX <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CRXGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.
        theta: :math:`\theta` angle of the rotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import crx, h, measure

            @qcdl(2)
            def crx_gate(q0, q1):
                h(q0)
                crx(control_qubit=q0, target_qubit=q1, theta=0.1)
                measure(q1)

            qcdl_program = crx_gate()
    """

    control_qubit.procedure.add_statement(
        None, "crx", [control_qubit, target_qubit, theta], None
    )


@_validate_qubit_args
def cry(control_qubit: QCDLModule, target_qubit: QCDLModule, theta: AngleType) -> None:
    r"""`Controlled-RY <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CRYGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.
        theta: :math:`\theta` angle of the rotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cry, h, measure

            @qcdl(2)
            def cry_gate(q0, q1):
                h(q0)
                cry(control_qubit=q0, target_qubit=q1, theta=0.1)
                measure(q1)

            qcdl_program = cry_gate()
    """

    control_qubit.procedure.add_statement(
        None, "cry", [control_qubit, target_qubit, theta], None
    )


@_validate_qubit_args
def crz(control_qubit: QCDLModule, target_qubit: QCDLModule, theta: AngleType) -> None:
    r"""`Controlled-RZ <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CRZGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.
        theta: :math:`\theta` angle of the rotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import crz, h, measure

            @qcdl(2)
            def crz_gate(q0, q1):
                h(q0)
                crz(control_qubit=q0, target_qubit=q1, theta=0.1)
                measure(q1)

            qcdl_program = crz_gate()
    """

    control_qubit.procedure.add_statement(
        None, "crz", [control_qubit, target_qubit, theta], None
    )


@_validate_qubit_args
def cp(control_qubit: QCDLModule, target_qubit: QCDLModule, theta: AngleType) -> None:
    r"""`Controlled-Phase <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CPhaseGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.
        theta: :math:`\theta` angle of the rotation.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cp, h, measure

            @qcdl(2)
            def cp_gate(q0, q1):
                h(q0)
                cp(control_qubit=q0, target_qubit=q1, theta=0.1)
                measure(q1)

            qcdl_program = cp_gate()

    """
    control_qubit.procedure.add_statement(
        None, "cp", [control_qubit, target_qubit, theta], None
    )


@_validate_qubit_args
def cu(
    control_qubit: QCDLModule,
    target_qubit: QCDLModule,
    theta: AngleType,
    phi: AngleType,
    lam: AngleType,
    gamma: AngleType,
) -> None:
    r"""`Controlled-U <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.CUGate>`_
    gate.

    Args:
        control_qubit: Control qubit.
        target_qubit: Targeted qubit.
        theta: :math:`\theta` angle of rotation.
        phi: :math:`\phi` angle of rotation.
        lam: :math:`\lambda` angle of rotation.
        gamma: Global phase of the gate, if applicable.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cu, h, measure

            @qcdl(2)
            def cu_gate(q0, q1):
                h(q0)
                cu(
                    control_qubit=q0, target_qubit=q1,
                    theta=0.1, phi=0.2, lam=0.3, gamma=-0.1
                )
                measure(q1)

            qcdl_program = cu_gate()
    """
    control_qubit.procedure.add_statement(
        None, "cu", [control_qubit, target_qubit, theta, phi, lam, gamma], None
    )


@_validate_qubit_args
def rxx(qubit1: QCDLModule, qubit2: QCDLModule, theta: AngleType) -> None:
    r"""Two-qubit
    `XX-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RXXGate>`_
    gate.

    Args:
        qubit1: A qubit on which to apply the gate.
        qubit2: A qubit on which to apply the gate.
        theta: :math:`\theta` angle of rotation about the XX axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, rxx

            @qcdl(2)
            def rxx_gate(q0, q1):
                h(q0)
                rxx(q0, q1, theta=0.1)
                measure(q0)

            qcdl_program = rxx_gate()
    """
    qubit1.procedure.add_statement(None, "rxx", [qubit1, qubit2, theta], None)


@_validate_qubit_args
def ryy(qubit1: QCDLModule, qubit2: QCDLModule, theta: AngleType) -> None:
    r"""Two-qubit
    `YY-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RYYGate>`_
    gate.

    Args:
        qubit1: A qubit on which to apply the gate.
        qubit2: A qubit on which to apply the gate.
        theta: :math:`\theta` angle of rotation about the YY axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, ryy

            @qcdl(2)
            def ryy_gate(q0, q1):
                h(q0)
                ryy(q0, q1, theta=0.1)
                measure(q0)

            qcdl_program = ryy_gate()
    """
    qubit1.procedure.add_statement(None, "ryy", [qubit1, qubit2, theta], None)


@_validate_qubit_args
def rzz(qubit1: QCDLModule, qubit2: QCDLModule, theta: AngleType) -> None:
    r"""Two-qubit
    `ZZ-axis rotation <https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.RZZGate>`_
    gate.

    Args:
        qubit1: A qubit on which to apply the gate.
        qubit2: A qubit on which to apply the gate.
        theta: :math:`\theta` angle of rotation about the ZZ axis.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import h, measure, rzz

            @qcdl(2)
            def rzz_gate(q0, q1):
                h(q0)
                rzz(q0, q1, theta=0.1)
                measure(q0)

            qcdl_program = rzz_gate()
    """
    qubit1.procedure.add_statement(None, "rzz", [qubit1, qubit2, theta], None)


@_validate_qubit_args
def leak(qubit: QCDLModule, probability: ProbabilityType = 1.0) -> None:
    r"""Forces a qubit out of the codespace.
    
    A "leaked" state represents a physical qubit that is not in the
    two-level computational subspace representing :math:`\ket{0}`
    and :math:`\ket{1}`.

    If the qubit is in a leakage state already, does nothing.

    Args:
        qubit : A qubit to be forced into a leakage state.
        probability : The probability that the qubit is leaked. Defaults to 1.0.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import leak, measure

            @qcdl(1)
            def forced_leak(q0):
                leak(q0)
                measure(q0)

            qcdl_program = forced_leak()
    """
    probability = _check_probability("leak", probability)
    qubit.procedure.add_statement(None, "leak", [qubit], dict(probability=probability))


@_validate_qubit_args
def seep(qubit: QCDLModule, probability: ProbabilityType = 1.0) -> None:
    r"""Forces a leaked qubit into the codespace. 
    
    A "leaked" state represents a physical qubit that is not in the
    two-level computational subspace representing :math:`\ket{0}`
    and :math:`\ket{1}` (the codespace). This operation sets the state
    randomly to :math:`\ket{0}` or :math:`\ket{1}`. 
              
    If the qubit is in the codespace, does nothing.

    Args:
        qubit : A qubit to be forced from a leakage state into the codespace.
        probability : The probability that the leaked qubit seeps. Defaults to 1.0.

    Examples:

        .. testcode::

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import leak, measure, seep

            @qcdl(1)
            def forced_seep(q0):
                leak(q0)
                seep(q0)
                measure(q0)

            qcdl_program = forced_seep()
    """
    probability = _check_probability("seep", probability)
    qubit.procedure.add_statement(None, "seep", [qubit], dict(probability=probability))
