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

import itertools

import pytest

from dwave.gate.qcdl import QCDLModule, Statement, qcdl
from dwave.gate.qcdl.exceptions import QCDLInternalError
from dwave.gate.qcdl.models import QCDLStatement
from dwave.gate.qcdl.statement import _copy_containers
from dwave.gate.qcdl._utils import is_qubit_name


def make_statement(qubit, op, *op_args, **op_kwargs):
    @qcdl(2)
    def main(q0: QCDLModule, q1: QCDLModule):
        qcdl_kwargs = dict(
            q0=q0,
            q1=q1,
            c0=q0.state.main.q("c0"),
            c1=q0.state.main.q("c1"),
        )
        q = qcdl_kwargs[qubit]
        args = [qcdl_kwargs.get(a, a) for a in op_args]
        kwargs = {k: qcdl_kwargs.get(v, v) for k, v in op_kwargs.items()}
        getattr(q, op)(*args, **kwargs)

    qcdl_json = main().model_dump(exclude_unset=True)
    return QCDLStatement.model_validate(qcdl_json["program"]["statements"][0])


def test_qubits_used():
    assert [m.name for m in make_statement("q0", "x").modules if m.is_qubit] == ["q0"]
    assert [m.name for m in make_statement("q0", "cx", "q1").modules if m.is_qubit] == [
        "q0",
        "q1",
    ]

    all_modules = ["q0", "q1", "c0", "c1"]
    op_name = "my_op"
    for num_mods in range(1, 5):
        for use_mods in itertools.combinations(all_modules, num_mods):
            stmt = make_statement(use_mods[0], "my_op", *use_mods[1:])
            assert not stmt.is_procedure_call
            assert op_name in str(stmt)
            for name in use_mods:
                assert name in str(stmt)

            assert sorted(m.name for m in stmt.modules) == sorted(use_mods)
            assert len(stmt.qargs) == len([m for m in stmt.modules if m.is_qubit])
            qargs = [int(q[1:]) for q in use_mods if is_qubit_name(q)]
            assert stmt.qargs == qargs


def test_conditionals():
    for op in ["_If", "c_if", "comment"]:
        assert [
            m.name for m in make_statement("q0", op, "q1").modules if m.is_qubit
        ] == ["q0"]
        assert [
            m.name for m in make_statement("q1", op, "q0").modules if m.is_qubit
        ] == ["q1"]

    assert make_statement("q1", "c_if", "x", "q0").condition == "q0"
    assert make_statement("q1", "_If", "q0").condition == "q0"
    assert make_statement("q1", "_If", condition="q0").condition == "q0"


def test_statement_model_validates_dict():
    """QCDLStatement can be validated from a raw dict."""
    stmt = QCDLStatement.model_validate({"op": "cx", "qubit": "q0", "args": ["q1"]})
    assert stmt.op == "cx"
    assert stmt.qubit_name == "q0"
    assert any(m.name == "q0" for m in stmt.modules)
    assert any(m.name == "q1" for m in stmt.modules)


def test_simple_desc():
    for op in [
        ("_If", "If(q1)"),
        ("c_if", "q0.c_if(q1)"),
        ("comment", "q0.comment(q1)"),
    ]:
        assert make_statement("q0", op[0], "q1").simple_desc() == op[1]


def test_legacy_statement_from_dict():
    stmt = Statement({"op": "cx", "qubit": "q0", "args": ["q1", 0.5]})
    assert stmt.op == "cx"
    assert stmt.qubit_name == "q0"
    assert not stmt.is_procedure_call
    assert stmt.modules == ["q0", "q1"]
    assert stmt.qargs == [0, 1]
    assert stmt.args == [0.5]
    assert stmt.kwargs == {}
    assert str(stmt) == "q0.cx(q1, 0.5)"


def test_legacy_statement_from_model():
    for model in [
        QCDLStatement.model_validate({"op": "cx", "qubit": "q0", "args": ["q1"]}),
        make_statement("q0", "cx", "q1"),
    ]:
        stmt = Statement(model)
        assert stmt.op == "cx"
        assert stmt.modules == ["q0", "q1"]
        assert str(stmt) == str(model) == "q0.cx(q1)"


def test_legacy_statement_procedure_call():
    stmt = Statement({"op": "my_proc", "qubits": ["q0", "q1"], "args": [1.5]})
    assert stmt.is_procedure_call
    assert stmt.caller_qubits == ["q0", "q1"]
    assert stmt.modules == ["q0", "q1"]
    assert str(stmt) == "my_proc([q0, q1], 1.5)"


def test_legacy_statement_rejects_invalid_input():
    with pytest.raises(QCDLInternalError, match="unexpected statement type"):
        Statement(["q0", "x"])  # type: ignore[arg-type]
    with pytest.raises(QCDLInternalError, match="no qubits"):
        Statement({"op": "x"})


def test_legacy_statement_missing_keys():
    assert Statement({"qubit": "q0"}).op is None
    assert Statement(QCDLStatement(qubit="q0")).op is None
    assert Statement({"op": "x", "qubit": "q0"}).if_name is None
    assert Statement({"op": "x", "qubit": "q0", "if_name": "blk"}).if_name == "blk"


def test_legacy_statement_condition():
    variable = {"type": "variable", "variable": "r0"}
    value = {"type": "value", "value": 3}

    def condition(**stmt):
        return Statement({"qubit": "q0", **stmt}).condition

    assert condition(op="If", args=["q1"]) == "q1"
    assert condition(op="If", args=[variable]) == "r0"
    assert condition(op="If", args=[value]) == 3
    assert condition(op="If", kwargs={"condition": variable}) == "r0"
    assert condition(op="If", kwargs={"condition": value}) == 3
    assert condition(op="c_if", args=["x", variable]) == "r0"
    assert condition(op="c_if_else", args=["x", "y", value]) == 3
    assert condition(op="If", args=[{"type": "expression"}]) is None

    with pytest.raises(QCDLInternalError, match="doesn't have a condition"):
        condition(op="x")
    with pytest.raises(QCDLInternalError, match="doesn't have a condition"):
        condition(op="If")


def test_legacy_statement_condition_after_reassign():
    stmt = Statement({"op": "If", "qubit": "q0", "args": ["q1"]})
    stmt.reassign_arg(0, {"type": "variable", "variable": "r0"})
    assert stmt.condition == "r0"
    assert stmt.simple_desc() == "If(r0)"

    stmt = Statement({"op": "If", "qubit": "q0", "kwargs": {"condition": "q1"}})
    stmt.reassign_kwarg("condition", {"type": "value", "value": 3})
    assert stmt.condition == 3


def test_legacy_statement_str_with_dict_values():
    variable = {"type": "variable", "variable": "theta"}

    stmt = Statement(
        {"op": "eswap", "qubit": "q0", "args": ["q1"], "kwargs": {"theta": variable}}
    )
    assert str(stmt) == f"q0.eswap(q1, theta={variable})"
    assert str(stmt) == str(QCDLStatement.model_validate(stmt._orig))

    stmt = Statement({"op": "my_proc", "qubits": ["q0"], "args": [variable]})
    assert str(stmt) == f"my_proc([q0], {variable})"


def test_legacy_statement_nested_values_are_plain_dicts():
    stmt = Statement(
        {
            "op": "rx",
            "qubit": "q0",
            "args": [{"a": {"b": 1}}],
            "kwargs": {"p": {"c": [{"d": 2}]}},
        }
    )
    assert type(stmt.args[0]) is dict
    assert type(stmt.args[0]["a"]) is dict
    assert type(stmt.kwargs["p"]) is dict
    assert type(stmt.kwargs["p"]["c"][0]) is dict


def test_legacy_statement_does_not_modify_input():
    def make_data():
        return {
            "op": "If",
            "qubit": "q0",
            "args": ["q1", {"a": 1}],
            "kwargs": {"qubits": ["q2"], "target": "q3", "p": {"b": 1}},
        }

    data = make_data()
    stmt = Statement(data)
    assert stmt.modules == ["q0", "q2", "q3"]
    assert stmt.kwargs == {"p": {"b": 1}}

    stmt.reassign_arg(0, "q4")
    stmt.reassign_kwarg("p", 2)
    stmt.reassign_kwarg("new", 3)
    assert data == stmt._orig == make_data()


def test_legacy_statement_keeps_snapshot_of_input():
    data = {"op": "rx", "qubit": "q0", "args": ["q1", {"a": 1}, ("t", [2])]}
    stmt = Statement(data)

    data["args"][1]["a"] = 99
    data["args"][2][1].append(3)
    data["args"].append("q2")
    data["op"] = "ry"

    assert stmt._orig == {
        "op": "rx",
        "qubit": "q0",
        "args": ["q1", {"a": 1}, ("t", [2])],
    }

    # the original args are used in the representation
    expected = "q0.rx(q1, {'a': 1}, ('t', [2]))"
    assert str(stmt) == expected
    stmt.reassign_arg(0, 1.5)
    assert str(stmt) == expected

    data = {"op": "my_proc", "qubits": ["q0"]}
    stmt = Statement(data)
    data["qubits"].append("q1")
    assert stmt.caller_qubits == ["q0"]


def test_legacy_statement_does_not_copy_leaf_objects():
    class NotCopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("not copyable")

    obj = NotCopyable()
    stmt = Statement(
        {"op": "my_op", "qubit": "q0", "args": [obj], "kwargs": {"param": [obj]}}
    )
    assert stmt.args[0] is obj
    assert stmt.kwargs["param"][0] is obj
    assert stmt._orig["args"][0] is obj
    assert stmt._orig["kwargs"]["param"][0] is obj


def test_copy_containers():
    class NotCopyable:
        def __deepcopy__(self, memo):
            raise RuntimeError("not copyable")

    leaf = NotCopyable()
    orig = {"dict": {"nested": [1, {"a": 2}]}, "tuple": ([3], leaf), "leaf": leaf}
    copy = _copy_containers(orig)

    assert copy == orig
    assert type(copy["tuple"]) is tuple
    assert copy["leaf"] is leaf
    assert copy["tuple"][1] is leaf

    copy["dict"]["nested"][1]["a"] = 99
    copy["tuple"][0].append(4)
    assert orig["dict"]["nested"] == [1, {"a": 2}]
    assert orig["tuple"][0] == [3]
