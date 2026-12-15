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

"""Provide access to QCDL solvers in Leap."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import pydantic_core
from dwave.cloud.client import Client

from dwave.gate.qcdl.models import QCDLProgram

if TYPE_CHECKING:
    from dwave.gate.results import Result

__all__ = ['LeapQCDLSimulator']


class LeapQCDLSimulator:
    r"""Submits QCDL programs to the dual-rail simulator in the Leap service.

    Examples:
        Construct a simple QCDL program:

        .. code-block:: python

            from dwave.gate.qcdl import qcdl
            from dwave.gate.qcdl.operations import cx, h, measure

            @qcdl(num_qubits=2)
            def main(q0, q1):
                h(q0)        # Hadamard gate on q0
                cx(q0, q1)   # CNOT with q0 as control, q1 as target
                measure(q0)
                measure(q1)

            qcdl_program = main()

        Submit it to the QCDL simulator:

        .. code-block:: python

            from dwave.gate.leap import LeapQCDLSimulator

            simulator = LeapQCDLSimulator()
            future = simulator.run(qcdl_program, shots=100)
            result = future.result().result

        Access measurements and sample counts by calling
        :attr:`~dwave.gate.results.Result.measurements` property or
        :meth:`~dwave.gate.results.Result.get_counts` method respectively.

    """

    @property
    def default_solver(self) -> dict[str, str]:
        """Features used to select the latest accessible QCDL simulator."""
        return dict(supported_problem_types__contains='qcdl',
                    category='software-gate',
                    order_by='-properties.version')

    @cached_property
    def properties(self) -> dict[str, Any]:
        """Solver properties as returned by a :term:`SAPI` query.

        Solver properties are dependent on the selected solver and subject to
        change; for example, new features may add properties.
        """
        return self.solver.properties.copy()

    @cached_property
    def parameters(self) -> dict[str, list[str]]:
        """Supported parameters.

        Keys of the returned dict are keyword parameters as returned by a
        :term:`SAPI` query.

        Solver parameters are dependent on the selected solver and subject to
        change; for example, new features may add parameters.
        """
        parameters = {param: ['parameters']
                      for param in self.properties['parameters']}
        parameters.update(label=[])
        return parameters

    def __init__(self, **config):
        r"""Initialize the simulator client instance.

        Args:
            **config:
                :class:`~dwave.cloud.client.Client` configuration options,
                including the :term:`solver` selection. See
                :ref:`cloud_configuration` section for details.\ [#]_

        .. [#]
            :ref:`dwave-cloud-client <index_cloud>`'s
            :meth:`~dwave.cloud.client.Client.get_solvers` method filters solvers
            you have access to by solver properties, as ``category="software-gate"``
            and ``supported_problem_type="qcdl"``.

            The default specification for filtering and ordering solvers by features
            is available as :attr:`.default_solver` property. Explicitly specifying
            a solver in a configuration file, an environment variable, or keyword
            arguments overrides this specification.

        """
        # default to short-lived session to prevent resets on slow uploads
        config.setdefault('connection_close', True)

        # prefer the latest QCDL solver available, but allow for an easy
        # override on any config level above the defaults (file/env/kwarg)
        defaults = config.setdefault('defaults', {})
        if not isinstance(defaults, Mapping):
            raise TypeError("mapping expected for 'defaults'")
        defaults.update(solver=self.default_solver)

        self.client = Client.from_config(**config)
        self.solver = self.client.get_solver()

        # check user-specified solver conforms to our requirements
        if self.properties.get('category') != 'software-gate':
            raise ValueError("selected solver is not a gate-model simulator.")
        if 'qcdl' not in self.solver.supported_problem_types:
            raise ValueError("selected solver does not support the 'qcdl' problem type.")

        self._executor = ThreadPoolExecutor()

    def close(self) -> None:
        """Close the underlying cloud client to release system resources such as
        threads.

        The method blocks for all the currently scheduled work (sampling
        requests) to finish.

        See also:
            :meth:`~dwave.cloud.client.Client.close`.
        """
        self.client.close()
        self._executor.shutdown(wait=True)

    # note: quickly reimplement `dimod.Scoped` interface here to avoid dimod dependency
    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """Release system resources allocated and raise any exception triggered
        within the runtime context.
        """
        self.close()
        # raise exceptions from the runtime context as they're not handled here
        return None

    class RunResult(NamedTuple):
        """:meth:`~dwave.gate.leap.LeapQCDLSimulator.run` method future result.
        """
        result: Result
        # note: use a string annotation to avoid dependency on dwave-system
        info: 'dwave.system.samplers.ResultInfoDict'

    def run(self, qcdl: QCDLProgram | Mapping[str, Any], **params) -> Future[RunResult]:
        """Run the :term:`QCDL` program using the selected simulator in the Leap
        service.

        Returns the :class:`~dwave.gate.results.Result` class, with SAPI job
        metadata, both wrapped in a
        :class:`~dwave.gate.leap.LeapQCDLSimulator.RunResult` class and returned
        in a :class:`~concurrent.futures.Future`.

        Args:
            qcdl:
                QCDL circuit to upload and simulate.
            **params:
                Job parameters accepted by the simulator (solver).

        Returns:
            Simulation results.

        """
        response = self.solver.sample_qcdl(qcdl, **params)

        def decode():
            # import deferred to avoid a circular import with dwave.gate.results
            from dwave.gate.results import Result

            # decode/construct the QCDL result
            data = response.answer_data.read()
            answer = pydantic_core.from_json(data, allow_inf_nan=False)
            result = Result(**answer)

            # collect metadata of interest
            info = dict(
                timing=response.timing.copy(),
                problem_id=response.id,
                problem_label=response.label,
                problem_data_id=response.data_id,
            )

            return LeapQCDLSimulator.RunResult(result, info)

        return self._executor.submit(decode)
