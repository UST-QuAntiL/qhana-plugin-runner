# Copyright 2027 QHAna plugin runner contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pennylane as qml
import pytest

from ..backend.neural_network import WeightInitEnum
from ..backend.neural_network.quantum_networks import DiffMethodEnum, DressedQuantumNet


@pytest.mark.parametrize("single_q_params", [False, True])
def test_representative_circuit(single_q_params):
    net = DressedQuantumNet(
        input_size=2,
        output_size=2,
        n_qubits=2,
        quantum_device=qml.device("default.qubit", wires=2),
        q_depth=1,
        weight_init=WeightInitEnum.standard_normal,
        preprocess_layers=[],
        postprocess_layers=[],
        diff_method=DiffMethodEnum.best,
        single_q_params=single_q_params,
    )

    qasm = net.get_representative_circuit()

    assert "qreg q[2];" in qasm
    assert qasm.count("ry(") == 4
