"""Level 1 in Qiskit: every single-qubit error on any of the 9 qubits is corrected."""
import pytest
from qiskit.circuit.library import HGate, UnitaryGate
from qiskit.quantum_info import random_unitary
from qiskit_aer import AerSimulator

import shor_qiskit as sq

SV = AerSimulator(method="statevector")  # random U is not Clifford


def failures(qc, shots):
    counts = SV.run(qc, shots=shots, seed_simulator=1).result().get_counts()
    return sum(n for key, n in counts.items() if key.split()[0] == "1")


CASES = [None] + [(P, q) for P in "XYZ" for q in range(9)]


@pytest.mark.parametrize("case", CASES, ids=lambda c: "none" if c is None else f"{c[0]}{c[1]}")
def test_single_pauli_error_is_corrected(case):
    prep = UnitaryGate(random_unitary(2, seed=CASES.index(case)))
    error = None if case is None else (lambda qc, d: getattr(qc, case[0].lower())(d[case[1]]))
    assert failures(sq.ec_circuit(prep, error), shots=20) == 0


@pytest.mark.parametrize("seed", range(6))
def test_random_unitary_error_is_corrected(seed):
    prep = UnitaryGate(random_unitary(2, seed=seed))
    err = UnitaryGate(random_unitary(2, seed=100 + seed))
    q = seed % 9
    assert failures(sq.ec_circuit(prep, lambda qc, d: qc.append(err, [d[q]])), shots=100) == 0


def test_two_errors_in_one_block_cause_a_logical_error():
    # X0 X1 has syndrome (0, 1) and is "corrected" by X2, leaving X0X1X2 = logical Z, which flips |+>
    error = lambda qc, d: (qc.x(d[0]), qc.x(d[1]))
    assert failures(sq.ec_circuit(HGate(), error), shots=20) == 20
