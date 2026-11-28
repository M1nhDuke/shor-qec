"""Level 1 in Cirq: every single-qubit error on any of the 9 qubits is corrected."""
import cirq
import pytest

import shor_cirq as sc

CASES = [None] + [(P, q) for P in "XYZ" for q in range(9)]


def random_gate(seed):
    return cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=seed))


@pytest.mark.parametrize("case", CASES, ids=lambda c: "none" if c is None else f"{c[0]}{c[1]}")
def test_single_pauli_error_is_corrected(case):
    error = () if case is None else getattr(cirq, case[0])(sc.D[case[1]])
    assert sc.run(sc.ec_circuit(random_gate(CASES.index(case)), error), shots=20).sum() == 0


@pytest.mark.parametrize("seed", range(6))
def test_random_unitary_error_is_corrected(seed):
    error = random_gate(100 + seed).on(sc.D[seed % 9])
    assert sc.run(sc.ec_circuit(random_gate(seed), error), shots=100).sum() == 0


def test_two_errors_in_one_block_cause_a_logical_error():
    # X0 X1 is "corrected" by X2, leaving X0X1X2 = logical Z, which flips |+>
    assert sc.run(sc.ec_circuit(cirq.H, [cirq.X(sc.D[0]), cirq.X(sc.D[1])]), shots=20).sum() == 20
