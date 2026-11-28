"""Shor's 9-qubit code in Cirq (levels 1 and 2), written independently of shor_qiskit as a cross-check."""
import cirq
import numpy as np
import sympy

BLOCKS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
D = cirq.LineQubit.range(9)
A = cirq.LineQubit.range(9, 11)  # two ancillas, reset and reused: 11 qubits keeps the simulator fast


def encoder():
    ops = [cirq.CNOT(D[0], D[3]), cirq.CNOT(D[0], D[6])]
    for b in (0, 3, 6):
        ops += [cirq.H(D[b]), cirq.CNOT(D[b], D[b + 1]), cirq.CNOT(D[b], D[b + 2])]
    return ops


def _measure_ancillas(key):
    return [cirq.measure(*A, key=key), *(cirq.reset(q) for q in A)]


def _corrections(key, targets, gate):
    """`key` holds (s1, s2) as a big-endian integer: 0b10 -> first target, 0b11 -> middle, 0b01 -> last."""
    s = sympy.Symbol(key)
    return [gate(q).with_classical_controls(sympy.Eq(s, v)) for q, v in zip(targets, (2, 3, 1))]


def syndrome_round():
    """Measure all 8 stabilizers with the two ancillas, then apply the looked-up Pauli corrections."""
    ops = []
    for b, (q0, q1, q2) in enumerate(BLOCKS):  # Z_q0 Z_q1 onto A[0], Z_q1 Z_q2 onto A[1]
        ops += [cirq.CNOT(D[q0], A[0]), cirq.CNOT(D[q1], A[0]),
                cirq.CNOT(D[q1], A[1]), cirq.CNOT(D[q2], A[1]), *_measure_ancillas(f"z{b}")]
    ops += [cirq.H.on_each(*A), *(cirq.CNOT(A[0], D[q]) for q in range(0, 6)),
            *(cirq.CNOT(A[1], D[q]) for q in range(3, 9)), cirq.H.on_each(*A), *_measure_ancillas("x")]
    for b, block in enumerate(BLOCKS):
        ops += _corrections(f"z{b}", [D[q] for q in block], cirq.X)
    ops += _corrections("x", [D[0], D[3], D[6]], cirq.Z)
    return ops


def ec_circuit(prep=None, error_ops=()):
    """prep|0>, encode, error, syndrome round, correct, decode, prep^-1; `out` must always read 0."""
    c = cirq.Circuit()
    if prep is not None:
        c.append(prep.on(D[0]))
    c.append(encoder())
    c.append(error_ops)
    c.append(syndrome_round())
    c.append(cirq.inverse(encoder()))
    if prep is not None:
        c.append(cirq.inverse(prep).on(D[0]))
    c.append(cirq.measure(D[0], key="out"))
    return c


def run(circuit, shots, seed=0):
    return cirq.Simulator(seed=seed).run(circuit, repetitions=shots).measurements["out"][:, 0]


def code_capacity_rate(p, shots, seed=0):
    """Level 2 failure rate, mean over |0> and |+> inputs: (rate, standard error)."""
    rates = [run(ec_circuit(prep, cirq.depolarize(p).on_each(*D)), shots, seed + i).mean()
             for i, prep in enumerate((None, cirq.H))]
    return float(np.mean(rates)), float(np.sqrt(sum(r * (1 - r) / shots for r in rates)) / 2)
