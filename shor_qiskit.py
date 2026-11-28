"""Shor's 9-qubit code in Qiskit.

Level 1: encode, inject an error, measure the syndrome, correct, decode.
Level 2: the same with depolarizing noise on the data qubits (code capacity).
Level 4: one noisy error-correction cycle under circuit-level noise, measuring the weight-6
stabilizers either naively (one bare ancilla) or Shor-style (a verified cat state),
with the syndrome repeated until two rounds agree (at most 3 rounds).
"""
from functools import reduce
from math import sqrt

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.circuit.library import HGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import pauli_error

BLOCKS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
Z_CHECKS = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8)]  # locate an X error inside a block
X_CHECKS = [range(0, 6), range(3, 9)]                        # locate the block with a Z error
TWO_QUBIT_PAULIS = [a + b for a in "IXYZ" for b in "IXYZ" if a + b != "II"]
FAULTS = {"data": ["X", "Y", "Z"], "1q": ["X", "Y", "Z"], "2q": TWO_QUBIT_PAULIS,
          "reset": ["X"], "meas": ["X"]}
# One thread: on these small control-flow circuits Aer's own shot/experiment threading is slower
# than serial (measured), so parallelism is done with worker processes instead (see sweep.py).
SIM = AerSimulator(method="stabilizer", max_parallel_threads=1)

ENCODER = QuantumCircuit(9, name="encode")
ENCODER.cx(0, 3)
ENCODER.cx(0, 6)
for _b in (0, 3, 6):
    ENCODER.h(_b)
    ENCODER.cx(_b, _b + 1)
    ENCODER.cx(_b, _b + 2)


# --- noise hooks: called as noise(qc, kind, qubits) right after each fault location -------------

def _nop(qc, kind, qubits):
    pass


def depolarizing(p):
    """Standard circuit-level depolarizing noise at rate p (also used for data-only noise)."""
    one = pauli_error([("I", 1 - p)] + [(P, p / 3) for P in "XYZ"])
    two = pauli_error([("II", 1 - p)] + [(P, p / 15) for P in TWO_QUBIT_PAULIS])
    flip = pauli_error([("I", 1 - p), ("X", p)])
    errors = {"data": one, "1q": one, "2q": two, "reset": flip, "meas": flip}
    return lambda qc, kind, qubits: qc.append(errors[kind], qubits)


class SingleFault:
    """Records every fault location; injects Pauli string `pauli` at location number `at`."""

    def __init__(self, at=None, pauli=""):
        self.at, self.pauli, self.kinds = at, pauli, []

    def __call__(self, qc, kind, qubits):
        if len(self.kinds) == self.at:
            for q, P in zip(qubits, self.pauli):
                if P != "I":
                    getattr(qc, P.lower())(q)
        self.kinds.append(kind)


# --- gadgets ----------------------------------------------------------------------------------

def z_check(qc, d, anc, a, b, bit, noise=_nop):
    """Measure Z_a Z_b into `bit` with a bare ancilla (fresh or reset to |0>)."""
    for q in (a, b):
        qc.cx(d[q], anc)
        noise(qc, "2q", [d[q], anc])
    noise(qc, "meas", [anc])
    qc.measure(anc, bit)


def x_check_bare(qc, d, anc, qs, bit, noise=_nop):
    """Measure X on all of `qs` with one ancilla. An X fault on it spreads to several data qubits."""
    qc.h(anc)
    noise(qc, "1q", [anc])
    for q in qs:
        qc.cx(anc, d[q])
        noise(qc, "2q", [anc, d[q]])
    qc.h(anc)
    noise(qc, "1q", [anc])
    noise(qc, "meas", [anc])
    qc.measure(anc, bit)


def x_check_cat(qc, d, cat, v, qs, bits, vbit, noise=_nop):
    """Shor-style: verified cat state, one cat qubit per data qubit; the parity of `bits` is the result.

    The cat is built with a CNOT chain, so any single fault that leaves 2+ X errors on it also flips
    Z_first Z_last, which `v` measures into `vbit` (1 = discard the shot).
    """
    qc.h(cat[0])
    noise(qc, "1q", [cat[0]])
    for c, t in zip(cat, cat[1:]):
        qc.cx(c, t)
        noise(qc, "2q", [c, t])
    for c in (cat[0], cat[-1]):
        qc.cx(c, v)
        noise(qc, "2q", [c, v])
    noise(qc, "meas", [v])
    qc.measure(v, vbit)
    for c, q in zip(cat, qs):
        qc.cx(c, d[q])
        noise(qc, "2q", [c, d[q]])
    for c, bit in zip(cat, bits):
        qc.h(c)
        noise(qc, "1q", [c])
        noise(qc, "meas", [c])
        qc.measure(c, bit)


def _flips(s1, s2):
    """Repetition-code lookup: which of three positions is flipped, given (s1, s2)."""
    return [expr.logic_and(s1, expr.logic_not(s2)), expr.logic_and(s1, s2),
            expr.logic_and(expr.logic_not(s1), s2)]


def correct(qc, d, syn):
    """Apply the Pauli correction for 8 syndrome bits (6 Z-checks, then 2 X-checks).

    Noiseless: on hardware a Pauli correction is a classical frame update, not a gate.
    """
    for b, block in enumerate(BLOCKS):
        for q, cond in zip(block, _flips(syn[2 * b], syn[2 * b + 1])):
            with qc.if_test(cond):
                qc.x(d[q])
    for q, cond in zip((0, 3, 6), _flips(syn[6], syn[7])):
        with qc.if_test(cond):
            qc.z(d[q])


# --- level 1 and 2 ----------------------------------------------------------------------------

def ec_circuit(prep=None, error=None):
    """prep|0>, encode, error(qc, d), ideal syndrome round, correct, decode, prep^-1, measure qubit 0.

    The input is recovered iff `out` reads 0 on every shot.
    """
    d, a = QuantumRegister(9, "d"), QuantumRegister(8, "a")
    s, out = ClassicalRegister(8, "s"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(d, a, s, out)
    if prep is not None:
        qc.append(prep, [d[0]])
    qc.compose(ENCODER, list(d), inplace=True)
    qc.barrier()
    if error is not None:
        error(qc, d)
    qc.barrier()
    for i, (x, y) in enumerate(Z_CHECKS):
        z_check(qc, d, a[i], x, y, s[i])
    for j, qs in enumerate(X_CHECKS):
        x_check_bare(qc, d, a[6 + j], qs, s[6 + j])
    correct(qc, d, list(s))
    qc.compose(ENCODER.inverse(), list(d), inplace=True)
    if prep is not None:
        qc.append(prep.inverse(), [d[0]])
    qc.measure(d[0], out)
    return qc


def code_capacity_circuit(basis, p):
    """Level 2: depolarizing noise at rate p on each data qubit, everything else ideal."""
    noise = depolarizing(p)
    return ec_circuit(HGate() if basis == "+" else None,
                      lambda qc, d: [noise(qc, "data", [q]) for q in d])


# --- level 4 ----------------------------------------------------------------------------------

def _reset(qc, qubits, noise):
    for q in qubits:
        qc.reset(q)
        noise(qc, "reset", [q])


def _round(qc, d, a, z, xs, ver, cat, noise):
    """One syndrome round with one reused ancilla (plus 6 cat qubits); returns the 8 syndrome bits."""
    for i, (x, y) in enumerate(Z_CHECKS):
        _reset(qc, a[:1], noise)
        z_check(qc, d, a[0], x, y, z[i], noise)
    syn = list(z)
    for j, qs in enumerate(X_CHECKS):
        if cat:
            _reset(qc, a, noise)
            x_check_cat(qc, d, a[:6], a[6], qs, xs[j], ver[j], noise)
            syn.append(reduce(expr.bit_xor, xs[j]))
        else:
            _reset(qc, a[:1], noise)
            x_check_bare(qc, d, a[0], qs, xs[j][0], noise)
            syn.append(xs[j][0])
    return syn


def cycle_circuit(basis, cat, noise):
    """Level 4: ideal encode, one noisy EC cycle, one ideal EC round, ideal decode, measure.

    The noisy cycle measures the syndrome twice; if the rounds disagree, a third round decides.
    Registers `ver` (cat verification, any 1 = reject) and `out` come last, so a counts key
    reads "out ver ...".
    """
    d, a = QuantumRegister(9, "d"), QuantumRegister(7 if cat else 1, "a")
    width = 6 if cat else 1
    rounds = [(ClassicalRegister(6, f"z{r}"), [ClassicalRegister(width, f"x{r}{j}") for j in (0, 1)])
              for r in (1, 2, 3)]
    ideal = (ClassicalRegister(6, "zi"), [ClassicalRegister(1, f"xi{j}") for j in (0, 1)])
    ver, out = ClassicalRegister(6, "ver"), ClassicalRegister(1, "out")
    qc = QuantumCircuit(d, a, *(reg for z, xs in rounds + [ideal] for reg in (z, *xs)), ver, out)

    if basis == "+":
        qc.h(d[0])
    qc.compose(ENCODER, list(d), inplace=True)
    for q in d:
        noise(qc, "data", [q])
    syn1, syn2 = (_round(qc, d, a, *rounds[r], ver[2 * r:2 * r + 2], cat, noise) for r in (0, 1))
    same = reduce(expr.logic_and, [expr.equal(x, y) for x, y in zip(syn1, syn2)])
    with qc.if_test(same) as else_:
        correct(qc, d, syn1)
    with else_:
        correct(qc, d, _round(qc, d, a, *rounds[2], ver[4:6], cat, noise))
    correct(qc, d, _round(qc, d, a, *ideal, None, False, _nop))
    qc.compose(ENCODER.inverse(), list(d), inplace=True)
    if basis == "+":
        qc.h(d[0])
    qc.measure(d[0], out)
    return qc


# --- running ----------------------------------------------------------------------------------

def tally(counts, postselect=False):
    """(accepted shots, logical failures) from counts whose keys start with "out" (then "ver")."""
    accepted = failures = 0
    for key, n in counts.items():
        parts = key.split()
        if postselect and "1" in parts[1]:
            continue
        accepted += n
        failures += n * (parts[0] == "1")
    return accepted, failures


def malignant_faults(basis, cat, faults):
    """The (location, Pauli) pairs in `faults` that, injected alone, cause an accepted logical error."""
    result = SIM.run([cycle_circuit(basis, cat, SingleFault(i, P)) for i, P in faults], shots=4).result()
    return [f for k, f in enumerate(faults) if tally(result.get_counts(k), postselect=True)[1]]


def logical_error_rate(build, shots, seed=0, postselect=False):
    """Mean failure rate over |0> and |+> inputs: (rate, standard error, acceptance, failures).

    `build(basis)` returns the circuit for basis "0" or "+".
    """
    rates, variances, accepted, fails = [], [], 0, 0
    for i, basis in enumerate("0+"):
        # Aer seeds shot k with seed + k, so seeds must be spaced by more than `shots`
        counts = SIM.run(build(basis), shots=shots, seed_simulator=(2 * seed + i) * 10**8).result().get_counts()
        acc, f = tally(counts, postselect)
        r = f / acc
        rates.append(r)
        variances.append(r * (1 - r) / acc)
        accepted, fails = accepted + acc, fails + f
    return sum(rates) / 2, sqrt(sum(variances)) / 2, accepted / (2 * shots), fails
