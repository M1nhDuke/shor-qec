# Shor's 9-qubit code, with fault-tolerant syndrome extraction

An implementation of Shor's 9-qubit quantum error-correcting code in **Qiskit** (with an independent
**Cirq** cross-check). It covers the code itself, its behaviour under noise, and why *how* you measure
the syndrome matters as much as the code. Project idea from
[Quantum-Computing-Projects](https://github.com/himani-iitm/Quantum-Computing-Projects).

## The code in one paragraph

Shor's code protects one logical qubit with nine physical qubits by nesting two 3-qubit repetition
codes: the outer code spreads the qubit over three *blocks* to guard against phase flips (Z), and each
block repeats its qubit three times to guard against bit flips (X). So
|0⟩ → (|000⟩+|111⟩)⊗³/2√2 and |1⟩ → (|000⟩−|111⟩)⊗³/2√2. Measuring the eight stabilizers below
gives a *syndrome* that locates any single-qubit error without disturbing the encoded state. Any
single-qubit error is a combination of I, X, Y and Z, and measuring the syndrome collapses it onto one
of them, so correcting X and Z errors (Y = iXZ) on every qubit corrects **every** single-qubit error.
See Nielsen & Chuang, *Quantum Computation and Quantum Information*, §10.2.

| | operators (qubits 0–8, blocks {0,1,2} {3,4,5} {6,7,8}) | finds |
|---|---|---|
| Z-type stabilizers | Z₀Z₁, Z₁Z₂, Z₃Z₄, Z₄Z₅, Z₆Z₇, Z₇Z₈ | which qubit in a block has an X error |
| X-type stabilizers | X₀X₁X₂X₃X₄X₅, X₃X₄X₅X₆X₇X₈ | which block has a Z error |
| logical X | Z₀Z₃Z₆ | |
| logical Z | X₀X₁X₂ | |

## Circuits

**Encoder**: three-way spread for phase flips, then H, then three-way spread inside each block.

![encoder](plots/encoder.png)

**One full round**: encode, error (between the barriers), measure all 8 stabilizers with one
ancilla each, apply the looked-up X/Z correction with mid-circuit `if_test`, decode.

![one error-correction round](plots/ec_circuit.png)

**Measuring a weight-6 stabilizer, two ways.** The naive way uses one ancilla for all six CNOTs, so a
single X fault on that ancilla partway through is copied onto every data qubit it touches afterwards.
A fault right after the CNOT to d₃ becomes X on d₄ *and* d₅, two errors in one block, which the code
"corrects" into a logical error:

![naive X-check](plots/x_check_naive.png)

Shor's fault-tolerant way first prepares a 6-qubit cat state (|000000⟩+|111111⟩)/√2 and *verifies* it
(qubit `v` checks Z on the first and last cat qubit; a CNOT chain means any fault that leaves two or more
X errors on the cat flips that check, and the shot is discarded). Then each cat qubit touches exactly one
data qubit, so one fault can cause at most one data error. The parity of the six cat measurements is the
stabilizer's value. The whole syndrome is measured twice; if the two rounds disagree a third decides.

![fault-tolerant X-check](plots/x_check_cat.png)

## Results

**Data-only noise** (each data qubit gets X, Y or Z with probability p/3, everything else perfect):

![code capacity](plots/code_capacity.png)

Below p ≈ 0.11 the encoded qubit fails less often than a bare one, and its failure rate falls as p²
(fitted slope 2.07): any single error is corrected, so it takes two. The separate Cirq implementation,
run at three of the same points, agrees with Qiskit to within 4% (at most 2.3 combined standard errors).

**Circuit-level noise** (every gate, reset and measurement fails with probability p; one noisy
error-correction cycle, followed by a noise-free round and decoding so we count only logical errors):

![circuit-level noise](plots/circuit_level.png)

With **naive** extraction the logical error rate grows linearly (slope 1.09): one unlucky fault is
enough, so the encoded qubit is *worse than an unprotected one* at every p tried (5× worse at
p = 3×10⁻⁴). **Shor-style** extraction restores the quadratic scaling (slope 2.01) and breaks even with
the bare qubit at p ≈ 9×10⁻⁴; at p = 3×10⁻⁴ it is 3.3× better than a bare qubit and 16× better than
naive extraction. Discarded cat states cost 1.3% of shots at p = 3×10⁻⁴ (42% at p = 10⁻²).

Each point samples |0⟩ and |+⟩ inputs (catching logical X and logical Z errors) until it has 100 logical
failures or 400,000 shots per input, and plots their mean with binomial standard errors. Raw numbers:
[`results/code_capacity.csv`](results/code_capacity.csv), [`results/circuit_level.csv`](results/circuit_level.csv).

## Tests

- **Every single-qubit error is corrected**, in both Qiskit and Cirq: all 27 single X/Y/Z errors, no
  error, and random non-Pauli unitary errors, each on a random input state. The test applies the inverse
  of the state preparation at the end and requires qubit 0 to read 0 on every shot. A control test checks
  that two errors in one block *do* cause a logical error.
- **Fault tolerance, checked exhaustively:** every possible single fault (each of 285 locations × each
  Pauli the noise model can put there, 1,983 faults per input) is injected alone into the noisy cycle.
  **None causes a logical error** with the cat-state extraction; with naive extraction 96 of 2,382 do.
  This is the actual definition of fault tolerance, and the reason the plotted slope is 2.

## Run it

```sh
uv sync
uv run python -m pytest        # ~30 seconds
uv run python sweep.py         # ~12 minutes on 16 cores: results/*.csv, plots/*.png
```

`shor_qiskit.py` has the encoder, the measurement gadgets, the correction and all three circuits;
`shor_cirq.py` is a separate Cirq implementation of the round and the data-only noise; `sweep.py` runs the
sweeps across worker processes and draws the figures.

**Modelling choices worth knowing:** encoding and final decoding are ideal (a plain encoder would spread a
single fault to many qubits and swamp the comparison); Pauli corrections are noiseless (on hardware they
are classical frame updates); there is no idle noise; a shot whose cat-state check fails is discarded,
which gives the same statistics as retrying the cat because the cat has not touched the data yet.
