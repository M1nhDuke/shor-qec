"""Regenerate results/*.csv, plots/*.png and the circuit diagrams used in the README.

    uv run python sweep.py        # about 12 minutes on 16 cores

Level 2 (data-only noise) in Qiskit with a Cirq cross-check, and level 4 (circuit-level noise,
naive vs fault-tolerant extraction) in Qiskit. Each point samples each input basis (|0>, |+>)
until it has MIN_FAILS logical failures or reaches MAX_SHOTS; the rate is the mean of the two.
"""
import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

import shor_cirq as sc
import shor_qiskit as sq

CHUNK, BATCH = 2500, 16             # shots per worker job, jobs per batch (fixed, so seeds reproduce)
MIN_FAILS, MAX_SHOTS = 100, 400_000  # per input basis
P_CODE = np.geomspace(5e-3, 0.3, 9)
P_CIRCUIT = np.geomspace(3e-4, 1e-2, 7)
P_CIRQ = P_CODE[5:8]                 # Cirq is ~40x slower per shot: one batch per basis at 3 of the Qiskit points
RESULTS, PLOTS = Path("results"), Path("plots")
FIELDS = ["series", "p", "shots", "accepted", "failures", "rate", "stderr", "acceptance"]

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"


# --- sampling ---------------------------------------------------------------------------------

def qiskit_job(series, p, basis, seed):
    """CHUNK shots -> (accepted, failures). series: 'shor (qiskit)', 'naive' or 'fault-tolerant'."""
    if series == "shor (qiskit)":
        qc = sq.code_capacity_circuit(basis, p)
    else:
        qc = sq.cycle_circuit(basis, series == "fault-tolerant", sq.depolarizing(p))
    # Aer seeds shot k with seed + k, so job seeds are spaced CHUNK apart
    counts = sq.SIM.run(qc, shots=CHUNK, seed_simulator=seed * CHUNK).result().get_counts()
    return sq.tally(counts, postselect=series == "fault-tolerant")


def cirq_job(series, p, basis, seed):
    return CHUNK, int(sc.run(sc.code_capacity_circuit(basis, p), CHUNK, seed).sum())


def sample(pool, job, series, p, seeds, min_fails, max_shots):
    per_basis = []
    for basis in "0+":
        shots = accepted = failures = 0
        while failures < min_fails and shots < max_shots:
            futures = [pool.submit(job, series, p, basis, next(seeds)) for _ in range(BATCH)]
            for f in futures:
                a, n = f.result()
                accepted, failures = accepted + a, failures + n
            shots += CHUNK * BATCH
        per_basis.append((shots, accepted, failures))
    rates = [n / a for _, a, n in per_basis]
    shots, accepted, failures = (sum(x) for x in zip(*per_basis))
    row = dict(series=series, p=p, shots=shots, accepted=accepted, failures=failures,
               rate=np.mean(rates), acceptance=accepted / shots,
               stderr=np.sqrt(sum(r * (1 - r) / a for r, (_, a, _) in zip(rates, per_basis))) / 2)
    print(f"{series:>16}  p={p:.2e}  rate={row['rate']:.3e} +/- {row['stderr']:.1e}  "
          f"({failures} failures / {accepted} accepted shots)", flush=True)
    return row


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def read_csv(path):
    with open(path) as f:
        return [{k: (v if k == "series" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def run_sweeps():
    RESULTS.mkdir(exist_ok=True)
    seeds = itertools.count(1)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        code = [sample(pool, qiskit_job, "shor (qiskit)", p, seeds, MIN_FAILS, MAX_SHOTS) for p in P_CODE]
        code += [sample(pool, cirq_job, "shor (cirq)", p, seeds, np.inf, 1) for p in P_CIRQ]
        write_csv(RESULTS / "code_capacity.csv", code)
        circuit = [sample(pool, qiskit_job, s, p, seeds, MIN_FAILS, MAX_SHOTS)
                   for s in ("naive", "fault-tolerant") for p in P_CIRCUIT]
        write_csv(RESULTS / "circuit_level.csv", circuit)


# --- plots ------------------------------------------------------------------------------------

def slope(rows, n=4):
    """Log-log slope over the n lowest-p points: ~2 when one fault is never enough, ~1 when it is."""
    rows = sorted((r for r in rows if r["failures"]), key=lambda r: r["p"])[:n]
    return np.polyfit(np.log([r["p"] for r in rows]), np.log([r["rate"] for r in rows]), 1)[0]


def plot(path, title, series):
    """series: [(rows, color, marker, name, draw_line)]. A bare qubit fails at 2p/3 in either basis.

    Legend only, no direct labels: the curves converge at high p, where end labels would collide.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    ax.set(xscale="log", yscale="log")
    lo = min(r["p"] for rows, *_ in series for r in rows)
    hi = max(r["p"] for rows, *_ in series for r in rows)
    grid = np.geomspace(lo, hi, 50)
    ax.plot(grid, 2 * grid / 3, "--", color=GRAY, lw=1.5, label="bare qubit (2p/3)", zorder=1)
    for rows, color, marker, name, line in series:
        rows = sorted((r for r in rows if r["failures"]), key=lambda r: r["p"])
        p, y, e = (np.array([r[k] for r in rows]) for k in ("p", "rate", "stderr"))
        label = f"{name} (slope {slope(rows):.2f})" if line else name
        ax.errorbar(p, y, yerr=e, color=color, marker=marker, ms=7, mec="white", mew=1.5,
                    lw=2 if line else 0, elinewidth=1, label=label, zorder=3 if line else 4)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=INK_2, which="both")
    ax.set_xlabel("physical error rate p", color=INK_2)
    ax.set_ylabel("logical error rate", color=INK_2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_all():
    PLOTS.mkdir(exist_ok=True)
    code = read_csv(RESULTS / "code_capacity.csv")
    circuit = read_csv(RESULTS / "circuit_level.csv")
    pick = lambda rows, s: [r for r in rows if r["series"] == s]
    plot(PLOTS / "code_capacity.png", "Data-only noise: the Shor code vs a bare qubit",
         [(pick(code, "shor (qiskit)"), BLUE, "o", "Shor code", True),
          (pick(code, "shor (cirq)"), ORANGE, "D", "Shor code, Cirq cross-check", False)])
    plot(PLOTS / "circuit_level.png", "Circuit-level noise: naive vs fault-tolerant syndrome extraction",
         [(pick(circuit, "naive"), ORANGE, "s", "naive", True),
          (pick(circuit, "fault-tolerant"), BLUE, "o", "fault-tolerant", True)])


def draw_diagrams():
    PLOTS.mkdir(exist_ok=True)
    save = lambda qc, name, **kw: qc.draw("mpl", **kw).savefig(PLOTS / name, bbox_inches="tight", dpi=110)
    save(sq.ENCODER, "encoder.png")
    save(sq.ec_circuit(), "ec_circuit.png", fold=-1)
    d = QuantumRegister(9, "d")
    naive = QuantumCircuit(d, a := QuantumRegister(1, "a"), m := ClassicalRegister(1, "m"))
    sq.x_check_bare(naive, d, a[0], range(6), m[0])
    save(naive, "x_check_naive.png", idle_wires=False)
    cat = QuantumCircuit(d, c := QuantumRegister(6, "cat"), v := QuantumRegister(1, "v"),
                         m := ClassicalRegister(6, "m"), mv := ClassicalRegister(1, "mv"))
    sq.x_check_cat(cat, d, c, v[0], range(6), m, mv[0])
    save(cat, "x_check_cat.png", idle_wires=False)
    plt.close("all")


if __name__ == "__main__":
    run_sweeps()
    plot_all()
    draw_diagrams()
