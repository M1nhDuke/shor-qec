"""Level 4: inject every possible single fault, one at a time, into the noisy error-correction cycle.

Fault tolerant means no single fault can cause a logical error. The naive circuit is not.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import shor_qiskit as sq


def single_fault_failures(cat):
    """(number of single faults tried, [(basis, location, kind, Pauli) that cause an accepted logical error])."""
    tried, bad = 0, []
    for basis in "0+":
        probe = sq.SingleFault()
        sq.cycle_circuit(basis, cat, probe)
        faults = [(i, P) for i, kind in enumerate(probe.kinds) for P in sq.FAULTS[kind]]
        n = os.cpu_count()
        with ProcessPoolExecutor(n) as pool:  # Aer spends ~10 ms per circuit, so spread them out
            found = pool.map(sq.malignant_faults, [basis] * n, [cat] * n, [faults[k::n] for k in range(n)])
        tried += len(faults)
        bad += [(basis, i, probe.kinds[i], P) for chunk in found for i, P in chunk]
    return tried, sorted(bad)


def test_no_faults_no_failures():
    for cat in (False, True):
        for basis in "0+":
            counts = sq.SIM.run(sq.cycle_circuit(basis, cat, sq.SingleFault()), shots=50).result().get_counts()
            assert sq.tally(counts, postselect=True) == (50, 0)


def test_fault_tolerant_cycle_survives_every_single_fault():
    tried, bad = single_fault_failures(cat=True)
    print(f"\nfault-tolerant: {tried} single faults tried, {len(bad)} cause a logical error")
    assert bad == []


def test_naive_cycle_has_a_single_fault_that_causes_a_logical_error():
    tried, bad = single_fault_failures(cat=False)
    print(f"\nnaive: {tried} single faults tried, {len(bad)} cause a logical error, e.g. {bad[:3]}")
    assert bad
