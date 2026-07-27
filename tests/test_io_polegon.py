"""POLEGON node-age recalibration of SINGER output (CLAUDE.md §6, §7.4).

Unit tests (no binary): the plain-text-table port round-trips through the SINGER reader; the
missing-binary and no-mutations paths raise. Integration tests (opt-in, need the built ``polegon``
binary — ``tspaint install polegon`` or ``$TSPAINT_POLEGON``): recalibration changes only node ages.
"""
import os

import numpy as np
import pytest
import tskit

import msprime

from tspaint import io
from tspaint.io_singer import (_polegon_recalibrate, _write_polegon_tables, _read_singer_arg,
                               polegon_binary_path, DEFAULT_SINGER)


def _sim(seed=1, L=5e4, n=8):
    ts = msprime.sim_ancestry(n, sequence_length=L, recombination_rate=1e-8,
                              population_size=1000, random_seed=seed)
    return msprime.sim_mutations(ts, rate=2.5e-7, random_seed=seed)


def _polegon_available():
    return os.path.exists(os.environ.get("TSPAINT_POLEGON") or polegon_binary_path())


needs_polegon = pytest.mark.skipif(not _polegon_available(),
                                   reason="polegon binary not built (tspaint install polegon)")


def test_write_polegon_tables_roundtrips_topology(tmp_path):
    """The node/branch/mut tables tspaint writes for POLEGON read back (via the SINGER reader) to
    the same topology and sites — proving the format contract with the C++ binary."""
    ts = _sim()
    nf = str(tmp_path / "a_nodes.txt")
    bf = str(tmp_path / "a_branches.txt")
    mf = str(tmp_path / "a_muts.txt")
    _write_polegon_tables(ts, nf, bf, mf)
    # Root branches carry parent == -1 and are dropped by the reader; the reader rebuilds the ARG.
    branches = np.loadtxt(bf)
    assert (branches[:, 2] == -1).any(), "expected synthetic root branches (parent=-1)"
    rebuilt = _read_singer_arg(nf, bf, mf)
    assert rebuilt.num_edges == ts.num_edges
    assert rebuilt.num_samples == ts.num_samples
    # every original site position survives (SINGER-format sites use the same positions)
    orig_pos = set(np.round(ts.tables.sites.position, 6))
    new_pos = set(np.round(rebuilt.tables.sites.position, 6))
    assert orig_pos == new_pos


def test_recalibrate_missing_binary_raises(tmp_path):
    ts = _sim()
    with pytest.raises(FileNotFoundError, match="tspaint install polegon"):
        _polegon_recalibrate(ts, mutation_rate=2.5e-7,
                             polegon_bin=str(tmp_path / "does_not_exist"))


def test_recalibrate_needs_mutations(tmp_path):
    bare = msprime.sim_ancestry(6, sequence_length=1e4, recombination_rate=1e-8,
                                population_size=1000, random_seed=3)
    with pytest.raises(ValueError, match="mapped mutations"):
        _polegon_recalibrate(bare, mutation_rate=2.5e-7,
                             polegon_bin=str(tmp_path / "unused"))


def test_singer_polegon_flag_requires_scalar_rate():
    """singer(polegon=True) driven by a SINGER mut_map (no scalar _m) fails fast — the mut_map is
    not forwarded to POLEGON."""
    ts = _sim()
    with pytest.raises(ValueError, match="scalar mutation rate"):
        # _r given so SINGER's own rate resolution passes; the polegon guard then fires on _m is None.
        io.singer(ts, _Ne=1000, _mut_map="unused_map.txt", _r=1e-8, _m=None, polegon=True)


def _edge_set(ts):
    return sorted((round(e.left, 6), round(e.right, 6), e.parent, e.child) for e in ts.edges())


needs_singer_and_polegon = pytest.mark.skipif(
    not (_polegon_available() and os.path.exists(DEFAULT_SINGER)),
    reason="needs both the SINGER and POLEGON binaries")


@pytest.mark.slow
@needs_singer_and_polegon
def test_polegon_lift_experiment_runs():
    """The POLEGON-lift driver runs end to end and returns the base/polegon A/B scores."""
    from tspaint.experiments import polegon_lift_experiment
    r = polegon_lift_experiment(sequence_length=4e4, n_admix=6, n_ref=6, n_singer=4,
                                thin=2, burn_in=2, polegon_samples=20, polegon_thin=3,
                                polegon_scaling=2, max_iter=4, seed=1)
    assert r["M"] >= 1
    for k in ("base_merged", "polegon_merged", "true_merged",
              "base_tmrca_relerr", "polegon_tmrca_relerr", "base_ece", "polegon_ece"):
        assert np.isfinite(r[k])
    assert 0.0 <= r["base_merged"] <= 1.0 and 0.0 <= r["polegon_merged"] <= 1.0


@needs_polegon
def test_recalibrate_changes_only_node_ages():
    ts = _sim()
    out = _polegon_recalibrate(ts, mutation_rate=2.5e-7, num_samples=20, thin=5, scaling_rep=3)
    # topology and mutations identical (edges are the same SET; sort() may reorder rows because the
    # node times changed)
    assert out.num_nodes == ts.num_nodes
    assert _edge_set(out) == _edge_set(ts)
    assert out.num_mutations == ts.num_mutations
    # sample nodes stay at time 0; node ages changed and stay monotonic
    samples = list(ts.samples())
    assert np.allclose(out.tables.nodes.time[samples], 0.0)
    assert not np.allclose(out.tables.nodes.time, ts.tables.nodes.time)
    for tree in out.trees():
        for u in tree.nodes():
            p = tree.parent(u)
            if p != tskit.NULL:
                assert out.tables.nodes.time[p] > out.tables.nodes.time[u]
