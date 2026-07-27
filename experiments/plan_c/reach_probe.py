"""Cheap mechanism check (TRUE ARG only, no SINGER) — which knob actually raises REACHABILITY?

Before spending SINGER compute on the age x Ne_admix scan, verify the premise: reachability = at a query
locus (true ancestry a), does a correct-ancestry REFERENCE have TMRCA < T_split in the TRUE local tree
(a valid below-split re-attach target)? This is a pure function of the demography. Scan it over
Ne_admix, T_admix, and the [T_admix, T_split] WINDOW to see which knob moves it.

Prediction under review: does LARGE Ne_admix raise reachability (my scan hypothesis), or is it the
WINDOW T_split - T_admix (Ne_source-limited coalescence in the source pop)?

Run:  pixi run --manifest-path ../../pyproject.toml python reach_probe.py
"""
from __future__ import annotations
import os
import numpy as np
import tskit
from e3_reach_scan import var_ne_demography
from _harness import mean_ci


def reachability(sim, T_split, n_grid=200):
    ts = sim.ts
    labels = {int(k): int(v) for k, v in sim.labels.items()}
    truth = sim.truth_states
    nt = ts.tables.nodes.time
    grid = np.linspace(0, float(ts.sequence_length), n_grid, endpoint=False)

    def truth_at(tracts, x):
        for (l, r, s) in tracts:
            if l <= x < r:
                return int(s)
        return int(tracts[-1][2])

    reach = tot = 0.0
    for q in sim.queries:
        for x in grid:
            a = truth_at(truth[q], x)
            tree = ts.at(x)
            tot += 1
            # correct-ancestry ref with TMRCA < T_split?
            for ref, pop in labels.items():
                if pop != a:
                    continue
                m = tree.mrca(q, ref)
                if m != tskit.NULL and nt[m] < T_split:
                    reach += 1
                    break
    return reach / tot if tot else float("nan")


def run(cells, seeds):
    from tspaint.sim import simulate_admixture
    Ne_s, T_split, L, r = 1e4, 1e4, 1e5, 1e-8
    print(f"{'Ne_admix':>10}{'T_admix':>9}{'window':>8}{'a/2Nadm':>9}{'REACHABILITY':>14}")
    out = {}
    for (Ne_admix, T_admix) in cells:
        vals = []
        for seed in seeds:
            sim = simulate_admixture(var_ne_demography(Ne_s, Ne_admix, T_split, T_admix),
                                     n_query=10, n_reference=10, sequence_length=L,
                                     recombination_rate=r, random_seed=seed)
            vals.append(reachability(sim, T_split))
        m, c = mean_ci(vals)
        out[(Ne_admix, T_admix)] = (m, c)
        print(f"{Ne_admix:>10.0e}{T_admix:>9.0f}{T_split - T_admix:>8.0f}{T_admix/(2*Ne_admix):>9.3f}"
              f"{m:>10.2f}±{c:<4.2f}")
    return out


if __name__ == "__main__":
    seeds = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6").split(",")]
    # Cross Ne_admix {1e4, 1e5} with T_admix {2000, 5000, 8000} to separate the Ne_admix effect from
    # the window (T_split - T_admix) effect.
    cells = [(ne, ta) for ne in (1e4, 1e5) for ta in (2000.0, 5000.0, 8000.0)]
    out = run(cells, seeds)
    print("\nInterpretation:")
    print("  If reachability tracks the WINDOW (falls as T_admix->T_split) and is ~flat in Ne_admix,")
    print("  the scan hypothesis (large Ne_admix rescues reach) is WRONG — the knob is the window/age.")
    print("  If large Ne_admix raises reach at fixed old T_admix, the hypothesis holds -> run the scan.")
