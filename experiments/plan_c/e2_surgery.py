"""E2 (co-ancestry surgery) + E2.5 (likelihood-arrested surgery), with confidence intervals.

PLAN C0 gates E2 / E2.5 (plans/PLAN_C0_prelim_experiments.md). Re-measures the load-bearing pull-rate
baselines with CIs over seeds:

  * SINGER            — panmictic-prior topology (naive).
  * surgery (E2)      — greedy co-ancestry SPR, data-BLIND: over-sorts past the truth (too strong).
  * surgery+arrest    — E2.5: the same SPR but a regraft is accepted only if it does not increase the
                        parsimony (mutation) cost beyond a threshold. Tests the build's DEFINING thesis
                        (soft co-ancestry x data likelihood lands AT the floor, not the over-sort).
  * true floor        — the true ARG's pull (the target).

Run:  pixi run --manifest-path pyproject.toml python experiments/plan_c/e2_surgery.py
"""
from __future__ import annotations
import json
import sys
import warnings
import numpy as np

from _harness import (clean_split_ts, pop_of_samples, extract, pull_rate, surgery,
                      site_carriers, parsimony, mean_ci)


def parsimony_accept(carrier_list, threshold=0):
    def accept(cur, cand):
        pc, cc, _ = cur
        pn, cn, _ = cand
        return parsimony(pn, cn, carrier_list) <= parsimony(pc, cc, carrier_list) + threshold
    return accept


def carriers_for_tree(sc_sorted, left, right):
    """carrier sets of sites whose position is in [left, right)."""
    return [c for pos, c in sc_sorted if left <= pos < right]


def member_pulls(g, samples, is_pop, T_split, sc_sorted, threshold):
    nt = g.tables.nodes.time
    tot = ps = po = pa = 0.0
    for tree in g.trees():
        sp = tree.span
        if sp <= 0:
            continue
        left, right = tree.interval
        clist = carriers_for_tree(sc_sorted, left, right)
        budget = 6 * len(samples)
        # SINGER (before)
        par, ch, tm = extract(tree, nt)
        ps += sp * pull_rate(par, tm, samples, is_pop)
        # E2 unconstrained (data-blind)
        par, ch, tm = extract(tree, nt)
        surgery(par, ch, tm, samples, is_pop, T_split, budget, accept=None)
        po += sp * pull_rate(par, tm, samples, is_pop)
        # E2.5 parsimony-arrested
        par, ch, tm = extract(tree, nt)
        surgery(par, ch, tm, samples, is_pop, T_split, budget,
                accept=parsimony_accept(clist, threshold))
        pa += sp * pull_rate(par, tm, samples, is_pop)
        tot += sp
    return ps / tot, po / tot, pa / tot


def true_pull(ts, samples, is_pop):
    nt = ts.tables.nodes.time
    tot = p = 0.0
    for tree in ts.trees():
        sp = tree.span
        if sp <= 0:
            continue
        par, _ch, tm = extract(tree, nt)
        tot += sp
        p += sp * pull_rate(par, tm, samples, is_pop)
    return p / tot


def main(depths, seeds, tsn, threshold, out_path, mu=1.2e-8):
    Ne, n, L, r = 1e4, 10, 2e5, 1e-8
    rows = []
    for T_split in depths:
        for seed in seeds:
            ts = clean_split_ts(T_split, Ne=Ne, n=n, L=L, r=r, seed=seed)
            samples = [int(s) for s in ts.samples()]
            is_pop = pop_of_samples(ts, n)
            tsm = msprime_mutate(ts, mu, seed)
            sc_sorted = sorted(site_carriers(tsm).items())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ens = run_singer(tsm, Ne, mu, r, tsn, seed)
            tp = true_pull(ts, samples, is_pop)
            S, O, A = [], [], []
            for g in ens:
                s, o, a = member_pulls(g, samples, is_pop, T_split, sc_sorted, threshold)
                S.append(s); O.append(o); A.append(a)
            row = dict(T_split=T_split, seed=seed, sites=int(tsm.num_sites), M=len(ens),
                       true_pull=tp, singer_pull=float(np.mean(S)),
                       oversort_pull=float(np.mean(O)), arrest_pull=float(np.mean(A)))
            rows.append(row)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"T={T_split:.0f} s={seed} sites={row['sites']} | pull: SINGER={row['singer_pull']:.3f} "
                  f"E2(blind)={row['oversort_pull']:.3f} E2.5(arrest)={row['arrest_pull']:.3f} "
                  f"true={tp:.3f}", flush=True)

    print("\n===== E2 / E2.5 baselines with 95% CI (over {} runs) =====".format(len(rows)))
    for key, lab in [("true_pull", "true floor         "), ("singer_pull", "SINGER (naive)     "),
                     ("oversort_pull", "E2 surgery (blind) "), ("arrest_pull", "E2.5 (lik-arrested)")]:
        m, ci = mean_ci([r[key] for r in rows])
        print(f"  {lab}: {m:.3f} ± {ci:.3f}")
    # per-depth (over-sort is depth/ILS-dependent)
    for T in depths:
        sub = [r for r in rows if r["T_split"] == T]
        if not sub:
            continue
        mt, ct = mean_ci([r["true_pull"] for r in sub])
        ma, ca = mean_ci([r["arrest_pull"] for r in sub])
        mo, co = mean_ci([r["oversort_pull"] for r in sub])
        print(f"  T_split={T:.0f}: true {mt:.3f}±{ct:.3f} | E2.5 {ma:.3f}±{ca:.3f} | E2-blind {mo:.3f}±{co:.3f}")


# --- lazy heavy imports (kept out of module import for fast --help / linting) ---------------------

def msprime_mutate(ts, mu, seed):
    import msprime
    return msprime.sim_mutations(ts, rate=mu, random_seed=seed)


def run_singer(tsm, Ne, mu, r, tsn, seed):
    from tspaint.io import singer
    ens = singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=tsn, mcmc_step=30, mcmc_burnin=60, _seed=seed,
                 polegon=False)
    return ens if isinstance(ens, list) else [ens]


if __name__ == "__main__":
    import os
    OUT = os.environ.get("OUT", "/tmp/plan_c_e2_e25.jsonl")
    MU = float(os.environ.get("MU", 1.2e-8))   # 1.2e-8 ~ sparse (~400 sites); 1.2e-7 ~ dense (~4k)
    TS = int(os.environ.get("TS", 8))
    DEPTHS = [float(x) for x in os.environ.get("DEPTHS", "10000,20000").split(",")]
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6").split(",")]
    open(OUT, "w").close()
    if os.environ.get("SMOKE"):
        main([10000.0], [1], 3, threshold=0, out_path=OUT, mu=MU)
    else:
        main(DEPTHS, SEEDS, TS, threshold=0, out_path=OUT, mu=MU)   # 6 seeds x 2 depths default (CIs)
