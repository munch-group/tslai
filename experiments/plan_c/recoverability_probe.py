"""Probe 1 (recoverability) — is SINGER's painting error FIXABLE by any data-respecting method?

The reviewer's literal "reach_any" (a correct-ancestry lineage geometrically available at any depth) is
TRIVIALLY ~1: a correct reference tip's lineage is always available for a below-split attachment. So pure
topology is not the binding constraint. The real question the pivot rests on: at SINGER's painting-error
loci, does the sparse mutation data actually PREFER the correct topology, or does it prefer (or fail to
distinguish) SINGER's wrong one?

Test: carriers (derived-allele sample sets) are tree-INDEPENDENT genotype data. At each error locus,
compute the total Fitch parsimony (min mutations) of the local sites on SINGER's local tree vs the TRUE
local tree. The tree with lower parsimony fits the data better.
  * truth-preferred (true parsimony < SINGER)      -> the data supports the fix; a better sampler /
                                                       structured prior nudging toward truth-like topology
                                                       moves WITH the data -> pivot ALIVE.
  * indifferent / SINGER-preferred (true >= SINGER) -> the sparse data does not distinguish the truth from
                                                       SINGER's error (or prefers it) -> IDENTIFIABILITY
                                                       floor; no data-respecting method recovers it -> pivot
                                                       DEAD (and it explains the whole reach cap).

Error locus = SINGER paints the query WRONG and the true ARG paints it RIGHT (the recoverable-in-principle
set: the oracle 'fix' mass).

Run:  pixi run --manifest-path ../../pyproject.toml python recoverability_probe.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np

from _harness import fitch_cost, site_carriers, mean_ci
from e3_reach_scan import var_ne_demography


def tree_children(tree):
    ch = {}
    for u in tree.nodes():
        c = list(tree.children(u))
        if c:
            ch[u] = c
    return ch


def _call(segs, x):
    for s in segs:
        if s.left <= x < s.right:
            return int(np.argmax(s.posterior))
    return int(np.argmax(segs[-1].posterior))


def _truth(tracts, x):
    for (l, r, st) in tracts:
        if l <= x < r:
            return int(st)
    return int(tracts[-1][2])


def local_parsimony(tree, sc_sorted, left, right):
    """Total Fitch cost of all sites in [left, right) on this topology."""
    ch = tree_children(tree)
    roots = list(tree.roots)
    total = 0
    for pos, carr in sc_sorted:
        if left <= pos < right:
            total += fitch_cost(ch, roots, carr)
        elif pos >= right:
            break
    return total


def cell(T_admix, mu, seed, cfg):
    from tspaint.sim import simulate_admixture
    from tspaint.io import singer
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    import msprime

    Ne_s, L, r, T_split = cfg["Ne_source"], cfg["L"], cfg["r"], cfg["T_split"]
    demo = var_ne_demography(Ne_s, Ne_s, T_split, T_admix)
    sim = simulate_admixture(demo, n_query=cfg["n_query"], n_reference=cfg["n_ref"],
                             sequence_length=L, recombination_rate=r, random_seed=seed)
    ts = sim.ts
    labels, queries, truth = sim.labels, sim.queries, sim.truth_states
    tsm = msprime.sim_mutations(ts, rate=mu, random_seed=seed, model=msprime.BinaryMutationModel())
    sc_sorted = sorted(site_carriers(tsm).items())

    def paint(gg, res):
        em = build_emissions(gg, labels, res.w, res.pi)
        return posterior_table(gg, res.Q, res.pi, em, focal=queries)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ens = singer(tsm, _Ne=Ne_s, _m=mu, _r=r, ts=cfg["ts"], mcmc_step=cfg["thin"],
                         mcmc_burnin=cfg["burnin"], _seed=cfg["singer_seed"] + seed, polegon=False)
        ens = ens if isinstance(ens, list) else [ens]
        g = ens[0]                                      # a single posterior draw suffices for a topology probe
        res_s = fit([g], [labels], K=2, Q0=None, max_iter=cfg["max_iter"], estimate_pi=False, n_jobs=1)
        res_t = fit([ts], [labels], K=2, Q0=None, max_iter=cfg["max_iter"], estimate_pi=False, n_jobs=1)
    s_tracks = paint(g, res_s)
    t_tracks = paint(ts, res_t)

    def n_sites(sc, l, rr):
        return sum(1 for pos, _ in sc if l <= pos < rr)

    grid = np.linspace(0, float(ts.sequence_length), cfg["n_grid"], endpoint=False)
    n_err = truth_pref = tie = singer_pref = 0
    dpars = []; nsites_err = []; tie_with_sites = tie_empty = 0
    for q in queries:
        for x in grid:
            a = _truth(truth[q], x)
            if _call(s_tracks[q], x) == a or _call(t_tracks[q], x) != a:
                continue                                # not a recoverable error (SINGER right, or true wrong)
            n_err += 1
            st = g.at(x); tt = ts.at(x)
            l = max(st.interval[0], tt.interval[0]); rr = min(st.interval[1], tt.interval[1])
            if rr <= l:
                continue
            ns = n_sites(sc_sorted, l, rr); nsites_err.append(ns)
            ps = local_parsimony(st, sc_sorted, l, rr)
            pt = local_parsimony(tt, sc_sorted, l, rr)
            dpars.append(ps - pt)                        # >0 => SINGER needs MORE mutations => truth fits better
            if pt < ps:
                truth_pref += 1
            elif pt == ps:
                tie += 1
                if ns > 0:
                    tie_with_sites += 1                  # meaningful tie: data present but non-discriminating
                else:
                    tie_empty += 1                       # trivial tie: no local sites
            else:
                singer_pref += 1
    n = truth_pref + tie + singer_pref
    return dict(T_admix=T_admix, mu=mu, seed=seed, sites=int(tsm.num_sites), n_err_loci=n,
                frac_truth_preferred=(truth_pref / n) if n else float("nan"),
                frac_tie=(tie / n) if n else float("nan"),
                frac_singer_preferred=(singer_pref / n) if n else float("nan"),
                mean_parsimony_gap=float(np.mean(dpars)) if dpars else float("nan"),
                mean_local_sites=float(np.mean(nsites_err)) if nsites_err else float("nan"),
                tie_with_sites=(tie_with_sites / tie) if tie else float("nan"),
                frac_tie_meaningful=(tie_with_sites / n) if n else float("nan"))


def main(seeds, out_path, cfg):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {r["seed"] for r in rows}
    for seed in seeds:
        if seed in done:
            continue
        row = cell(cfg["T_admix"], cfg["mu"], seed, cfg)
        rows.append(row)
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  seed={seed} err_loci={row['n_err_loci']} sites/locus={row['mean_local_sites']:.1f} | "
              f"truth-pref={row['frac_truth_preferred']:.2f} tie={row['frac_tie']:.2f} "
              f"(meaningful {row['tie_with_sites']:.2f}) singer-pref={row['frac_singer_preferred']:.2f} "
              f"| pars gap (S−t)={row['mean_parsimony_gap']:+.2f}", flush=True)

    print("\n===== Probe 1 (recoverability), archaic testbed (95% t-CI over seeds) =====")
    for key, lab in [("frac_truth_preferred", "data PREFERS truth (fixable)   "),
                     ("frac_tie", "data indifferent (identifiab.)"),
                     ("frac_singer_preferred", "data prefers SINGER (identif.) ")]:
        m, c = mean_ci([r[key] for r in rows])
        print(f"  {lab}: {m:.2f} ± {c:.2f}")
    m, c = mean_ci([r["mean_parsimony_gap"] for r in rows])
    print(f"  mean local parsimony gap (SINGER − true), >0 = truth fits better: {m:+.2f} ± {c:.2f}")
    ms, cs = mean_ci([r["mean_local_sites"] for r in rows])
    mt, ct = mean_ci([r["tie_with_sites"] for r in rows])
    print(f"  mean local sites at error loci: {ms:.1f} ± {cs:.1f}  | of ties, share WITH local sites "
          f"(meaningful, not empty-interval): {mt:.2f} ± {ct:.2f}")
    print("\nGO (pivot alive) if data PREFERS truth at a large fraction of error loci (SINGER suboptimal,")
    print("fixable). STOP (pivot dead) if mostly tie/SINGER-preferred (identifiability floor).")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/recoverability.jsonl")
    cfg = dict(Ne_source=1e4, L=1e5, r=1e-8, mu=1.2e-8, n_query=10, n_ref=10, T_split=5e4, T_admix=2e4,
               ts=int(os.environ.get("TS", 8)), thin=int(os.environ.get("THIN", 50)),
               burnin=int(os.environ.get("BURNIN", 200)), singer_seed=400,
               max_iter=20, n_grid=int(os.environ.get("NGRID", 300)))
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6").split(",")]
    if os.environ.get("SMOKE"):
        cfg.update(ts=3, thin=20, burnin=40, n_grid=120)
        main([1], OUT, cfg)
    else:
        main(SEEDS, OUT, cfg)
