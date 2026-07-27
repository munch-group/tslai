"""E3 attribution — of SINGER's excess mis-paint, how much is even STRUCTURE error?

Follow-up to the E3 gate (plans/PLAN_C0_E3_design.md §8). The gate found the oracle gap (true ARG -
single SINGER) is real but the locally-repairable `pull` share is small, and I labelled the residual
"diffuse topology error". That over-claims: the SINGER-vs-true gap bundles >=4 sources and only ONE is
what the PLAN C build (structured-coalescent prior) targets --
  (1) STRUCTURE: panmictic prior -> demographically IMPOSSIBLE coalescences  [the build's target]
  (2) SMC vs SMC' model approximation                                        [orthogonal]
  (3) non-exact / under-mixed MCMC                                           [orthogonal]
  (4) too few mutations to identify the true ARG                             [irreducible; no prior fixes it]
My gate cannot separate these. This script isolates (1) with a demographic test.

Classification at each FIX locus (member wrong AND true right), for query q with true ancestry a,
using q's NEAREST labelled reference (pop p*, coalescence time t*):
  * STRUCTURE (impossible_pull): p* != a AND t* < T_split
        -> a's lineage and p*'s (pure-source) lineage coalescing below the split is FORBIDDEN by the
           demography; only the panmictic prior allows it. Tight upper bound on the build's reach.
  * deep_pull: p* != a AND t* >= T_split -> wrong neighbour but ALLOWED (both in the ancestral pop
           above the split) -> genuine deep co-ancestry / information limit, NOT structure.
  * diffuse: p* == a (nearest ref already correct) OR none reachable -> subtree shape / SMC / MCMC / info.

CAVEAT (baked in): t* is SINGER's INFERRED time, so `t* < T_split` conflates topology violations with
dating error. The crosspop work found 64-88% of below-split cross-pop coalescences survive re-dating
(are topological), so structure_share slightly OVER-estimates the true structure component -- the safe
direction for a NO-GO refinement (small over-estimate => real component smaller still).

Run:  pixi run --manifest-path ../../pyproject.toml python e3_attribution.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
import tskit

from _harness import mean_ci

# The two highest-addressable gate cells (most likely to carry structure signal): moderate age 0.30
# and archaic age 2.0. (T_split, T_admix, note)
CELLS = [
    (10000, 6000,  "moderate Fst.33, age 0.30"),
    (50000, 40000, "archaic Fst.71, age 2.00"),
]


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


def _nearest_ref(tree, q, ref_ids, node_time):
    """(pop, tmrca) of q's nearest labelled reference in this local tree; (None, inf) if none reachable."""
    best_t, best_pop = np.inf, None
    for r, pop in ref_ids.items():
        m = tree.mrca(q, r)
        if m == tskit.NULL:
            continue
        t = node_time[m]
        if t < best_t:
            best_t, best_pop = t, pop
    return best_pop, best_t


def attribute(g, q, member_segs, true_segs, truth, ref_ids, node_time, grid, T_split):
    """Per (member, query): fix mass, split into structure / deep-pull / diffuse."""
    fix = struct = deep = diff = 0.0
    dx = grid[1] - grid[0]
    for x in grid:
        t = _truth(truth, x)
        if _call(member_segs, x) == t or _call(true_segs, x) != t:   # fix loci only
            continue
        fix += dx
        p, tm = _nearest_ref(g.at(x), q, ref_ids, node_time)
        if p is None or p == t:
            diff += dx                       # nearest ref correct (or none) -> not a pull
        elif tm < T_split:
            struct += dx                     # opposite ancestry AND below split -> IMPOSSIBLE (structure)
        else:
            deep += dx                       # opposite ancestry but above split -> allowed (deep/info)
    return fix, struct, deep, diff


def cell(T_split, T_admix, seed, cfg):
    from tspaint.experiments import _admixture_truth_setup
    from tspaint.io import singer
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table

    Ne, L, r, mu = cfg["Ne"], cfg["L"], cfg["r"], cfg["mu"]
    ts, tsm, labels, queries, truth = _admixture_truth_setup(
        T_admix=T_admix, n_admix=cfg["n_adm"], n_ref=cfg["n_ref"], sequence_length=L,
        recombination_rate=r, Ne=Ne, T_split=T_split, f_A=0.5, mutation_rate=mu, seed=seed)
    ref_ids = {int(k): int(v) for k, v in labels.items()}

    def paint(gg, res):
        em = build_emissions(gg, labels, res.w, res.pi)
        return posterior_table(gg, res.Q, res.pi, em, focal=queries)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ens = singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=cfg["ts"], mcmc_step=cfg["thin"],
                         mcmc_burnin=cfg["burnin"], _seed=cfg["singer_seed"] + seed, polegon=False)
        ens = ens if isinstance(ens, list) else [ens]
        res_s = fit(ens, [labels] * len(ens), K=2, Q0=None, max_iter=cfg["max_iter"],
                    estimate_pi=False, n_jobs=1)
        res_t = fit([ts], [labels], K=2, Q0=None, max_iter=cfg["max_iter"], estimate_pi=False, n_jobs=1)

    member_tracks = [paint(gg, res_s) for gg in ens]
    true_tracks = paint(ts, res_t)
    grid = np.linspace(0, float(ts.sequence_length), cfg["n_grid"], endpoint=False)

    fix = struct = deep = diff = 0.0
    for gg, mt in zip(ens, member_tracks):
        nt = {int(n): float(t) for n, t in enumerate(gg.tables.nodes.time)}
        for q in queries:
            f, s, d, x = attribute(gg, q, mt[q], true_tracks[q], truth[q], ref_ids, nt, grid, T_split)
            fix += f; struct += s; deep += d; diff += x
    return dict(T_split=T_split, T_admix=T_admix, seed=seed, sites=int(tsm.num_sites), M=len(ens),
                fix_mass=fix, structure_of_fix=(struct / fix) if fix else float("nan"),
                deeppull_of_fix=(deep / fix) if fix else float("nan"),
                diffuse_of_fix=(diff / fix) if fix else float("nan"))


def main(cells, seeds, out_path, cfg):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(r["T_split"], r["T_admix"], r["seed"]) for r in rows}
    for (T_split, T_admix, note) in cells:
        for seed in seeds:
            if (T_split, T_admix, seed) in done:
                continue
            row = cell(T_split, T_admix, seed, cfg); row["note"] = note
            rows.append(row)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {note} s={seed} sites={row['sites']} | of fix-mass: STRUCTURE={row['structure_of_fix']:.2f} "
                  f"deep-pull={row['deeppull_of_fix']:.2f} diffuse={row['diffuse_of_fix']:.2f}", flush=True)

    print("\n===== E3 attribution: of SINGER's excess mis-paint (fix-mass), what is STRUCTURE? (95% t-CI) =====")
    print(f"{'cell':<28}{'STRUCTURE (build target)':>26}{'deep-pull':>13}{'diffuse':>11}")
    for (T_split, T_admix, note) in cells:
        sub = [x for x in rows if x["T_split"] == T_split and x["T_admix"] == T_admix]
        if not sub:
            continue
        s, sc = mean_ci([x["structure_of_fix"] for x in sub])
        dp, _ = mean_ci([x["deeppull_of_fix"] for x in sub])
        df, _ = mean_ci([x["diffuse_of_fix"] for x in sub])
        print(f"{note:<28}{s:>18.2f} ±{sc:<5.2f}{dp:>13.2f}{df:>11.2f}")
    print("\nSTRUCTURE = the demographically-impossible (below-split, wrong-ancestry) share a structured")
    print("prior could fix; deep-pull + diffuse = SMC / MCMC / non-identifiability the build does NOT touch.")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/e3_attribution.jsonl")
    cfg = dict(Ne=1e4, L=1e5, r=1e-8, mu=1.2e-8, n_adm=10, n_ref=10,
               ts=int(os.environ.get("TS", 8)), thin=int(os.environ.get("THIN", 50)),
               burnin=int(os.environ.get("BURNIN", 200)), singer_seed=100,
               max_iter=20, n_grid=int(os.environ.get("NGRID", 300)))
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8").split(",")]
    if os.environ.get("SMOKE"):
        cfg.update(ts=3, thin=20, burnin=40, n_grid=120)
        main([CELLS[0]], [1], OUT, cfg)
    else:
        main(cells=CELLS, seeds=SEEDS, out_path=OUT, cfg=cfg)
