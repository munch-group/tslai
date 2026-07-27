"""E3 reach — pinning the build's reach in [local 0.13, structure 0.46] (two-population).

The attribution (e3_attribution.py) found ~46% of SINGER's excess mis-paint is STRUCTURE error
(demographically-impossible below-split wrong-ancestry pulls), but the gate's greedy `addressable`
(correct ref at <= pull depth) was only ~0.13-0.23. The build's true reach lies between: a co-ancestry
threading move can fix an impossible pull IFF a CORRECT-ancestry reference is available to re-attach to
at a comparable (below-split) depth. So the pinning metric, per impossible-pull locus:

    reachable  = a reference of the query's TRUE ancestry has coalescence time < T_split
                 (a valid, shallow, correct target exists) -> the build CAN fix it.
    unreachable= the only correct-ancestry refs are ABOVE the split -> the correct lineage is not local;
                 fixing needs non-local rethreading the local co-ancestry move does not do.

reach = reachable_structure / fix_mass  ->  where in [0.13, 0.46] the local build actually lands.

Run:  pixi run --manifest-path ../../pyproject.toml python e3_reach.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
import tskit

from _harness import mean_ci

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


def _ref_tmrcas(tree, q, ref_ids, node_time):
    """(nearest_pop, nearest_tmrca, {pop: min tmrca to that pop}) over labelled refs; (None, inf, {})."""
    best_t, best_pop, per_pop = np.inf, None, {}
    for r, pop in ref_ids.items():
        m = tree.mrca(q, r)
        if m == tskit.NULL:
            continue
        t = node_time[m]
        if t < per_pop.get(pop, np.inf):
            per_pop[pop] = t
        if t < best_t:
            best_t, best_pop = t, pop
    return best_pop, best_t, per_pop


def attribute(g, q, member_segs, true_segs, truth, ref_ids, node_time, grid, T_split):
    fix = struct = reach = unreach = 0.0
    dx = grid[1] - grid[0]
    for x in grid:
        t = _truth(truth, x)
        if _call(member_segs, x) == t or _call(true_segs, x) != t:
            continue
        fix += dx
        p, tm, per_pop = _ref_tmrcas(g.at(x), q, ref_ids, node_time)
        if p is None or p == t or tm >= T_split:
            continue                                   # not an impossible pull (diffuse or deep-pull)
        struct += dx                                   # impossible pull (structure)
        if per_pop.get(t, np.inf) < T_split:           # a correct-ancestry ref exists below the split
            reach += dx
        else:
            unreach += dx
    return fix, struct, reach, unreach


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

    fix = struct = reach = unreach = 0.0
    for gg, mt in zip(ens, member_tracks):
        nt = {int(n): float(t) for n, t in enumerate(gg.tables.nodes.time)}
        for q in queries:
            f, s, rr, u = attribute(gg, q, mt[q], true_tracks[q], truth[q], ref_ids, nt, grid, T_split)
            fix += f; struct += s; reach += rr; unreach += u
    return dict(T_split=T_split, T_admix=T_admix, seed=seed, sites=int(tsm.num_sites), M=len(ens),
                structure_of_fix=(struct / fix) if fix else float("nan"),
                reach_of_fix=(reach / fix) if fix else float("nan"),
                reach_of_structure=(reach / struct) if struct else float("nan"))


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
            print(f"  {note} s={seed} | structure={row['structure_of_fix']:.2f} "
                  f"REACHABLE(of fix)={row['reach_of_fix']:.2f} reach/structure={row['reach_of_structure']:.2f}",
                  flush=True)

    print("\n===== E3 reach: the LOCAL build's reachable share of the excess mis-paint (95% t-CI) =====")
    print(f"{'cell':<28}{'structure':>12}{'REACHABLE(build)':>18}{'reach/structure':>18}")
    for (T_split, T_admix, note) in cells:
        sub = [x for x in rows if x["T_split"] == T_split and x["T_admix"] == T_admix]
        if not sub:
            continue
        s, sc = mean_ci([x["structure_of_fix"] for x in sub])
        r, rc = mean_ci([x["reach_of_fix"] for x in sub])
        rs, _ = mean_ci([x["reach_of_structure"] for x in sub])
        print(f"{note:<28}{s:>8.2f}±{sc:<4.2f}{r:>12.2f}±{rc:<4.2f}{rs:>18.2f}")
    print("\nREACHABLE = impossible-pull WITH a correct-ancestry ref below the split (build CAN re-attach).")
    print("If REACHABLE ~ 0.13 the local NO-GO is firm; if ~ structure (0.46) even the LOCAL build revisits.")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/e3_reach.jsonl")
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
