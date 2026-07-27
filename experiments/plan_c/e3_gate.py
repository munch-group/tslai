"""E3 — the REAL gate, on the P0-identified interpretable cells.

Implements the corrected design (plans/PLAN_C0_E3_design.md, after the v2 review). The v2 arm (c)
(surgery-corrected ARG) is NOT used: its guide needs a static per-sample deme label, which admixed
queries do not have (their ancestry varies along the genome AND is the estimand) -- so it is
unrunnable for queries and every resolution either leaks the oracle or entrenches SINGER's error.
It is replaced by a per-locus decomposition that speaks to the BUILD's mechanism directly.

Arms (all painted on the SAME sim, per seed -- paired):
  * (b)  true    -- paint the TRUE ARG. Oracle upper bound (loose: ~400 sites do not identify it).
  * (a') single  -- mean balanced accuracy over the individual SINGER members. THE comparator
                    (no merge dilution -- CLAUDE.md's merge-helps hunt: merging costs ~0.02 argmax).
  * (a)  merged  -- the merged SINGER painting. Descriptive (today's product).

The build-specific quantity -- ADDRESSABLE MARKET. Of SINGER's excess mis-paint mass (where a member
is wrong AND the true ARG is right = `fix`), what fraction sits at loci that a co-ancestry-guided
local threading move could repair:
  * pull      : in the member's local tree, the query's NEAREST labelled reference (min TMRCA) is of
                the WRONG local-ancestry population (vs truth). The topological error the build targets.
  * reachable : a CORRECT-ancestry reference is available in that local tree at TMRCA <= the pull
                TMRCA -- i.e. a local re-attachment target exists at no greater depth (E2's
                reachability rung, lifted to queries).
  * repairable = pull AND reachable. addressable_share = repairable_mass / fix_mass.

This uses only reference LABELS as input and the truth only to SCORE -- no surgery, no oracle in the
painted object, no ratio-with-a-near-zero-denominator gate.

Pre-registered GO/STOP: see plans/PLAN_C0_E3_design.md §6 (revised). In short --
  STOP if the oracle gap (b - a') ~ 0 in the interpretable old-admixture cells (no ARG method helps),
  or if addressable_share ~ 0 (the gap is not locally-repairable topology -> the build's mechanism
  cannot reach it). GO needs a real oracle gap that is majority locally-repairable, at OLD admixture.

Run:  pixi run --manifest-path ../../pyproject.toml python e3_gate.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
import tskit

from _harness import mean_ci

# The interpretable window (0.60 < true_bal_acc < 0.95) from the P0 map, Ne=1e4. Each entry:
# (T_split, T_admix, note). Spans the window diagonal, centred on the OLD-admixture thesis cells.
CELLS = [
    (10000, 3000,  "moderate struct (Fst.33), age 0.15"),
    (10000, 6000,  "moderate struct (Fst.33), age 0.30"),
    (20000, 12000, "strong struct (Fst.50), age 0.60"),
    (50000, 30000, "archaic (Fst.71), age 1.50 -- THE THESIS"),
    (50000, 40000, "archaic (Fst.71), age 2.00 -- THE THESIS"),
]


def _call(segs, x):
    for s in segs:
        if s.left <= x < s.right:
            return int(np.argmax(s.posterior)), s
    return int(np.argmax(segs[-1].posterior)), segs[-1]


def _truth(tracts, x):
    for (l, r, st) in tracts:
        if l <= x < r:
            return int(st)
    return int(tracts[-1][2])


def _nearest_ref(tree, q, ref_ids, node_time):
    """(pop-of-nearest, tmrca-of-nearest, {pop: min tmrca to that pop}) for labelled refs of q.

    ref_ids: {ref_node: pop 0/1}. Returns (None, inf, {}) if q reaches no labelled ref in this tree
    (isolated / separate root component -- 'no information', not an error)."""
    best_t, best_pop = np.inf, None
    per_pop = {}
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


def _member_decomp(g, q, member_segs, true_segs, truth, ref_ids, node_time, grid):
    """Per (member, query): span-weighted fix mass and the locally-repairable share of it."""
    fix = rep = tot = 0.0
    dx = grid[1] - grid[0]
    for x in grid:
        t = _truth(truth, x)
        sc, _ = _call(member_segs, x)
        tc, _ = _call(true_segs, x)
        tot += dx
        if sc == t or tc != t:          # only 'fix' loci: member wrong AND true right
            continue
        fix += dx
        tree = g.at(x)
        npop, nt, per_pop = _nearest_ref(tree, q, ref_ids, node_time)
        if npop is None:
            continue                     # no labelled ref reachable -> not a local-topology repair
        pull = (npop != t)
        reachable = (t in per_pop and per_pop[t] <= nt)   # correct-pop ref at <= the pull depth
        if pull and reachable:
            rep += dx
    return fix, rep, tot


def _ece(tracks, truth, queries, grid, nbins=10):
    """Expected calibration error of P(state 0) against local-ancestry truth (state 0 = A)."""
    conf, hit = [], []
    for q in queries:
        for x in grid:
            _, seg = _call(tracks[q], x)
            p0 = float(seg.posterior[0])
            t = _truth(truth[q], x)
            conf.append(p0 if p0 >= 0.5 else 1 - p0)
            hit.append((p0 >= 0.5) == (t == 0))
    conf, hit = np.array(conf), np.array(hit)
    e = 0.0
    for b in range(nbins):
        lo, hi = 0.5 + 0.5 * b / nbins, 0.5 + 0.5 * (b + 1) / nbins
        m = (conf >= lo) & (conf < hi if b < nbins - 1 else conf <= hi)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def gate_cell(T_split, T_admix, seed, cfg):
    from tspaint.experiments import _admixture_truth_setup
    from tspaint.io import singer
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    from tspaint.ensemble import merge_posterior_tables
    from tspaint.validate import balanced_accuracy, mean_confidence

    Ne, L, r, mu = cfg["Ne"], cfg["L"], cfg["r"], cfg["mu"]
    ts, tsm, labels, queries, truth = _admixture_truth_setup(
        T_admix=T_admix, n_admix=cfg["n_adm"], n_ref=cfg["n_ref"], sequence_length=L,
        recombination_rate=r, Ne=Ne, T_split=T_split, f_A=0.5, mutation_rate=mu, seed=seed)
    ref_ids = {int(k): int(v) for k, v in labels.items()}

    def paint(g, res):
        em = build_emissions(g, labels, res.w, res.pi)
        return posterior_table(g, res.Q, res.pi, em, focal=queries)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # em.fit Q0-saturation guard MUST error (C7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")              # SINGER's own stderr chatter only
            ens = singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=cfg["ts"], mcmc_step=cfg["thin"],
                         mcmc_burnin=cfg["burnin"], _seed=cfg["singer_seed"] + seed, polegon=False)
        ens = ens if isinstance(ens, list) else [ens]
        # Q0=None auto-scales the generator (§6); estimate_pi=False (§6 pi-degeneracy).
        res_s = fit(ens, [labels] * len(ens), K=2, Q0=None, max_iter=cfg["max_iter"],
                    estimate_pi=False, n_jobs=1)
        res_t = fit([ts], [labels], K=2, Q0=None, max_iter=cfg["max_iter"],
                    estimate_pi=False, n_jobs=1)

    member_tracks = [paint(g, res_s) for g in ens]
    merged = merge_posterior_tables(member_tracks, samples=queries)
    true_tracks = paint(ts, res_t)

    # arms
    bal_single = float(np.mean([balanced_accuracy(mt, truth, samples=queries) for mt in member_tracks]))
    bal_merged = float(balanced_accuracy(merged, truth, samples=queries))
    bal_true = float(balanced_accuracy(true_tracks, truth, samples=queries))

    grid = np.linspace(0, float(ts.sequence_length), cfg["n_grid"], endpoint=False)
    node_time = [{int(n): float(t) for n, t in enumerate(g.tables.nodes.time)} for g in ens]

    # fix/rev decomposition (per-member vs true, averaged) + addressable share
    fix_m = rep_m = lost_m = rev_m = tot_m = 0.0
    for gi, (g, mt) in enumerate(zip(ens, member_tracks)):
        nt = node_time[gi]
        for q in queries:
            f, rp, tt = _member_decomp(g, q, mt[q], true_tracks[q], truth[q], ref_ids, nt, grid)
            fix_m += f; rep_m += rp; tot_m += tt
            for x in grid:                       # lost / rev need both-wrong and rev classification
                t = _truth(truth[q], x)
                sc, _ = _call(mt[q], x); tc, _ = _call(true_tracks[q], x)
                dx = grid[1] - grid[0]
                if sc != t and tc != t:
                    lost_m += dx
                elif sc == t and tc != t:
                    rev_m += dx
    addressable = rep_m / fix_m if fix_m else float("nan")
    singer_err = (fix_m + lost_m) / tot_m
    realised_A = sum((hi - lo) for q in queries for (lo, hi, st) in truth[q] if int(st) == 0) / \
                 sum((hi - lo) for q in queries for (lo, hi, st) in truth[q])
    switches = np.mean([max(0, len(truth[q]) - 1) for q in queries])

    return dict(T_split=T_split, T_admix=T_admix, seed=seed, Ne=Ne, L=L, r=r, mu=mu,
                tau=T_split / (2 * Ne), age_coal=T_admix / (2 * Ne), sites=int(tsm.num_sites),
                M=len(ens), thin=cfg["thin"], burnin=cfg["burnin"], ts_n=cfg["ts"],
                bal_true=bal_true, bal_single=bal_single, bal_merged=bal_merged,
                gap_oracle=bal_true - bal_single, gap_merged=bal_true - bal_merged,
                fix_mass=fix_m / tot_m, lost_mass=lost_m / tot_m, rev_mass=rev_m / tot_m,
                singer_err=singer_err, addressable_share=addressable,
                conf_single=float(np.mean([mean_confidence(mt, samples=queries) for mt in member_tracks])),
                conf_true=float(mean_confidence(true_tracks, samples=queries)),
                ece_single=float(np.mean([_ece(mt, truth, queries, grid) for mt in member_tracks])),
                realised_A_frac=realised_A, switches_per_query=float(switches))


def main(cells, seeds, out_path, cfg):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(r["T_split"], r["T_admix"], r["seed"]) for r in rows}
    for (T_split, T_admix, note) in cells:
        for seed in seeds:
            if (T_split, T_admix, seed) in done:
                continue
            row = gate_cell(T_split, T_admix, seed, cfg)
            row["note"] = note
            rows.append(row)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  tau={row['tau']:.2f} age={row['age_coal']:.2f} s={seed} sites={row['sites']} | "
                  f"true={row['bal_true']:.3f} single={row['bal_single']:.3f} merged={row['bal_merged']:.3f} "
                  f"| oracle_gap={row['gap_oracle']:+.3f} | fix={row['fix_mass']:.3f} rev={row['rev_mass']:.3f} "
                  f"| addressable={row['addressable_share']:.2f}", flush=True)

    print("\n===== E3 REAL GATE — interpretable cells (95% t-CI over seeds) =====")
    print(f"{'note':<40} {'true':>12} {'single(a´)':>12} {'oracle gap':>14} {'addressable':>13} {'rev':>7}")
    for (T_split, T_admix, note) in cells:
        sub = [x for x in rows if x["T_split"] == T_split and x["T_admix"] == T_admix]
        if not sub:
            continue
        bt, btc = mean_ci([x["bal_true"] for x in sub])
        bs, bsc = mean_ci([x["bal_single"] for x in sub])
        g, gc = mean_ci([x["gap_oracle"] for x in sub])
        a, ac = mean_ci([x["addressable_share"] for x in sub])
        rv = np.mean([x["rev_mass"] for x in sub])
        star = "  <== GO-signal" if (g - gc > 0 and a - ac > 0.3) else ""
        print(f"{note:<40} {bt:>6.3f}±{btc:<5.3f} {bs:>6.3f}±{bsc:<5.3f} {g:>+7.3f}±{gc:<5.3f} "
              f"{a:>6.2f}±{ac:<5.2f} {rv:>7.3f}{star}")
    print("\nGO needs: oracle gap CI>0 AND addressable_share>0.3 (CI) at an OLD-admixture cell (age>=0.3).")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/e3_gate.jsonl")
    cfg = dict(Ne=1e4, L=1e5, r=1e-8, mu=1.2e-8, n_adm=10, n_ref=10,
               ts=int(os.environ.get("TS", 8)), thin=int(os.environ.get("THIN", 50)),
               burnin=int(os.environ.get("BURNIN", 200)), singer_seed=100,
               max_iter=20, n_grid=int(os.environ.get("NGRID", 300)))
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5,6,7,8").split(",")]
    which = os.environ.get("CELLS")
    cells = CELLS if not which else [CELLS[int(i)] for i in which.split(",")]
    if os.environ.get("SMOKE"):
        cfg["ts"] = 3; cfg["thin"] = 20; cfg["burnin"] = 40; cfg["n_grid"] = 120
        main([CELLS[0]], [1], OUT, cfg)
    else:
        main(cells, SEEDS, OUT, cfg)
