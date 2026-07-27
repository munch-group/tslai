"""Phase 1 (locate), CORRECTED — the sweet-spot scan: deep split (large window) x mutation density.

The original hypothesis (large Ne_admix rescues reachability) was REFUTED by reach_probe.py:
reachability = f(window = T_split - T_admix), NOT Ne_admix (identical reach at Ne_admix 1e4 vs 1e5).

Corrected mechanism: a DEEP split decouples "tracts are short" (absolute admixture age -> SINGER errs)
from "reachability" (large window -> correct lineage locally available). reach_probe confirms the
reachability CEILING is high there (T_split=5e4, T_admix=2e4: ceiling 0.87, 13 kb tracts). The lever
that then separates "SINGER fails" from "true ARG + guide hold" is MUTATION DENSITY: sparse mu starves
SINGER's LOCAL threading (-> panmictic prior -> structure error) while the deep demographic structure
(reachability, label signal, true ARG) is untouched.

CAVEAT this scan must resolve: the ceiling (reach_probe, over all loci, true tree) is NOT reach_of_fix
(over SINGER's error loci, SINGER's tree) — the archaic cell had ceiling ~0.5 but reach_of_fix 0.18. And
a deep split may make SINGER competent even at sparse mu (diagnostic mutations on deep A/B branches),
closing the gap (condition A). Only measurement settles it.

Scan: T_admix x mutation_rate at deep split T_split=5e4 (window >= 1 Ne -> high reach ceiling).
Per cell: oracle gap, structure fraction, reach_of_fix, reach x gap. Kill: reach x gap < ~0.03 across.

Run:  pixi run --manifest-path ../../pyproject.toml python e3_reach_scan.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np

from _harness import mean_ci
from e3_reach import attribute


def var_ne_demography(Ne_source, Ne_admix, T_split, T_admix, f_A=0.5, census_offset=1.0):
    import msprime
    from tspaint.sim import pop_role
    d = msprime.Demography()
    d.add_population(name="ANC", initial_size=Ne_source)
    d.add_population(name="A", initial_size=Ne_source, extra_metadata=pop_role(state=0, source=True, reference=True))
    d.add_population(name="B", initial_size=Ne_source, extra_metadata=pop_role(state=1, source=True, reference=True))
    d.add_population(name="ADMIXED", initial_size=Ne_admix, extra_metadata=pop_role(query=True))
    d.add_population_split(time=T_split, derived=["A", "B"], ancestral="ANC")
    d.add_census(time=T_admix + census_offset)
    d.add_admixture(time=T_admix, derived="ADMIXED", ancestral=["A", "B"], proportions=[f_A, 1 - f_A])
    d.sort_events()
    return d


def cell(T_admix, mu, seed, cfg):
    from tspaint.sim import simulate_admixture
    from tspaint.io import singer
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    from tspaint.validate import balanced_accuracy
    import msprime

    Ne_s, L, r, T_split = cfg["Ne_source"], cfg["L"], cfg["r"], cfg["T_split"]
    demo = var_ne_demography(Ne_s, Ne_s, T_split, T_admix)          # single Ne (Ne_admix refuted)
    sim = simulate_admixture(demo, n_query=cfg["n_query"], n_reference=cfg["n_ref"],
                             sequence_length=L, recombination_rate=r, random_seed=seed)
    ts = sim.ts
    labels, queries, truth = sim.labels, sim.queries, sim.truth_states
    ref_ids = {int(k): int(v) for k, v in labels.items()}
    tsm = msprime.sim_mutations(ts, rate=mu, random_seed=seed, model=msprime.BinaryMutationModel())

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
        res_s = fit(ens, [labels] * len(ens), K=2, Q0=None, max_iter=cfg["max_iter"],
                    estimate_pi=False, n_jobs=1)
        res_t = fit([ts], [labels], K=2, Q0=None, max_iter=cfg["max_iter"], estimate_pi=False, n_jobs=1)

    member_tracks = [paint(gg, res_s) for gg in ens]
    true_tracks = paint(ts, res_t)
    bal_single = float(np.mean([balanced_accuracy(mt, truth, samples=queries) for mt in member_tracks]))
    bal_true = float(balanced_accuracy(true_tracks, truth, samples=queries))

    grid = np.linspace(0, float(ts.sequence_length), cfg["n_grid"], endpoint=False)
    fix = struct = reach = 0.0
    for gg, mt in zip(ens, member_tracks):
        nt = {int(n): float(t) for n, t in enumerate(gg.tables.nodes.time)}
        for q in queries:
            f, s, rr, _u = attribute(gg, q, mt[q], true_tracks[q], truth[q], ref_ids, nt, grid, T_split)
            fix += f; struct += s; reach += rr
    gap = bal_true - bal_single
    reach_frac = (reach / fix) if fix else 0.0
    return dict(T_admix=T_admix, mu=mu, seed=seed, sites=int(tsm.num_sites), M=len(ens),
                bal_true=bal_true, bal_single=bal_single, gap=gap,
                structure_of_fix=(struct / fix) if fix else float("nan"),
                reach_of_fix=reach_frac, reach_x_gap=reach_frac * gap)


def main(ages, mus, seeds, out_path, cfg):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(r["T_admix"], r["mu"], r["seed"]) for r in rows}
    for mu in mus:
        for T_admix in ages:
            for seed in seeds:
                if (T_admix, mu, seed) in done:
                    continue
                row = cell(T_admix, mu, seed, cfg)
                rows.append(row)
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"  mu={mu:.1e} T_admix={T_admix:.0f} s={seed} sites={row['sites']} | "
                      f"true={row['bal_true']:.3f} single={row['bal_single']:.3f} gap={row['gap']:+.3f} "
                      f"structure={row['structure_of_fix']:.2f} reach={row['reach_of_fix']:.2f} "
                      f"reach×gap={row['reach_x_gap']:.3f}", flush=True)

    print("\n===== Phase 1 sweet-spot: deep split, T_admix × mu (95% t-CI) — build bar ~0.03 =====")
    print(f"{'mu':>9}{'T_admix':>9}{'sites':>7}{'true_bal':>10}{'gap':>10}{'structure':>11}{'reach':>8}{'reach×gap':>11}")
    for mu in mus:
        for T_admix in ages:
            sub = [x for x in rows if x["mu"] == mu and x["T_admix"] == T_admix]
            if not sub:
                continue
            tb, _ = mean_ci([x["bal_true"] for x in sub])
            g, gc = mean_ci([x["gap"] for x in sub])
            st, _ = mean_ci([x["structure_of_fix"] for x in sub])
            rr, _ = mean_ci([x["reach_of_fix"] for x in sub])
            rg, rgc = mean_ci([x["reach_x_gap"] for x in sub])
            sites = int(np.mean([x["sites"] for x in sub]))
            star = "  <== clears bar" if rg - rgc > 0.03 else ""
            print(f"{mu:>9.1e}{T_admix:>9.0f}{sites:>7}{tb:>10.3f}{g:>+8.3f}±{gc:<3.2f}{st:>11.2f}"
                  f"{rr:>8.2f}{rg:>7.3f}±{rgc:<3.2f}{star}")
    print("\nLooking for: true_bal high (interpretable) + gap large + high structure + high reach"
          " => reach×gap clears the bar. If none, the LOCAL build is closed on evidence.")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/e3_sweetspot.jsonl")
    cfg = dict(Ne_source=1e4, L=1e5, r=1e-8, n_query=10, n_ref=10, T_split=5e4,
               ts=int(os.environ.get("TS", 8)), thin=int(os.environ.get("THIN", 50)),
               burnin=int(os.environ.get("BURNIN", 200)), singer_seed=300,
               max_iter=20, n_grid=int(os.environ.get("NGRID", 300)))
    AGES = [float(x) for x in os.environ.get("AGES", "10000,20000").split(",")]      # window 2, 1.5 Ne
    MUS = [float(x) for x in os.environ.get("MUS", "6e-9,1.2e-8,3e-8").split(",")]    # sparse -> denser
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4").split(",")]
    if os.environ.get("SMOKE"):
        cfg.update(ts=3, thin=20, burnin=40, n_grid=120)
        main([20000.0], [1.2e-8], [1], OUT, cfg)
    else:
        main(AGES, MUS, SEEDS, OUT, cfg)
