"""Three-population admixture — does SINGER make MORE topology mistakes, and WHERE?

A first exploration (per Kasper's ask) of demographies where SINGER's panmictic prior should struggle
more than the 2-pop case. Model: an ABC tree with A,B closely related (split at T_split_AB) and C an
outgroup (split at T_split_ABC), an admixed pop drawing from all three (proportions tunable). Painted at
K=3.

Two hypotheses this tests:
  (H1 closely-related sources) A and B split recently, so few A/B-diagnostic mutations => SINGER should
      confuse A<->B much more than either with C. The impossible-coalescence test is HIERARCHICAL: an
      A<->B pull is impossible only below T_split_AB (15000); anything involving C is impossible below
      T_split_ABC (20000).
  (H2 mixed-ancestry query clades) more query-query coalescence (older admixture, more queries, balanced
      proportions) => query clades are 3-way mixed and attach to the wrong source as a unit. So topology
      error should rise with admixture age; skewed proportions should sort the majority source well but
      lose the minorities.

Metrics per cell (span-weighted over query haplotypes):
  * true_bal / singer_bal : K=3 balanced accuracy (macro over the 3 sources), true ARG vs SINGER.
  * impossible_pull       : of query loci, fraction where SINGER's nearest labelled ref is the WRONG
                            source AND coalesces below the governing split -> demographically forbidden.
                            Split into A<->B vs involves-C (tests H1).
  * confusion[a][p]       : span-weighted true-source a painted as p (tests H1: off-diagonal A<->B mass).

Run:  pixi run --manifest-path ../../pyproject.toml python threepop_topology.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np
import tskit

from _harness import mean_ci

A, B, C = 0, 1, 2


def three_pop_demography(Ne, T_split_ABC, T_split_AB, T_admix, proportions, census_offset=1.0):
    import msprime
    from tspaint.sim import pop_role
    d = msprime.Demography()
    d.add_population(name="ABC", initial_size=Ne)
    d.add_population(name="AB", initial_size=Ne)
    d.add_population(name="A", initial_size=Ne, extra_metadata=pop_role(state=A, source=True, reference=True))
    d.add_population(name="B", initial_size=Ne, extra_metadata=pop_role(state=B, source=True, reference=True))
    d.add_population(name="C", initial_size=Ne, extra_metadata=pop_role(state=C, source=True, reference=True))
    d.add_population(name="ADMIXED", initial_size=Ne, extra_metadata=pop_role(query=True))
    d.add_population_split(time=T_split_ABC, derived=["AB", "C"], ancestral="ABC")
    d.add_population_split(time=T_split_AB, derived=["A", "B"], ancestral="AB")
    d.add_census(time=T_admix + census_offset)
    d.add_admixture(time=T_admix, derived="ADMIXED", ancestral=["A", "B", "C"], proportions=list(proportions))
    d.sort_events()
    return d


def split_of(a, b, T_ab, T_abc):
    """Demographic MRCA-population time for ancestries a,b: 0 if same source; T_ab if {A,B}; else T_abc."""
    if a == b:
        return 0.0
    return T_ab if {a, b} <= {A, B} else T_abc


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
    best_t, best_pop = np.inf, None
    for r, pop in ref_ids.items():
        m = tree.mrca(q, r)
        if m == tskit.NULL:
            continue
        t = node_time[m]
        if t < best_t:
            best_t, best_pop = t, pop
    return best_pop, best_t


def cell(T_admix, proportions, seed, cfg):
    from tspaint.sim import simulate_admixture
    from tspaint.io import singer
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    from tspaint.validate import balanced_accuracy
    import msprime

    Ne, L, r, mu = cfg["Ne"], cfg["L"], cfg["r"], cfg["mu"]
    T_ab, T_abc = cfg["T_split_AB"], cfg["T_split_ABC"]
    demo = three_pop_demography(Ne, T_abc, T_ab, T_admix, proportions)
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
            ens = singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=cfg["ts"], mcmc_step=cfg["thin"],
                         mcmc_burnin=cfg["burnin"], _seed=cfg["singer_seed"] + seed, polegon=False)
        ens = ens if isinstance(ens, list) else [ens]
        res_s = fit(ens, [labels] * len(ens), K=3, Q0=None, max_iter=cfg["max_iter"],
                    estimate_pi=False, n_jobs=1)
        res_t = fit([ts], [labels], K=3, Q0=None, max_iter=cfg["max_iter"], estimate_pi=False, n_jobs=1)

    member_tracks = [paint(gg, res_s) for gg in ens]
    true_tracks = paint(ts, res_t)
    grid = np.linspace(0, float(ts.sequence_length), cfg["n_grid"], endpoint=False)
    dx = grid[1] - grid[0]

    bal_single = float(np.mean([balanced_accuracy(mt, truth, samples=queries, K=3) for mt in member_tracks]))
    bal_true = float(balanced_accuracy(true_tracks, truth, samples=queries, K=3))

    # impossible-pull (topology error) split by pair type, + confusion matrix, over SINGER members
    imp_ab = imp_c = pull_tot = tot = 0.0
    conf = np.zeros((3, 3))
    for gg, mt in zip(ens, member_tracks):
        nt = {int(n): float(t) for n, t in enumerate(gg.tables.nodes.time)}
        for q in queries:
            for x in grid:
                a = _truth(truth[q], x)
                conf[a][_call(mt[q], x)] += dx
                tot += dx
                p, tm = _nearest_ref(gg.at(x), q, ref_ids, nt)
                if p is None or p == a:
                    continue
                pull_tot += dx
                if tm < split_of(a, p, T_ab, T_abc):
                    if {a, p} <= {A, B}:
                        imp_ab += dx
                    else:
                        imp_c += dx
    confn = conf / conf.sum()
    return dict(T_admix=T_admix, proportions=list(proportions), seed=seed, sites=int(tsm.num_sites),
                M=len(ens), age_coal=T_admix / (2 * Ne),
                true_bal=bal_true, singer_bal=bal_single, gap=bal_true - bal_single,
                impossible_AB=imp_ab / tot, impossible_C=imp_c / tot, pull_rate=pull_tot / tot,
                confusion=confn.tolist())


def main(ages, props, seeds, out_path, cfg):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(r["T_admix"], tuple(r["proportions"]), r["seed"]) for r in rows}
    for prop in props:
        for T_admix in ages:
            for seed in seeds:
                if (T_admix, tuple(prop), seed) in done:
                    continue
                row = cell(T_admix, prop, seed, cfg)
                rows.append(row)
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"  prop={prop} age={row['age_coal']:.2f} s={seed} sites={row['sites']} | "
                      f"bal true={row['true_bal']:.3f} SINGER={row['singer_bal']:.3f} (gap {row['gap']:+.3f}) "
                      f"| impossible A<->B={row['impossible_AB']:.3f} involves-C={row['impossible_C']:.3f}",
                      flush=True)

    print("\n===== 3-pop topology error (95% t-CI over seeds) =====")
    print(f"{'proportions':<16}{'age':>5}{'true_bal':>10}{'SINGER_bal':>12}{'imp A<->B':>11}{'imp C':>9}")
    for prop in props:
        for T_admix in ages:
            sub = [x for x in rows if x["T_admix"] == T_admix and tuple(x["proportions"]) == tuple(prop)]
            if not sub:
                continue
            tb, _ = mean_ci([x["true_bal"] for x in sub])
            sb, sbc = mean_ci([x["singer_bal"] for x in sub])
            iab, _ = mean_ci([x["impossible_AB"] for x in sub])
            ic, _ = mean_ci([x["impossible_C"] for x in sub])
            print(f"{str(prop):<16}{sub[0]['age_coal']:>5.2f}{tb:>10.3f}{sb:>9.3f}±{sbc:<3.2f}{iab:>11.3f}{ic:>9.3f}")
    # mean confusion at the given proportions, oldest age (H1: A<->B off-diagonal >> C)
    print("\nH1 check — mean confusion matrix (rows=true A/B/C, cols=painted), oldest age, first prop:")
    sub = [x for x in rows if x["T_admix"] == ages[-1] and tuple(x["proportions"]) == tuple(props[0])]
    if sub:
        M = np.mean([np.array(x["confusion"]) for x in sub], axis=0)
        M = M / M.sum(axis=1, keepdims=True)
        for i, nm in enumerate("ABC"):
            print(f"    true {nm}: " + " ".join(f"{nm2}={M[i][j]:.2f}" for j, nm2 in enumerate("ABC")))


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/threepop.jsonl")
    cfg = dict(Ne=1e4, L=1e5, r=1e-8, mu=1.2e-8, n_query=int(os.environ.get("NQ", 10)),
               n_ref=int(os.environ.get("NREF", 10)), T_split_ABC=20000.0, T_split_AB=15000.0,
               ts=int(os.environ.get("TS", 8)), thin=int(os.environ.get("THIN", 50)),
               burnin=int(os.environ.get("BURNIN", 200)), singer_seed=200,
               max_iter=20, n_grid=int(os.environ.get("NGRID", 300)))
    AGES = [float(x) for x in os.environ.get("AGES", "2000,6000,12000").split(",")]
    PROPS = [tuple(float(y) for y in p.split("/")) for p in
             os.environ.get("PROPS", "0.4/0.3/0.3").split(",")]
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4").split(",")]
    if os.environ.get("SMOKE"):
        cfg.update(ts=3, thin=20, burnin=40, n_grid=120)
        main([6000.0], [(0.4, 0.3, 0.3)], [1], OUT, cfg)
    else:
        main(AGES, PROPS, SEEDS, OUT, cfg)
