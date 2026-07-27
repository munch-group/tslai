"""E3 P0 — the interpretability map. Paint the TRUE ARG ONLY, across (structure, admixture age).

Purpose (pre-registered in plans/PLAN_C0_E3_design.md, revised after the v2 design review):
E3 asks whether better ARG topology would materially improve LAI. That question is only ANSWERABLE in
a regime where the true ARG itself has headroom **and** signal:

    * true_bal_acc >= ~0.95  -> ceiling: nothing to win, any gap is noise (v1's deep regime).
    * true_bal_acc <= ~0.60  -> chance: the query<->reference signal is gone (CLAUDE.md §9); no ARG
                                method can help, and a ~0 gap is a FLOOR artifact, not evidence about
                                topology.
    * 0.60 < true_bal_acc < 0.95 -> the interpretable window. E3 must be run HERE.

**STOP CRITERION:** if the window is empty, E3 is unanswerable in this model class and the gate closes
for free -- without spending a single SINGER-hour. This is a live possibility because of a structural
constraint the v1/v2 designs both missed:

    T_admix < T_split  =>  T_admix/(2 Ne) < tau,  where tau = T_split/(2 Ne)

i.e. WEAK structure (small tau -- where painting has headroom, Fst ~ tau/(tau+1)) mathematically
BOUNDS admixture to be recent in coalescent units. So "weak structure + old admixture" -- PLAN C's
entire target regime -- may be EMPTY in a 2-population pulse model.

Cheap by construction: the true ARG needs no mutations and no ARG inference, so this is msprime +
paint only (seconds/cell, vs ~15-27 min/cell for the full 4-arm gate).

Run:  pixi run --manifest-path pyproject.toml python experiments/plan_c/e3_p0_interpretability.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np

from _harness import mean_ci


def cell(T_split, T_admix, seed, Ne, L, r, mu, n_adm, n_ref, max_iter):
    from tspaint.experiments import _admixture_truth_setup
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    from tspaint.validate import balanced_accuracy, mean_confidence

    ts, _tsm, labels, queries, truth = _admixture_truth_setup(
        T_admix=T_admix, n_admix=n_adm, n_ref=n_ref, sequence_length=L, recombination_rate=r,
        Ne=Ne, T_split=T_split, f_A=0.5, mutation_rate=mu, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # em.fit's Q0-saturation guard must ERROR
        # Q0=None: auto-scale the generator to the node-age axis (a fixed rate saturates on this deep
        # an axis and washes the painting to pi -- CLAUDE.md §6). estimate_pi=False: §6 pi-degeneracy.
        res = fit(ts, labels, K=2, Q0=None, max_iter=max_iter, estimate_pi=False, n_jobs=1)
        em = build_emissions(ts, labels, res.w, res.pi)
        tracks = posterior_table(ts, res.Q, res.pi, em, focal=queries)

    bal = balanced_accuracy(tracks, truth, samples=queries)
    conf = mean_confidence(tracks, samples=queries)
    # realised ancestry balance + block count: the effective sample size, and the driver of v1's
    # class-imbalance artifact (plain accuracy) and of bal_acc's variance.
    span_a = span_t = 0.0
    switches = 0
    for q in queries:
        segs = truth[q]
        for (lo, hi, st) in segs:
            span_t += hi - lo
            if int(st) == 0:
                span_a += hi - lo
        switches += max(0, len(segs) - 1)
    return dict(T_split=T_split, T_admix=T_admix, seed=seed, Ne=Ne, L=L, r=r, mu=mu,
                tau=T_split / (2 * Ne), fst=(T_split / (2 * Ne)) / (T_split / (2 * Ne) + 1),
                age_coal=T_admix / (2 * Ne), true_bal_acc=float(bal), true_conf=float(conf),
                realised_A_frac=span_a / span_t if span_t else float("nan"),
                switches_per_query=switches / len(queries),
                q_rate=float(abs(res.Q[0, 0])), n_queries=len(queries))


def main(splits, age_fracs, seeds, out_path, Ne, L, r, mu, n_adm, n_ref, max_iter):
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(r_["T_split"], r_["T_admix"], r_["seed"]) for r_ in rows}
    for T_split in splits:
        for f in age_fracs:
            T_admix = round(f * T_split)
            if T_admix < 1 or T_admix + 1 >= T_split:      # sim.py: T_admix + census_offset < T_split
                continue
            for seed in seeds:
                if (T_split, T_admix, seed) in done:
                    continue
                row = cell(T_split, T_admix, seed, Ne, L, r, mu, n_adm, n_ref, max_iter)
                rows.append(row)
                with open(out_path, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"  tau={row['tau']:.2f} (Fst~{row['fst']:.2f}) age={T_admix:>6.0f} "
                      f"({row['age_coal']:.3f} coal) s={seed} | true_bal_acc={row['true_bal_acc']:.3f} "
                      f"conf={row['true_conf']:.2f} A_frac={row['realised_A_frac']:.2f} "
                      f"sw/q={row['switches_per_query']:.2f}", flush=True)

    print("\n===== P0 interpretability map: true-ARG balanced accuracy (95% t-CI over seeds) =====")
    print("window = 0.60 < true_bal_acc < 0.95  (headroom AND signal)\n")
    print(f"{'tau':>6} {'Fst':>5} {'T_admix':>8} {'age/2Ne':>8} {'true_bal':>16} {'conf':>5} {'sw/q':>6}  verdict")
    window = []
    for T_split in splits:
        for f in age_fracs:
            T_admix = round(f * T_split)
            sub = [x for x in rows if x["T_split"] == T_split and x["T_admix"] == T_admix]
            if not sub:
                continue
            m, ci = mean_ci([x["true_bal_acc"] for x in sub])
            v = "CEILING (no headroom)" if m >= 0.95 else ("FLOOR (no signal)" if m <= 0.60 else "** WINDOW **")
            if v == "** WINDOW **":
                window.append((sub[0]["tau"], T_admix, sub[0]["age_coal"], m))
            print(f"{sub[0]['tau']:>6.2f} {sub[0]['fst']:>5.2f} {T_admix:>8.0f} {sub[0]['age_coal']:>8.3f} "
                  f"{m:>10.3f}±{ci:<5.3f} {np.mean([x['true_conf'] for x in sub]):>5.2f} "
                  f"{np.mean([x['switches_per_query'] for x in sub]):>6.2f}  {v}")

    print(f"\ncells in the interpretable window: {len(window)}")
    if not window:
        print("*** WINDOW EMPTY => E3 is UNANSWERABLE in this model class; the gate closes here. ***")
    else:
        oldest = max(window, key=lambda w: w[2])
        print(f"oldest interpretable admixture: T_admix={oldest[1]:.0f} = {oldest[2]:.3f} coal units "
              f"(tau={oldest[0]:.2f}, true_bal_acc={oldest[3]:.3f})")
        print("PLAN C's thesis needs the window to reach OLD admixture (age/2Ne >~ 0.3); "
              f"{'IT DOES' if oldest[2] >= 0.3 else 'IT DOES NOT -- the target regime is empty'}.")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/e3_p0.jsonl")
    Ne = float(os.environ.get("NE", 1e4))
    # tau = T_split/(2Ne) spans weak (Fst~0.09, the regime with MEASURED painting headroom, CLAUDE.md
    # §9: base 0.748 vs ceiling 0.779) up to deep (Fst~0.71, v1's no-gap regime).
    SPLITS = [float(x) for x in os.environ.get("SPLITS", "2000,5000,10000,20000,50000").split(",")]
    FRACS = [float(x) for x in os.environ.get("FRACS", "0.03,0.1,0.3,0.6,0.8").split(",")]
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4,5").split(",")]
    main(SPLITS, FRACS, SEEDS, OUT, Ne=Ne, L=float(os.environ.get("L", 1e5)), r=1e-8,
         mu=1.2e-8, n_adm=10, n_ref=10, max_iter=int(os.environ.get("MAX_ITER", 20)))
