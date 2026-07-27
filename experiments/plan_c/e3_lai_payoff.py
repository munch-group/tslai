"""E3 — the LAI payoff gate: is SINGER's topology error an ADDRESSABLE loss on admixed queries?

PLAN C0 gate E3 (plans/PLAN_C0_prelim_experiments.md), sharpened by the process review and by E2.5's
reframe: the impossible-coalescence topology error is a SPARSE / low-information phenomenon (on dense
data SINGER is already at the true-ARG floor), so the build's value must be demonstrated in the sparse /
**older-admixture** regime — the §9 regime where every other lever stalled.

Arms, on the SAME simulated model with known local ancestry:
  * singer  — paint the SINGER posterior ensemble (what we have today).
  * true    — paint the TRUE ARG (the upper bound a perfect structured sampler could reach).

The decisive decomposition — of SINGER's mis-painted mass, how much is:
  * topology-fixable : SINGER wrong AND the true ARG right  -> better ARG inference could fix it
                       (this is the build's addressable market), vs
  * signal-lost      : SINGER wrong AND the true ARG ALSO wrong -> the query<->reference genealogical
                       signal is gone (§9); NO ARG method can fix it.

Gate: a demonstrated admixture-age band where the true ARG beats SINGER AND a material share of the
error is topology-fixable. If the gap is nil, or is all signal-lost at older admixture, the build is
mis-targeted.

Run:  pixi run --manifest-path pyproject.toml python experiments/plan_c/e3_lai_payoff.py
"""
from __future__ import annotations
import json
import os
import warnings
import numpy as np

from _harness import mean_ci


def step_state(segs, x):
    """argmax ancestry call of a posterior-segment track at position x."""
    for seg in segs:
        if seg.left <= x < seg.right:
            return int(np.argmax(seg.posterior))
    return int(np.argmax(segs[-1].posterior))


def truth_state(tracts, x):
    for (l, r, s) in tracts:
        if l <= x < r:
            return int(s)
    return int(tracts[-1][2])


def load_rows(path):
    """Existing result rows (the run is resumable: cells already in the jsonl are skipped)."""
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def paint_tracks(ens, labels, queries, Q0, max_iter, n_jobs=None):
    """Pooled fit -> per-member paint -> merged posterior tracks for the queries.

    n_jobs=None => fit uses all cores for the E-step (safe: this module is run under a
    ``if __name__ == "__main__"`` guard, so the spawned workers can re-import it).
    """
    from tspaint.em import fit, build_emissions
    from tspaint.output import posterior_table
    from tspaint.ensemble import merge_posterior_tables
    res = fit(ens, [labels] * len(ens), K=2, Q0=Q0, max_iter=max_iter, estimate_pi=False,
              n_jobs=n_jobs)
    tabs = []
    for g in ens:
        em = build_emissions(g, labels, res.w, res.pi)
        tabs.append(posterior_table(g, res.Q, res.pi, em, focal=queries))
    return merge_posterior_tables(tabs, samples=queries)


def main(ages, seeds, tsn, out_path, n_grid=400):
    from tspaint.experiments import _admixture_truth_setup
    from tspaint.io import singer

    # SPARSE / deep regime — where the topology error lives (E2.5: dense => SINGER already at the floor)
    Ne, mu, r, L, n_adm, n_ref = 1e4, 1.2e-8, 1e-8, 1e5, 10, 10
    T_split = float(os.environ.get('T_SPLIT', 5e4))   # 5e4 = deep/diverged; 2e3 = weak structure
    # Q0=None is REQUIRED here: em.fit only auto-scales the generator to the node-age axis when Q0 is
    # None. Passing a fixed Q0 (e.g. 1e-3) on this DEEP genealogy gives Q*t ~ 10-50 => the ancestry CTMC
    # saturates, the painting washes to pi (confidence ~0.07) and accuracy collapses — worst on the TRUE
    # ARG, whose branches are correctly the deepest. Measured: fixed Q0 gave true 0.764 < SINGER 0.899
    # (nonsense); Q0=None gives true 1.000 >= SINGER 0.995 (correct ordering). See CLAUDE.md §6.
    Q0 = None
    rows = load_rows(out_path)                      # resume: keep already-computed cells
    done = {(r["T_admix"], r["seed"]) for r in rows}
    for T_admix in ages:
        for seed in seeds:
            if (T_admix, seed) in done:
                print(f"skip T_admix={T_admix:.0f} s={seed} (done)", flush=True)
                continue
            ts, tsm, labels, queries, truth = _admixture_truth_setup(
                T_admix=T_admix, n_admix=n_adm, n_ref=n_ref, sequence_length=L,
                recombination_rate=r, Ne=Ne, T_split=T_split, f_A=0.5, mutation_rate=mu, seed=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ens = singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=tsn, mcmc_step=30, mcmc_burnin=60,
                             _seed=seed, polegon=False)
                ens = ens if isinstance(ens, list) else [ens]
                trk_s = paint_tracks(ens, labels, queries, Q0, 20)
                trk_t = paint_tracks([ts], labels, queries, Q0, 20)

            grid = np.linspace(0, float(ts.sequence_length), n_grid, endpoint=False)
            n = sw = tw = fix = lost = 0
            for q in queries:
                for x in grid:
                    t = truth_state(truth[q], x)
                    cs = step_state(trk_s[q], x)
                    ct = step_state(trk_t[q], x)
                    n += 1
                    s_wrong, t_wrong = (cs != t), (ct != t)
                    sw += s_wrong; tw += t_wrong
                    if s_wrong and not t_wrong:
                        fix += 1
                    elif s_wrong and t_wrong:
                        lost += 1
            row = dict(T_admix=T_admix, seed=seed, sites=int(tsm.num_sites), M=len(ens),
                       singer_acc=1 - sw / n, true_acc=1 - tw / n,
                       gap=(sw - tw) / n,
                       frac_fixable=(fix / sw) if sw else float("nan"),
                       frac_signal_lost=(lost / sw) if sw else float("nan"))
            rows.append(row)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"T_admix={T_admix:.0f} s={seed} sites={row['sites']} | acc SINGER={row['singer_acc']:.3f} "
                  f"true={row['true_acc']:.3f} (gap {row['gap']:+.3f}) | of SINGER's errors: "
                  f"topology-fixable={row['frac_fixable']:.2f} signal-lost={row['frac_signal_lost']:.2f}",
                  flush=True)

    print("\n===== E3 — LAI payoff (sparse/deep regime), 95% CI over seeds =====")
    for T in ages:
        sub = [x for x in rows if x["T_admix"] == T]
        if not sub:
            continue
        sa, sc = mean_ci([x["singer_acc"] for x in sub])
        ta, tc = mean_ci([x["true_acc"] for x in sub])
        g, gc = mean_ci([x["gap"] for x in sub])
        ff, fc = mean_ci([x["frac_fixable"] for x in sub])
        print(f"  T_admix={T:>5.0f}: SINGER {sa:.3f}±{sc:.3f} | true {ta:.3f}±{tc:.3f} | "
              f"addressable gap {g:+.3f}±{gc:.3f} | topology-fixable share of errors {ff:.2f}±{fc:.2f}")


if __name__ == "__main__":
    OUT = os.environ.get("OUT", "/tmp/plan_c_e3.jsonl")
    TS = int(os.environ.get("TS", 8))
    AGES = [float(x) for x in os.environ.get("AGES", "300,700,1500,3000").split(",")]
    SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2,3").split(",")]
    if os.environ.get("FRESH"):          # default is RESUME (append; skip cells already present)
        open(OUT, "w").close()
    if os.environ.get("SMOKE"):
        main([700.0], [1], 3, OUT, n_grid=100)
    else:
        main(AGES, SEEDS, TS, OUT)
