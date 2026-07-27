"""Three-population Phase 2 — proportion and query:reference-ratio sweeps (Part-2 mechanism test).

Reuses threepop_topology.cell() at the clean interpretable age 0.30 (T_admix=6000; A/B have ~0.45 Ne of
divergence before mixing, so no divergence-before-mixing confound). Two sweeps:

  PROPORTION  (n_query=n_ref=10):  0.4/0.3/0.3 -> 0.6/0.2/0.2 -> 0.8/0.1/0.1
      Prediction: skew LOWERS the total impossible-coalescence rate (most query ancestry is the majority
      source, attaches correctly) but COLLAPSES minority-source recall. Balanced accuracy exposes it;
      plain accuracy hides it. -> report per-source recall + plain vs balanced.

  RATIO  (prop 0.4/0.3/0.3, n_ref=10):  n_query in {4, 10, 20, 40}
      Prediction: more unlabelled queries -> more query-query coalescence -> bigger mixed query clades
      that attach to the wrong source as a unit -> per-query topology error rises (gap grows with n_query).

Both resumable; keyed on (proportions, n_query, seed). Metrics derived from the confusion matrix
cell() already returns: plain_acc = trace(confn); recall[a] = confn[a,a]/row_sum.

Run:  pixi run --manifest-path ../../pyproject.toml python threepop_sweeps.py
"""
from __future__ import annotations
import json
import os
import numpy as np

from _harness import mean_ci
from threepop_topology import cell


def base_cfg(n_query, n_ref):
    return dict(Ne=1e4, L=1e5, r=1e-8, mu=1.2e-8, n_query=n_query, n_ref=n_ref,
               T_split_ABC=20000.0, T_split_AB=15000.0, ts=8, thin=50, burnin=200,
               singer_seed=200, max_iter=20, n_grid=300)


def recall_and_plain(row):
    M = np.array(row["confusion"])                 # span-weighted, sums to 1
    plain = float(np.trace(M))
    rec = [float(M[i, i] / M[i].sum()) if M[i].sum() > 0 else float("nan") for i in range(M.shape[0])]
    return plain, rec


def run(cells, out_path, seeds, age=6000.0):
    """cells: list of (proportions, n_query, n_ref). Resumable."""
    rows = [json.loads(l) for l in open(out_path)] if os.path.exists(out_path) else []
    done = {(tuple(r["proportions"]), r["n_query"], r["n_ref"], r["seed"]) for r in rows}
    for (prop, nq, nref) in cells:
        cfg = base_cfg(nq, nref)
        for seed in seeds:
            if (tuple(prop), nq, nref, seed) in done:
                continue
            row = cell(age, prop, seed, cfg)
            row["n_query"], row["n_ref"] = nq, nref
            rows.append(row)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            plain, rec = recall_and_plain(row)
            print(f"  prop={prop} nq={nq} nref={nref} s={seed} | balanced={row['singer_bal']:.3f} "
                  f"plain={plain:.3f} recall(A/B/C)={rec[0]:.2f}/{rec[1]:.2f}/{rec[2]:.2f} "
                  f"gap={row['gap']:+.3f}", flush=True)
    return rows


def main():
    seeds = [int(x) for x in os.environ.get("SEEDS", "1,2,3,4").split(",")]

    # --- PROPORTION sweep ---
    prop_cells = [((0.4, 0.3, 0.3), 10, 10), ((0.6, 0.2, 0.2), 10, 10), ((0.8, 0.1, 0.1), 10, 10)]
    prop_rows = run(prop_cells, os.environ.get("OUT_PROP", "/tmp/threepop_prop.jsonl"), seeds)

    print("\n===== PROPORTION sweep (age 0.30, n_query=n_ref=10; 95% t-CI) =====")
    print(f"{'proportions':<16}{'balanced':>10}{'plain':>8}{'recall A':>10}{'recall B':>10}{'recall C':>10}{'impossible':>12}")
    for prop in [(0.4, 0.3, 0.3), (0.6, 0.2, 0.2), (0.8, 0.1, 0.1)]:
        sub = [r for r in prop_rows if tuple(r["proportions"]) == prop and r["n_query"] == 10]
        if not sub:
            continue
        pr = [recall_and_plain(r) for r in sub]
        bal, bc = mean_ci([r["singer_bal"] for r in sub])
        pl, _ = mean_ci([p for p, _ in pr])
        rA, _ = mean_ci([rc[0] for _, rc in pr]); rB, _ = mean_ci([rc[1] for _, rc in pr])
        rC, _ = mean_ci([rc[2] for _, rc in pr])
        imp, _ = mean_ci([r["impossible_AB"] + r["impossible_C"] for r in sub])
        print(f"{str(prop):<16}{bal:>7.3f}±{bc:<3.2f}{pl:>8.3f}{rA:>10.2f}{rB:>10.2f}{rC:>10.2f}{imp:>12.3f}")
    print("Prediction: skew -> plain up / balanced down / minority (B,C) recall collapses / impossible down.")

    # --- RATIO sweep ---
    ratio_cells = [((0.4, 0.3, 0.3), nq, 10) for nq in (4, 10, 20, 40)]
    ratio_rows = run(ratio_cells, os.environ.get("OUT_RATIO", "/tmp/threepop_ratio.jsonl"), seeds)

    print("\n===== QUERY:REF RATIO sweep (age 0.30, prop 0.4/0.3/0.3, n_ref=10; 95% t-CI) =====")
    print(f"{'n_query':>8}{'balanced':>11}{'oracle gap':>14}{'impossible':>12}")
    for nq in (4, 10, 20, 40):
        sub = [r for r in ratio_rows if r["n_query"] == nq and tuple(r["proportions"]) == (0.4, 0.3, 0.3)]
        if not sub:
            continue
        bal, bc = mean_ci([r["singer_bal"] for r in sub])
        g, gc = mean_ci([r["gap"] for r in sub])
        imp, _ = mean_ci([r["impossible_AB"] + r["impossible_C"] for r in sub])
        print(f"{nq:>8}{bal:>8.3f}±{bc:<3.2f}{g:>+9.3f}±{gc:<4.2f}{imp:>12.3f}")
    print("Prediction: more queries -> gap and impossible rate RISE (bigger mixed query clades).")


if __name__ == "__main__":
    main()
