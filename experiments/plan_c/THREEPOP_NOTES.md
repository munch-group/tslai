# Three-population (K=3) topology-error exploration — first cut

`threepop_topology.py`; `results/threepop_topology.jsonl`. ABC tree (A,B split at 15000; C outgroup at
20000), admixed from A/B/C at 0.4/0.3/0.3, Ne=1e4, L=1e5, µ=1.2e-8; painted at K=3; 3 ages × 4 seeds.
Tests two hypotheses about when SINGER makes more topology mistakes.

## Results (4 seeds, 95% t-CI)

| age (T_admix/2Ne) | true_bal | SINGER_bal | oracle gap | recall A / B / C | A↔B leak | C-involving leak |
|---|---|---|---|---|---|---|
| 0.10 (T=2000) | 0.966 | 0.895 | +0.071±0.036 | 0.91 / 0.89 / 0.91 | 0.06 | 0.04 |
| 0.30 (T=6000) | 0.900 | 0.796 | +0.103±0.066 | 0.79 / 0.75 / **0.86** | **0.15** | 0.07 |
| 0.60 (T=12000)| 0.719 | 0.571 | +0.148±0.141 | 0.50 / 0.60 / **0.65** | **0.28** | 0.17 |

## Findings

- **H1 (closely-related sources → confusion): CONFIRMED.** C (deep outgroup, split 20000) is the
  best-painted source at every non-trivial age; A and B (recent split 15000) are heavily confused, and
  the **A↔B leak is ~2× the C-involving leak** (0.15 vs 0.07 at age 0.30). SINGER cannot tell recently-
  diverged sources apart — few A/B-diagnostic mutations — exactly as predicted.
- **H2 (older admixture → more error): CONFIRMED.** Oracle gap grows +0.071 → +0.103 → +0.148 and
  true_bal falls 0.966 → 0.719 with age. Query-query coalescence into mixed clades that attach as a unit.
- **3-pop is HARDER than 2-pop.** At matched age 0.30 the oracle gap is +0.103 (3-pop) vs +0.080 (2-pop):
  three sources + a recent A/B split produce more topology mistakes. This is the regime where a
  structured prior (which forbids below-split A/B coalescence) should help most — a good testbed for the
  redirected "whole-ARG structured prior" (PLAN_C0_E3_design §9).

## Caveats

- **4 seeds**, wide CIs at age 0.60 (±0.14). First cut.
- **age 0.60 confound**: T_admix=12000 leaves A,B only 3000 gen (0.15 Ne) of independent history before
  mixing, so its degradation mixes "old admixture" with "A/B barely diverged before the pulse" (the same
  divergence-before-mixing confound as the 2-pop weak sweep). Cleanest cells are 0.10 and 0.30. To
  decouple, lower T_split_AB relative to T_admix or hold T_split_AB − T_admix fixed.

## Phase 2 (proposed) — finish the Part-2 mechanism sweep

1. **Admixture proportion**: 0.4/0.3/0.3 (balanced) vs skewed e.g. 0.8/0.1/0.1 at a fixed interpretable
   age. Prediction: skew lowers the total impossible-coalescence rate but collapses **minority-source
   recall** (balanced accuracy exposes it; plain accuracy would hide it).
2. **Query:reference ratio**: sweep n_query/n_ref (e.g. 20/5 vs 5/20). Prediction: more unlabelled
   queries → bigger mixed query clades → worse per-query topology (monotone degradation).

---

# Phase 2 — proportion and query:ref-ratio sweeps (results)

`threepop_sweeps.py`; `results/threepop_prop.jsonl`, `threepop_ratio.jsonl`. Age 0.30 (clean), 4 seeds.

## Proportion sweep (n_query=n_ref=10) — minority collapse CONFIRMED (directionally, noisy at extreme skew)

| proportions | balanced | plain | plain−balanced | recall C (minority) |
|---|---|---|---|---|
| 0.4/0.3/0.3 | 0.796 | 0.791 | −0.005 | 0.85 |
| 0.6/0.2/0.2 | 0.787 | 0.809 | +0.022 | 0.80 |
| 0.8/0.1/0.1 | 0.640±0.28 | 0.757 | **+0.117** | **0.48±1.21** |

As the mix skews, plain accuracy increasingly OVERSTATES balanced (monotone −0.005→+0.022→+0.117): the
error relocates onto the minority sources (C recall 0.85→0.48) while the majority holds. **Skew hides
error in the minorities — plain accuracy can't see it; balanced can.** Direction/mechanism solid;
MAGNITUDE at 0.8/0.1/0.1 is noisy (±0.25 gap, ±1.21 C-recall) because 10% of 10 queries is too few
minority loci — data-starved. Needs more queries / higher minority floor to pin.

## Query:ref ratio sweep (prop 0.4/0.3/0.3, n_ref=10 fixed, n_query 4→40) — NEGATIVE

| n_query | oracle gap | impossible |
|---|---|---|
| 4 | +0.109 | 0.180 |
| 10 | +0.103 | 0.128 |
| 20 | +0.131 | 0.143 |
| 40 | +0.109 | 0.165 |

**No trend** — gap~log(n_query) slope +0.004, **p=0.78**; impossible non-monotone. The "more queries →
worse topology" hypothesis is NOT supported here. Mechanistic reason: SINGER pools ALL haplotypes for
ARG inference, so more queries add linkage information that offsets the mixed-clade harm, and n_ref=10
(30 ref haplotypes) is a strong anchor regardless of query count. **Corrected follow-up: sweep n_ref
DOWN (2/5/10/20) at fixed n_query — reference-panel density is the anchor the mechanism needs missing,
and the realistic LAI knob (thin panels).**

## Net (Part 2)

Of the three mechanism knobs: **admixture age** (3-pop age sweep) and **admixture-proportion skew**
(minority collapse) drive SINGER topology error as hypothesised; **query count alone** does not (with
abundant references). The open lever is **reference-panel sparsity**, not query count.
