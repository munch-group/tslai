# Regime hunt for a build-alleviable SINGER topology error — result

`e3_reach_scan.py` (the sweet-spot scan) + `reach_probe.py` (mechanism check). Goal: find a regime where
SINGER often errs on topology **in a way the local co-ancestry threading move could fix**.

## Mechanism checks (cheap, true-ARG only — done BEFORE spending SINGER compute)

- **Ne_admix hypothesis REFUTED** (`reach_probe.py`): reachability = f(window = T_split − T_admix), NOT
  admixed-Ne (identical reach at Ne_admix 1e4 vs 1e5). The original "large Ne_admix rescues reach" idea
  was wrong; caught in minutes, saved a 24-cell SINGER scan.
- **Corrected lever = a DEEP split**: decouples short-tracts-old-admixture (SINGER errs) from reachability
  (large window → correct lineage locally available). reach_probe ceiling at T_split=5e4, T_admix=2e4:
  0.87, tracts 13 kb.

## The scan (T_split=5e4 deep, T_admix × mu, 4 seeds, 95% t-CI)

| mu | T_admix | tracts | true_bal | gap | structure | reach | reach×gap |
|---|---|---|---|---|---|---|---|
| 6e-9 | 10000 | 25 kb | 0.971 | +0.047 | 0.76 | 0.34 | 0.016 |
| 6e-9 | **20000** | **13 kb** | 0.910 | **+0.133** | 0.64 | 0.26 | **0.035** |
| 1.2e-8 | 10000 | 25 kb | 0.971 | +0.039 | 0.72 | 0.29 | 0.011 |
| 1.2e-8 | **20000** | **13 kb** | 0.910 | **+0.148** | 0.61 | 0.31 | **0.048** |
| 3e-8 | 10000 | 25 kb | 0.971 | +0.010 | 0.70 | 0.27 | 0.002 |
| 3e-8 | 20000 | 13 kb | 0.910 | +0.076 | 0.58 | 0.24 | 0.020 |

## Findings

- **The demonstration regime EXISTS: deep split + SHORT tracts (old-but-large-window admixture) + sparse–
  medium data** — archaic-introgression-like. It gives the **largest, most robust oracle gap of the whole
  investigation (~0.13–0.15)**, majority **structure (~0.60)**, interpretable (true_bal 0.91). Short tracts
  (T_admix=20000) are the primary driver — the gap survives even at dense mu; longer tracts (T_admix=10000)
  let SINGER cope (gap ~0.01–0.05, below bar).
- **But reach×gap is MARGINAL** — 0.035–0.048, every cell's CI *touches* the 0.03 bar (not decisively clear
  at 4 seeds).
- **THE STRUCTURAL CAP (key finding): reach_of_fix is stuck ~0.25 in EVERY regime measured** — this scan
  0.29±0.04 (range 0.13–0.51), 2-pop 0.21, archaic 0.18 — **regardless of the reachability ceiling** (0.87
  at deep split). Mechanism: SINGER errs *precisely where the local correct target is ambiguous* (a
  selection effect), so the fraction of its errors a LOCAL move can fix is intrinsically ~¼ and **cannot be
  raised by demography.** ⇒ the local move's payoff caps at reach ~0.26 × best gap ~0.15 ≈ **0.04 bal-acc.**
- **A whole-ARG structured prior is NOT reach-limited**: it could target the full structure fraction, so
  structure ~0.60 × gap ~0.15 ≈ **0.09 bal-acc (~2×)** in the same regime (a ceiling, not yet demonstrated).

## Verdict

The hunt succeeded: the archaic-like regime is where SINGER's topology error is largest and most
structure-dominated. But it **confirms the local threading move is the wrong scope even in its best
regime** (reach-capped at ~¼ everywhere → ~0.04 bal-acc, marginal). The reach cap is a general property,
not a demographic accident. The right instrument remains the **whole-ARG / non-local structured prior**,
which this regime is the ideal testbed for.

---

# Probe 1 (recoverability) — the pivot is DEAD: identifiability floor, not fixable error

`recoverability_probe.py`; `results/recoverability.jsonl`; archaic testbed (T_split=5e4, T_admix=2e4,
µ=1.2e-8), 6 seeds. Carriers (derived-allele sets) are tree-INDEPENDENT genotype data; at each painting-
error locus (SINGER wrong, true right) compare local Fitch parsimony of SINGER's vs the true topology.

| outcome | share of error loci |
|---|---|
| data PREFERS truth (SINGER suboptimal → fixable) | **0.01 ± 0.02** |
| data INDIFFERENT (true parsimony = SINGER) | **0.98 ± 0.03** |
| data prefers SINGER | 0.01 ± 0.03 |

mean parsimony gap (SINGER−true) = −0.00±0.03; mean local sites/error-locus = 1.2; **61% of ties have
local sites** (genuine non-discrimination, not empty intervals).

**Conclusion — STOP the whole topology-repair direction (local surgery, deep surgery, whole-ARG structured
prior).** At 98% of SINGER's painting errors the mutation data does NOT distinguish the true topology from
SINGER's wrong one — an **identifiability floor**: no data-respecting method recovers a topology the ~1
site/tract data does not identify. This is the mechanism behind the reach cap (SINGER errs precisely where
topologies are data-equivalent) and behind "bounded by ARG accuracy" (§7.4/§9) — in the archaic/sparse
regime the bound is IDENTIFIABILITY, not inference quality.

**Why the structured prior can't rescue it (the strongest counter-argument, refuted).** One might hope: if
the data is indifferent, the PRIOR breaks the tie toward the (correct) deme-sorted topology. But the data
is *also* indifferent between the truth and an OVER-sorted topology, and co-ancestry does not uniquely
prefer the truth over over-sorted (E2/E2.5: greedy co-ancestry surgery over-sorts PAST the true floor;
reweighting: ESS≡1, ceiling-limited). So a co-ancestry prior has no data signal that *arrests it at the
truth* — it overshoots. Identifiability (Probe 1) + over-sorting (E2.5) together kill it: nothing lands on
the truth specifically.

**The right response to this regime is NOT a better ARG prior — it is marginalising the ARG posterior**
(the SINGER ensemble merge, §7.4): express the identifiability as a calibrated uncertainty band rather than
trying to "fix" an unidentifiable topology. Probe 2 (guide discrimination) is MOOT — the gate fails at
Probe 1. Caveat: parsimony is cruder than the branch-length Poisson likelihood, but at ~1 site/locus the
mutation signal is genuinely minimal, so the indifference is robust.
