# plans/ — overview & status (entry point)

_Last synced: 2026-07-27._ Start here. This file explains what each doc in `plans/` is for and gives an
executive summary of where the project's plans stand. Read `PLAN_PUBLICATION.md` next.

---

## Executive summary

The project has **two shipped feature tracks** (introgression/QC and reference-free archaic detection),
**one large research investigation that is now CLOSED with a decisive result** (the PLAN C structured-ARG
sampler), and **one active strategic track** (publication + the competitor head-to-head).

- **Method core is built and validated** (painting, calibrated posteriors, learned credibility,
  edge-blocked sufficient statistics, SINGER/POLEGON front ends, introgression & archaic tools). Details
  live in `CLAUDE.md`, not here.
- **PLAN C (build a structured-coalescent-guided ARG sampler to beat SINGER's topology error) is CLOSED —
  do not build.** The de-risking gates ran to a clear stop: better ARG inference cannot help in the regime
  it targets because the error is an **identifiability floor** (at ~98% of an ARG painter's error loci the
  *true* topology fits the sparse mutation data no better than the inferred one). The durable lesson —
  *painting is bounded by ARG **identifiability**, not inference quality, in the thin-data regime; the
  response is to marginalise the ARG posterior, not to improve the point estimate* — is itself a
  publishable finding and feeds the publication plan.
- **Publication strategy is the live front.** The original framing ("first generative/calibrated
  tree-native LAI reaching older admixture") is dead — every clause is claimed by the
  HAPMIX→GLOBETROTTER→MOSAIC→GhostBuster lineage or by ARGMix/AncestralPaths. The recommended flagship is
  **validated ghost/archaic inference (baboon hold-out ground truth) + genealogical-uncertainty
  propagation**, the one axis nobody else occupies. Three cheap Phase-0 measurements decide whether a
  standalone methods paper also exists.
- **The ARG-native head-to-head is scoped:** a live re-run of the two direct competitors is
  blocked/expensive, but neither is calibrated, so the plan is to run tspaint on *their* published
  benchmark rather than their code on ours.

**Single most important open question (gates most of Part II of the publication plan):** which *Papio*
(baboon) whole-genome data the group actually has — species, coverage, a characterised hybrid zone.

---

## The documents, by track

### Publication / strategy (the live front)

| file | role | status | key takeaway |
|---|---|---|---|
| **`PLAN_PUBLICATION.md`** | **Master publication roadmap** — the authoritative strategy. Part I = near-term (what survives, what to stop claiming, the 3 Phase-0 measurements, the framing decision); Part II = the ambitious flagship (baboon-validated ghost inference). | **Active — the doc to drive from.** | Original framing dead; don't win on accuracy. Real unclaimed opening = **propagating genealogical uncertainty** + **validating** ghost detection (baboons give the ground truth hominins can't). Recommended paper = one instrument, one baboon dataset, three findings, falsifiability as the spine. Blocked on the baboon-data question. |
| **`HEADTOHEAD_scoping.md`** | Scopes the head-to-head vs the two ARG-native LAI competitors (ARGMix, AncestralPaths). | **Complete (2026-07-27).** | ARGMix = **no public code/weights** (blocked); AncestralPaths = multi-day legacy-TF port (unlicensed, RELATE-only, hardcoded demography). **Neither is calibrated** → calibration axis uncontested *vs these two*. Recommendation: **run tspaint on THEIR published benchmark via `io_relate`**, not their code on ours. Verified DOIs/authors (clears the `[verify-DOI]` flag). |
| **`HEADTOHEAD_ghostbuster.md`** | Plan for the decisive §2.2 head-to-head vs **GhostBuster** (the closest competitor). | **Scoped — GO (2026-07-27).** | Public GPL-3.0 code (`MyersGroup/GhostBuster`, Loya-first); a **same-ARG runner already built** + scoring scripts committed → clean live head-to-head. **Reframes the contest:** GhostBuster IS calibrated (ECE + bootstrap SEs), so tspaint's edge narrows to **ARG-posterior marginalisation** (SINGER ensemble vs their single Relate estimate) + the **full-topology-vs-coalescence-times thinning ladder** (the §3.3 test); it also **contests the §3.3 novelty** (their node-persistence tackles the same double-counting). Three phases: R² number, thinning ladder, ensemble. |

### Shipped feature tracks

| file | role | status | key takeaway |
|---|---|---|---|
| **`PLAN_A_workflows.md`** | Promote the introgression primitives (per-tip credibility, LOO map, foreignness track) into three user-facing diagnostics: reference QC, anonymous foreign tracts, ghost flag. | **SHIPPED.** | Three workflows **nest** on two engines — the LOO/outside message and the per-locus `foreignness_track` (`loo` / `fit` / `depth`). QC ⊂ anonymous-foreign ⊂ ghost. |
| **`PLAN_B_archaic_detector.md`** | Promote the depth signal into a **generative** reference-free archaic detector (a genome-axis deep-coalescence-emission HMM). | **GO — built (branch `plan-b-archaic`).** | Beats the Plan A fixed-threshold flag (recall 0.99–1.00 vs 0.38–0.54 at equal precision); learns the archaic divergence depth; identifiability collapse fixed by three emission guards. Outstanding: rank-depth/Relate-calibration variant, Speidel-2019 baseline. |

### PLAN C — structured-coalescent ARG sampler (CLOSED investigation)

_The whole cluster is a **closed reasoning record**: an idea de-risked to a decisive negative. Kept
because the negative is publishable and the method (design→review→run, gate-before-build) is the project's
model for rigor._

| file | role | status | key takeaway |
|---|---|---|---|
| **`PLAN_C_process.md`** | The "plan for the plan" / meta-process doc: living status log, glossary of the lingo (pull rate, reach cap, over-sort, twisted-SMC…), the no-resources-spared + design-review-before-build discipline. | **Active record** (the log for the C investigation). | Read this for the *narrative* of how C was gated and closed, and for the glossary. Final entry: the whole direction is closed on the identifiability floor. |
| **`PLAN_C0_prelim_experiments.md`** | The de-risking gate suite E1–E6 (offline, on SINGER's existing output) that had to pass **before** building. | **Gate FAILED at E3 → closed.** | E1 ✓ (co-ancestry discriminates, AUC 0.986), E2 ✓ (local moves powerful) but E2.5 → greedy **over-sorts** and the effect is **sparse-data-only**; **E3 ✗ identifiability floor.** E4–E6 not needed. |
| **`PLAN_C0_E3_design.md`** | The pre-registered redesign of the pivotal E3 gate (after two withdrawn verdicts), plus its results (§8) and the attribution follow-up (§9). | **Complete — NO-GO.** | Oracle gap is **real** (+0.097 bal-acc, p=3.6e-7) but not addressable by a local move (reach-capped ~¼); §9 corrected "diffuse" → **~46% genuine below-split STRUCTURE error**, redirecting to a whole-ARG prior (later killed). Model of pre-registration to avoid rationalised GO/STOP. |
| **`PLAN_C_structured_arg_smc.md`** | The build sketch — the principled endpoint (co-ancestry-scaled coalescence rates; MH form + SINGER-embedded threading form, MathJax). | **CLOSED — do not build (local or whole-ARG).** | The design record. Closed by the identifiability floor: no topology-repair sampler recovers a topology the data doesn't identify. Reopen only if a genuinely different (non-topology) mechanism appears. |
| **`PLAN_C_prototype_global.md`** | Design for a minimal prototype of the whole-ARG (non-local) prior, to test the pivot before building it. | **Killed pre-build by review → then STOP by Probe 1.** | The deep-surgery prototype was mis-conceived (adversarial review); its cheap replacement — the two-probe gate — failed at **Probe 1 (recoverability = identifiability floor)**. Example of a build stopped by a cheap measurement instead of code. |

---

## Reading order

1. **`PLAN_overview.md`** (this file) → 2. **`PLAN_PUBLICATION.md`** (the strategy and the decisions that
   matter) → then dive into a track as needed. For the C investigation, read `PLAN_C_process.md` for the
   narrative + glossary, then `PLAN_C0_E3_design.md` for the decisive gate. `HEADTOHEAD_scoping.md` is
   self-contained.

## Current status & next actions (from `PLAN_PUBLICATION.md`)

- **🔴 Answer the baboon-data question** — gates the whole flagship (Part II).
- **🔴 Phase 0 (3 cheap measurements): read GhostBuster's supplement + MOSAIC's model section; the
  GhostBuster head-to-head on their sims; the topology/thinning ladder** — these decide whether a
  standalone methods paper exists (does full-topology pruning beat a thinned coalescence-time summary?).
- **Add the field-standard metrics** (`r²`, `E[r²]`, `Rst`, plain accuracy) and missing runners
  (MOSAIC, FLARE, Loter) to `benchmark`.
- **Head-to-head:** implement the scoped strategy — reproduce the European-aDNA benchmark and run tspaint
  (via `io_relate`) against ARGMix/AncestralPaths's published numbers, adding the calibration they omit.
- **Housekeeping from the C closure:** re-run the Ne=1e4 painting numbers invalidated by the fixed-`Q0`
  bug (CLAUDE.md §7.4), now that `fit` auto-scales and warns.
