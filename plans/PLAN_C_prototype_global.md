# PLAN C prototype — the whole-ARG (non-local) structured prior: minimal decisive test

> **⛔ RESOLVED — STOP (2026-07-26). The whole-ARG pivot, and the entire topology-repair direction, is
> CLOSED on evidence.** Probe 1 (recoverability, `experiments/plan_c/recoverability_probe.py`) found the
> archaic-regime oracle gap is an **identifiability floor**: at **98% of SINGER's painting-error loci the
> true topology fits the mutation data no better than SINGER's** (parsimony tie, 61% with local sites). No
> data-respecting method — local surgery, deep surgery, or a whole-ARG structured prior — recovers a
> topology the ~1-site/tract data does not identify; and a co-ancestry prior over-sorts past the truth
> (E2.5) because the data can't arrest it there. The response to this regime is marginalising the ARG
> posterior (SINGER ensemble merge, §7.4), NOT a better prior. Probe 2 is moot. Details:
> `experiments/plan_c/SWEETSPOT_NOTES.md`. Everything below is the (now-closed) design record.
>
> **⚠ DESIGN SUPERSEDED by adversarial review (2026-07-19).** The deep-surgery prototype below is
> **non-decisive and mis-conceived** — do NOT build it. Verified flaws: (1) it is premised on the reach
> cap being the surgery's TIME constraint, but SWEETSPOT_NOTES attributes the cap to SELECTION (SINGER errs
> where no correct target exists) — UNMEASURED, and if selection, deep surgery is dead; (2) the surgery's
> static per-sample `is_pop` labels are INVALID for admixed queries (the arm-(c) unrunnability E3 abandoned);
> (3) parsimony is the wrong arrest once a regraft changes branch lengths (it can't see the mutation
> likelihood); (4) oracle guide = guaranteed over-sorting GO (redundant with the true-ARG arm), self guide =
> circular; (5) the "2× local delta" GO is the non-estimable ratio-of-tiny-deltas that sank E3 v1.
>
> **REVISED GATE (build only if BOTH green), on existing-style SINGER ARGs — no deep surgery, no arrest, no
> time knob:**
> - **Probe 1 — `reach_any` (topology):** at SINGER painting-error loci, fraction where a correct-ancestry
>   lineage is available at ANY depth for a valid deeper coalescence (the non-local upper bound). Decides
>   time-constraint (fixable) vs selection (fatal). Pre-register: `reach_any` not materially above the local
>   reach 0.26 ⇒ STOP the pivot.
> - **Probe 2 — LOO-guide discrimination:** at `reach_any`-positive loci, does the LOO/outside co-ancestry
>   (on the WRONG SINGER topology) rank the correct deep target above the wrong shallow one (E1-style AUC,
>   low false-flag)? If the realistic guide can't find the correct target even when it exists, the sampler
>   can't either ⇒ STOP.
>
> Only if both green is a build warranted — and then the honest test is a co-ancestry-scaled THREADING
> proposal (structure the proposal, not an oracle target), not deep surgery. The original design follows,
> retained as the reasoning record.

---


Status: **DESIGN — pre-build, under review.** The principled endpoint (PLAN_C_structured_arg_smc.md) is a
structured-coalescent ARG *sampler*. Before building that, this prototype tests the ONE claim the pivot
rests on, with the existing surgery machinery: **is the whole-ARG (non-local) approach not reach-limited,
so it captures materially more of the oracle gap than the local move?**

## Why (the finding that motivates it)

The regime hunt (`experiments/plan_c/SWEETSPOT_NOTES.md`) established:
- A demonstration regime exists (deep split + short tracts + sparse data ≈ archaic introgression): oracle
  gap ~0.13–0.15, majority structure (~0.60), interpretable.
- **The LOCAL move is reach-capped at ~0.26 of SINGER's errors in EVERY regime** (2-pop 0.21, scan 0.29),
  regardless of the reachability *ceiling* (0.87), because SINGER errs precisely where the local correct
  target is ambiguous (selection effect). ⇒ local payoff ~0.26 × gap ≈ 0.04 bal-acc (marginal).
- A whole-ARG prior is NOT reach-limited: ceiling structure × gap ≈ 0.60 × 0.15 ≈ 0.09 (~2×).

## The concrete mechanism difference (grounded in the code)

`_harness.surgery()` regraft candidates require `tm[v] <= tm[u] < tm[par[v]]` (`_harness.py:245`) — the
target branch must be alive at the **wrong, shallow merge time** `tm[u] < T_split`. That IS the reach cap:
the local move can only re-attach where a correct lineage happens to exist at the time SINGER chose.

**The whole-ARG move: allow a DEEPER regraft** — re-thread the detached low-co-ancestry subtree to
coalesce with a co-ancestry-preferred branch at whatever (possibly deeper) time that branch is available,
*adjusting the coalescence time*, arrested by the mutation/parsimony cost. This lets the query coalesce
with its correct source at the RIGHT time even when no correct target exists at SINGER's shallow one —
the thing the local move structurally cannot do.

## The decisive experiment

On the archaic testbed (T_split=5e4, T_admix=2e4, µ≈1.2e-8), compare **painting balanced-accuracy**:

    SINGER  →  local surgery (time-fixed, reach-capped)  →  deep surgery (not reach-limited)  →  true ARG

arrested by parsimony (E2.5's `accept`), K-way, guide = co-ancestry. Two guide variants: **oracle**
(true ancestry — the ceiling) and **self** (the painting belief — realistic). Metric: does deep surgery's
painting delta materially exceed local surgery's (breaking ~0.26 × gap ≈ 0.04)? and does it approach the
oracle gap (~0.13)?

- **GO for the full sampler build** if deep surgery ≫ local (e.g. captures ≥ ~2× the local delta, toward
  the oracle gap) — the non-local advantage is real and worth the sampler.
- **STOP** if deep surgery also caps near local (the reach cap was not the limiter — something else is), or
  if it only works with oracle labels (not self-guided), or if arrested deep surgery over-sorts past the
  true ARG on painting (greedy global moves too strong even with the data arrest).

## Correctness concerns for review (before building)

1. **Deep regraft time-setting.** When re-attaching subtree `c` onto branch `v` at a deeper time, what
   sets the new coalescence time? (midpoint of the overlap of `v`'s span and a plausible window? the
   co-ancestry-implied time?) Must keep a valid tree (`time[parent] > time[child]` strictly) and a
   defined mutation cost.
2. **Mutation/parsimony arrest under a time change.** Parsimony (`fitch_cost`) is time-agnostic, but a
   deeper coalescence lengthens branches → changes the *likelihood* (Poisson mutation clock), not just
   parsimony. Is parsimony still the right arrest, or does deep surgery need the branch-length-aware
   likelihood (the real model)? This is where E2.5's "parsimony too weak on sparse data" bites hardest.
3. **K-way co-ancestry with latent query ancestry.** `coanc`/`descendant_pops` use static per-sample
   deme labels — invalid for admixed queries (the arm-(c) unrunnability, §0 of E3 design). The guide must
   use per-locus co-ancestry from the painting (inside/outside messages) or oracle truth. Which, and is
   the self-guided version circular in a way that breaks it?
4. **Greedy global ≠ structured PRIOR.** E2 showed greedy *local* surgery over-sorts (data-blind); global
   greedy is even stronger. Does arrested deep surgery faithfully upper-bound a reversible structured
   sampler, or does its greediness make it an unreliable proxy (over- or under-stating the prior's power)?
5. **Is this even the right proxy?** The structured prior changes coalescence *rates* globally; global
   surgery moves *one* lineage at a time. Does that capture the prior's essential non-local power, or is a
   different prototype (e.g. re-weighting a decorrelated ensemble by a structured-coalescent likelihood —
   but that was ceiling-limited) closer?

## Phasing

- **P1 (this doc):** deep-vs-local surgery painting delta on the archaic testbed. Decisive GO/STOP for the
  non-local advantage. Reuses `_harness.surgery` (extend to deep regraft + K-way + painting readout).
- **P2 (only if P1 GO):** the actual structured-coalescent guided sampler (PLAN_C_structured_arg_smc.md) —
  co-ancestry-scaled coalescence rates, the reversible move set, detailed balance.
