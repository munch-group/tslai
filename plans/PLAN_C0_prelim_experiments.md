# PLAN C0 — Preliminary experiments to de-risk PLAN C (structured-SINGER)

> Run **before** planning the SINGER C++ modification (`plans/PLAN_C_structured_arg_smc.md`). Every
> experiment here is **offline / Python on SINGER's existing output** — none touches SINGER internals —
> so the whole phase is cheap relative to the build and can *kill or green-light it* first. They also
> double as the build's **validation baselines**: the true-ARG floor, the local-correction ceiling, and
> the LAI payoff are exactly the targets the built sampler must hit, so nothing here is throwaway.
>
> Reused harness: the clean-split / pull–mis-paint machinery (`link.py`), the reweighting-potential
> machinery (`reweight.py`; `accumulate_sufficient_statistics(...).loglik`, `output.loo_posterior_table`),
> the admixture LAI harness (`experiments.py`, `sim.py`, `validate.py`), and `msprime` for
> structured-coalescent ground truth.

---

## The decision this phase answers

PLAN C's bet is: **guiding SINGER's threading by co-ancestry, i.e. scaling attachment weights by**
$\mathrm{coancestry}(n,e)=\sum_d a_n(d)\,a_e(d)$, **will draw structure-respecting topologies and cut the
pull/mis-paint rate below the reweighting ceiling toward the true-ARG floor.** Three things must hold for
that bet to pay off, and each has a cheap offline test with a **kill criterion**:

1. the co-ancestry signal **discriminates good from bad attachments** at the granularity the HMM uses (E1);
2. **local, co-ancestry-guided topology moves can actually reach the floor** (E2 — the keystone);
3. the achievable gain is **real and material in the target application** (admixture LAI, incl. older
   admixture), not just the clean-split diagnostic (E3).

Three further experiments **inform the design** rather than gate it (E4 marginal-vs-exact SC; E5 the
`Q`/self-consistency loop; E6 cost). **Gate: build iff E1 ∧ E2 ∧ E3 are green.**

> **⛔ OUTCOME (2026-07): the gate FAILED at E3 — the PLAN C build (local AND whole-ARG) is CLOSED.** E1 ✓
> (co-ancestry discriminates), E2 ✓ (local moves powerful) but E2.5 showed greedy over-sorts and the effect
> is **sparse-data-only**; **E3 ✗** — the archaic-regime oracle gap is an **identifiability floor** (the
> data doesn't prefer the true topology at 98% of error loci), so no topology-repair method helps. E4–E6
> were not needed. Full trail in the E3 block below and `plans/PLAN_C0_E3_design.md`; the durable lesson
> (better ARG *inference* can't cross an identifiability bound; marginalise the posterior instead) feeds
> `PLAN_PUBLICATION.md`.

---

## E1 — Attachment-level co-ancestry discrimination *(cheapest; direct mechanism test)*

> **[RESULT — GREEN]** (`e1e2.py`, T_split 10k/20k × 2 seeds). Co-ancestry **0.335 at impossible vs
> 0.909 at ok merges, AUC 0.986, 0.00 false-flag** (no ok merge scores < 0.5). Discriminates cleanly and
> *specifically*. Passed (kill was AUC ≈ 0.5).

**Goal.** The build scales HMM attachment weights by $\mathrm{coancestry}(n,e)$. Does that quantity
actually separate *correct* coalescences from *impossible* ones in SINGER's own output?

**Method.** Clean 2-pop split, no admixture (as `link.py`), several seeds × depths. Paint the SINGER ARG
(LOO / outside messages, `output.loo_posterior_table`). For **every coalescence node** in every marginal
tree, compute the co-ancestry of its two merging child-subtrees, $s=\sum_d a_i(d)\,a_j(d)$ (using the
outside deme-probabilities so a lineage's own label doesn't score its own merge), and label the
coalescence *impossible* (cross-population with node time $< T_{\text{split}}$) vs *ok*. Report the two
$s$-distributions and their separation (**AUC / mean gap**), span-weighted.

**De-risks.** That the guiding potential lives at the *attachment* granularity, not just the whole-tree
level the reweighting test (`reweight.py`, corr $-0.58$) already showed.

**Go / kill.** Go: AUC $\gtrsim 0.8$ (impossible merges have clearly lower co-ancestry). **Kill:**
AUC $\approx 0.5$ ⇒ the co-ancestry factor cannot distinguish good from bad attachments ⇒ the modified
HMM won't help ⇒ do not build. *Effort: hours (pure analysis of existing SINGER runs).*

---

## E2 — Local-correction ceiling: reachability + greedy surgery *(the keystone)*

> **[RESULT — GREEN, both rungs]** (`e1e2.py`, `e2surgery.py`).
> *Reachability:* **~100 %** of impossible merges have a same-deme alternative branch available at their
> coalescence time (best-alt co-ancestry 0.856).
> *Greedy surgery:* acting on it drives pull **0.041 → 0.013 across 4 conditions — below the reweighting
> ceiling (0.032) AND below the true floor (0.027).** So local guiding is **not ceiling-limited** (the
> keystone GO) — but co-ancestry *alone* is data-blind and **over-sorts** past the truth (it also removes
> legitimate ILS). Defines the build: reweighting = likelihood-but-no-power (ceiling-limited); surgery =
> power-but-no-likelihood (over-sorts); the guided sampler keeps **both** (local moves × soft co-ancestry
> × mutation likelihood → arrests at the truth).

**Goal.** The guided sampler makes *local* (per-attachment) moves, not global restructuring. Can local,
co-ancestry-guided moves get from SINGER's topology to (near) the true floor? This is the closest offline
proxy for the whole build.

**Method, two rungs.**
* **(a) Reachability (cheap).** For each impossible coalescence, ask whether a *compatible* alternative
  attachment exists locally: is there another branch in the marginal tree, time-valid and with high
  $\mathrm{coancestry}$ to the offending lineage, that the guided threading *could* have chosen? Fraction
  of impossible merges that are locally repairable = the ceiling on what local guiding can fix. (If the
  only available branches are all wrong-ancestry, the right lineage isn't present locally — a
  recombination/global issue local guiding can't touch.)
* **(b) Greedy surgery (stronger).** Actually perform it: detach the minority-ancestry lineage from each
  mixed low-co-ancestry clade and regraft to the co-ancestry-maximising, time-valid branch; iterate to a
  budget. Then re-measure pull/mis-paint of the surgically-corrected ARG.

**De-risks.** Whether the errors are *local and repairable* (guided threading suffices) or *entangled*
(needs global moves — a much harder build).

**Go / kill.** Go: greedy surgery drops pull/mis-paint from SINGER (naive $0.042$ / min-member $0.032$)
**toward the true floor $0.027$ — below the reweighting ceiling.** **Kill / rethink:** surgery stalls at
or above the min-member ceiling, or fixing one merge creates others ⇒ local guiding is insufficient ⇒
the build would need global moves; reconsider scope before planning it. *Effort: 1–2 days (needs a small
ARG-SPR helper; reachability rung alone is hours).*

---

## E2.5 — Likelihood-arrested surgery *(added by review; do FIRST — can moot the C++ build)*

> **[RESULT — nuanced; the greedy shortcut does NOT suffice, and the effect is sparse-data-only]**
> (`experiments/plan_c/e2_surgery.py`, 6 seeds × 2 depths, CIs). Parsimony-arrested SPR helps only
> *partway* on sparse data (pull SINGER 0.046 → blind 0.015 → **arrest 0.018**, floor 0.026 — still
> over-sorts); the dense control (µ×10) reaches the floor only where **ILS is low** (T=20k arrest 0.015 =
> floor) and still under-shoots at high ILS. Greedy is **monotone-biased** (only removes cross-deme merges),
> so it over-sorts regardless — a *reversible full-likelihood* sampler is needed. **Decision → do NOT ship
> the greedy offline tool.** And on dense data **SINGER is already at the floor** (0.029 vs 0.028) ⇒ the
> whole opportunity is a **sparse / low-information** phenomenon ⇒ **E3 is now pivotal** (does the
> sparse-regime benefit reach LAI at older admixture?). Directionally the likelihood-arrest thesis holds.

**Goal.** Measure the build's *defining* mechanism directly, and test whether an offline Python tool
already suffices. E2 showed co-ancestry surgery has the *power* to move topology but **over-sorts**
because it is data-blind; the build's thesis is that **soft co-ancestry × SINGER's mutation likelihood**
lands *at* the true floor. That has never been measured.

**Method.** Repeat E2's greedy SPR, but **accept each regraft only if it does not lower the mutation
log-likelihood beyond a threshold** (i.e. arrest the over-sort with the data). Also test the
**time-inhomogeneous** co-ancestry rate (relax to panmictic above $T_{\text{split}}$) — the suspected
cause of the over-sort. Report pull with CIs; diagnose whether the residual over-sort is concentrated at
node times $> T_{\text{split}}$ (the ILS band).

**Go / kill + decision node.** Go: pull lands **within CI of the true floor (~0.027)**, not the
over-sorted 0.013. **Then decide:** if likelihood-arrested surgery reaches the floor *and* delivers the E3
payoff, an **offline Python tool may suffice** → ship Python v1, **demote the in-SINGER C++ build to a
later speed/joint-sampling refinement**. If it still over-sorts even with the likelihood arrest and the
inhomogeneous rate, the fix is subtler than a local greedy accept — informs the full sampler's design.
*Effort: 1–2 days (extends the committed E2 harness).*

---

## E3 — Payoff in the target application: admixture LAI (incl. older admixture)

> **[RESULT — NO-GO for the local build, and the WHOLE PLAN C direction is now CLOSED — identifiability
> floor]** (`plans/PLAN_C0_E3_design.md` §8–§9; `experiments/plan_c/{e3_gate,e3_attribution,e3_reach,
> e3_reach_scan,recoverability_probe}.py`). E3 **reversed twice** before resolving (a v1 GO and a v2 design
> each withdrawn under adversarial review — saturating fixed `Q0`; `mean_ci` z-not-t; plain-not-balanced
> accuracy; an unrunnable admixed-query arm (c)). Corrected result: the oracle gap (true − single SINGER)
> is **real (+0.097 bal-acc pooled over old-admixture cells, p=3.6e-7)** but the local move reaches only
> ~0.26 of it (structural selection cap in every regime) ⇒ **local build ≈ 0.02 bal-acc, NO-GO.** The
> attribution corrected "diffuse" → **~46% of the excess error is genuine below-split STRUCTURE**, so the
> *premise* was right and the *scope* wrong — redirecting to a whole-ARG (non-local) structured prior.
> **That pivot was then killed by Probe 1 (recoverability):** carriers are tree-independent, so comparing
> local Fitch parsimony of SINGER's vs the true topology at painting-error loci asks whether the data even
> prefers the truth — **at 98%±3% of error loci it does NOT (parsimony tie, 61% with local sites; ~1
> site/tract).** ⇒ **the archaic oracle gap is an IDENTIFIABILITY floor, not a fixable inference error.** No
> topology-repair method (local surgery, deep surgery, whole-ARG prior) recovers a topology the sparse data
> does not identify; and a co-ancestry prior over-sorts past the truth (E2.5). **The gate FAILS: nothing
> further to build in PLAN C.** The response to this regime is marginalising the ARG posterior (SINGER
> ensemble merge → calibrated uncertainty, §7.4), not a better prior — which folds directly into
> `PLAN_PUBLICATION.md` §7.2 (per-locus power / identifiability track).

**Goal.** E1–E2 use pure samples on a clean split. The deliverable is LAI on *admixed queries*. Size the
gain in the units that matter, and check it lands where nothing else could.

**Method.** Admixture sims with known local ancestry (`experiments.py` / `sim.py`), across admixture age
(recent → old, the §9 axis) and structure strength. Paint queries on **(a) SINGER ARG, (b) true ARG,
(c) greedy-surgery-corrected SINGER ARG** (from E2). Report balanced accuracy, calibration (ECE),
tract-boundary error (`validate.py`), and confidence.

**De-risks.** That the true-ARG advantage over SINGER (i) is material in admixture LAI, not just the
clean-split diagnostic; (ii) is captured by *local* correction (c ≈ b); and (iii) — the prize — **extends
the older-admixture reach** where the query↔reference link, not ILS, is the limit, i.e. the regime
POLEGON, reweighting, and panmictic SINGER all left on the table (§9).

**Go / kill.** Go: (a)→(b) gap is worth a C++ build **and** (c) recovers a good fraction of it, **and**
the gain persists/grows at older admixture. **Kill:** the gap is small, or confined to regimes where
painting is already at ceiling, or vanishes at older admixture (then the binding constraint is the §9
signal-loss, which topology cannot fix, and the build is mis-targeted). *Effort: 2–3 days (reuses the LAI
harness; SINGER runs dominate wall-clock).*

---

## E4 — Marginal-vs-exact structured-coalescent fidelity *(design-informing)*

**Goal.** PLAN C uses the **marginal (MASCOT)** co-ancestry rate, not the exact structured coalescent. Is
the approximation good enough in our regimes?

**Method.** Simulate genealogies under the **exact** structured coalescent (`msprime` demes + migration)
across migration rate and #demes. Check that (i) the marginal deme-probabilities $a_i(d,t)$ that tspaint's
pruning produces track the true lineage deme distributions, and (ii) the marginal rate
$\sum_d a_i a_j/N_d$ ranks candidate coalescences consistently with the exact rate.

**Informs.** Whether marginal suffices (cheap, MASCOT-style) or the build needs the exact/BASTA-style rate
(costlier) — and where the marginal bias bites (expected: high migration, many demes). Not a gate; a
scoping input + a documented limitation. *Effort: 1–2 days.*

---

## E5 — `Q` identifiability & the self-consistency loop *(design-informing / de-risk the EM outer loop)*

**Goal.** The co-ancestry rate uses tspaint's $Q$ as migration, and the build's paint↔thread loop refits
$Q$ between sweeps. De-risk both offline.

**Method.** (i) Confirm $Q$ (migration) is identifiable jointly with $N$ and that E1's discrimination is
robust to $Q$ mis-estimation (partially seen: pooled vs true $\theta$ gave corr $-0.58$ vs $-0.59$).
(ii) **Prototype the fixed point without SINGER:** iterate `paint SINGER ARG → down-weight its impossible
coalescences in the co-ancestry rate → re-estimate Q (M-step) → repaint`, and check that $Q$ and the
implied down-weighting **converge** (don't oscillate/collapse). Damp if needed.

**Informs.** Whether to iterate EM-style or sample $\theta$ jointly; whether damping is required. De-risks
the chicken-and-egg before it is written in C++. *Effort: 1–2 days.*

---

## E6 — Cost proxy *(feasibility)*

**Goal.** PLAN C claims the overhead is "within a small constant of panmictic SINGER." Check the dominant
new cost — refreshing the painting of the partial ARG during threading.

**Method.** Time tspaint's incremental pruning/painting on partial ARGs of growing size against SINGER's
per-lineage threading time; estimate how often a refresh is actually needed (only branches whose
co-ancestry the new lineage changes).

**Informs.** Whether the painting refresh must be incremental/cached to stay cheap; sets the performance
budget for the build. *Effort: hours–1 day.*

---

## Sequencing & gate

```
E1 (hours) ──▶ E2 (keystone) ──▶ E3 (target-app payoff) ──▶  GATE: build iff all green
   │                                                          │
   └── E5 (Q / self-consistency) ── E4 (marginal fidelity) ── E6 (cost)  ── inform the design
```

Run **E1 first** — if the co-ancestry factor doesn't discriminate, stop. Then **E2** — the single most
decisive test (can local guiding reach the floor?). Then **E3** — is the payoff real in admixture LAI and
does it extend older-admixture reach. E4–E6 can run in parallel once E1 passes; they shape the build
rather than gate it. **Only after E1 ∧ E2 ∧ E3 are green do we write the detailed SINGER-modification
plan.** Everything measured here becomes the built sampler's acceptance test (§6 of PLAN C).
