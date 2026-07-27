# E3 (LAI payoff gate) — pre-registered design, v2

Status: **DESIGN — pre-launch, under adversarial review.** Supersedes the v1 run whose GO verdict was
withdrawn (see "What v1 got wrong"). Nothing here is a result.

Gate question (`PLAN_C0` §E3): **would the PLAN C build — a structured-coalescent ancestry-guided ARG
sampler — materially improve local ancestry inference (LAI)?**

---

## 0. What v1 got wrong (why this redo exists)

An adversarial review (2026-07-17) demolished v1's "GO". Verified failures:

| # | Flaw | Evidence |
|---|---|---|
| 1 | **Gate criterion never evaluated** — `PLAN_C0` requires arms (a),(b),**(c)**; v1 ran only (a),(b). | `e3_lai_payoff.py:101-102` |
| 2 | **(a)→(b) is an ORACLE bound, not achievable.** At ~400 sites the data does not identify the true ARG; no sampler recovers it. E2.5 already showed local co-ancestry moves over-sort rather than land on truth. | `PLAN_C0:98-106` |
| 3 | **`mean_ci` used z=1.96 at n=5** → half-widths 42% too narrow. Corrected: only T=1500 has p<0.05; **no cell survives Bonferroni**. "+0.077±0.058 excludes zero" was **false** (true CI [−0.004,+0.159], p=0.058). | `_harness.py` (now fixed) |
| 4 | **Plain, not balanced, accuracy** — violating CLAUDE.md §9 ("report balanced accuracy + confidence") and `PLAN_C0:136`. `f_A=0.5` sets the *pulse* fraction, not realised ancestry. At T_admix=300 the expected switches/query is **0.15** ⇒ ~86% of queries are single-state ⇒ realised balance ≈ Binomial(10,0.5)/10, and imbalance **tightens with age** — a metric artifact pointing the same way as the claimed trend. | `e3_lai_payoff.py:111-119` |
| 5 | **The trend was an illusion.** `gap/singer_error` = 0.30/0.47/0.41/0.45 — **flat**. "Gap grows with age" restates "SINGER's error grows with age" (§9 signal loss). | verified |
| 6 | **`rev` (SINGER right, true ARG wrong) never computed** — nonzero at every age (0.036 at T=3000 ≈ 19% of error mass) ⇒ `frac_fixable` overstates the net share by ~43%, and the "upper bound" is not one per-locus. | verified |
| 7 | **Merge asymmetry** — 8-member merged SINGER vs 1-member true paint; CLAUDE.md's merge-helps hunt documents a ~0.02 argmax penalty ≈ the entire T=700 gap. Biases **toward** GO. | `e3_lai_payoff.py:101-102` |
| 8 | **Sub-protocol MCMC** — thin=30 / burn-in 60 (300 iters) vs the project's validated thin=50 / burn-in 200. Under-mixed SINGER inflates the gap ⇒ **toward** GO. | `io_singer.py:154-155` |
| 9 | **No dense control**, so E3 cannot tell whether its gap is E2.5's sparse-data-only phenomenon. | `PLAN_C0:104-106` |
| 10 | **No provenance** — rows omit `T_split`, `Ne`, `L`, `mu`, MCMC knobs; `T_split` (worth 11×) survived only in a filename, and the committed default reproduced the *other* regime. | `e3_lai_payoff.py:79,118-119` |

**What survives from v1:** a nonzero mean gap exists — 18/20 paired cells positive, sign test
**p≈4e-4**. Its *size at any age* is not established.

---

## 1. Arms (all painted on the SAME sim, per seed — paired)

| arm | what | why |
|---|---|---|
| **(a) singer_merged** | paint the SINGER ensemble, merged | today's product |
| **(a′) singer_single** | mean over the individual members' paintings | **controls flaw 7** — separates merge dilution from topology error |
| **(b) true** | paint the true ARG | **oracle** bound (loose; not achievable) |
| **(c) surgery** | paint the co-ancestry-SPR-corrected SINGER ARG (parsimony-arrested, E2.5's `accept`) | **THE gate** — the only arm estimating what the *build* can reach |

Headline quantity: **`recoverable_frac = (c − a′) / (b − a′)`** — the achievable share of the oracle gap.
`(b − a′)` alone is explicitly NOT the gate.

## 2. Metrics (per cell) — via `validate.py`, not hand-rolled

- **`balanced_accuracy`** (primary; `validate.py:115`) for every arm. Plain accuracy retained only for
  continuity with v1.
- **`mean_confidence`**, **ECE** (calibration), **tract-boundary error** — required by `PLAN_C0:136`.
- **`fix` / `lost` / `rev`** as raw counts (flaw 6), and `net_fixable = (fix−rev)/singer_error`.
- **`realised_A_fraction`** per seed (flaw 4) + expected switches/query, so class imbalance is visible.
- **Interpretability flag** (`both_collapsed`): a cell is interpretable **only if `true_bal_acc > 0.60`
  with its CI excluding 0.5**. Otherwise it reports *"no signal remains"* and is **silent on topology** —
  it is NOT evidence topology is unimportant. (Critical: `frac_fixable → 0.50` when both arms sit at
  chance, which is *inside* v1's observed range — that metric cannot detect the collapse.)
- Full provenance in every row: `Ne, T_split, T_admix, L, mu, r, f_A, n_admix, n_ref, thin, burnin,
  ts, max_iter, seed`, `fit` convergence, and `MISSING_INFO` span excluded.

## 3. Regimes (the confound that v1 fell into)

LAI difficulty depends on **two independent quantities**, and v1 conflated them:
- `T_admix / Ne` — genealogical query↔reference signal (coalescent units)
- `r · T_admix · L` — tract structure, a function of `T_admix` in **generations**, no `Ne` in it

⇒ "0.3 Ne at Ne=1e3" ≠ "0.3 Ne at Ne=1e4". **Ne units alone do not define the regime.** Hence:

- **`Ne ∈ {1e4 (primary, per user), 1e3}`** — two Ne so the scaling is *tested*, and Ne=1e3 connects to
  §9's signal-loss curve (measured at Ne=1e3, T_split=5 Ne).
- **`T_split` held FIXED within each age sweep** (v1's fatal confound was moving it with age). Two
  depths, treated as a **2-D design** with overlap so the `T_split` main effect is identified separately
  from age: `T_split ∈ {1 Ne (weak — where the payoff lives), 5 Ne (deep control)}`.
- **Ages** as fractions of `T_split`: `{0.03, 0.07, 0.15, 0.3, 0.6, 0.8} × T_split` — capped at 0.8 so
  `T_admix < T_split` never collides with the split (v1's weak sweep crashed at T_admix > T_split and
  its 0.75-of-split cell had only 500 generations of source divergence).
- **Density**: sparse (`mu=1.2e-8`) + a **dense `mu×10` control** at the highest-signal age (flaw 9).
  Note `L=1e5` starves *linkage* as well as mutation information — µ is the right sparsity axis (E2.5
  varied µ at fixed L); keep `L` fixed and vary µ.

## 4. Power / seeds

v1's effective sample size was ~10–25 ancestry blocks per seed (the 400-pt grid is ~100–1000×
pseudo-replicated), which is why per-seed gaps spanned 44×. Grid refinement cannot help.
- **n = 10 seeds** per cell (v1's d=1.18 at T=3000 ⇒ ~85% power at n=10).
- **Sim seed and SINGER MCMC seed decoupled** (v1 confounded them: `_seed=seed`).

## 5. Analysis (pre-registered)

- **t-based CIs** (`mean_ci`, fixed 2026-07-17) — never the normal quantile at these n.
- **Paired** t-test per age (arms share the sim) + **sign test**; a **pooled sign test** as the primary
  existence claim (non-parametrics at n=5 cannot reach α=0.05 — min two-sided p = 2/32).
- **Multiplicity stated explicitly**; report corrected and uncorrected.
- **Trend tested by regression** `gap ~ log(T_admix)` with seed as a random effect — and, decisively,
  the same on **`gap / singer_error`** and on `recoverable_frac`. Prediction from v1: slope ≈ 0.
- **No per-cell precision beyond 2 s.f.** (v1 printed 5 s.f. on ~10 effective observations).

## 6. Go / No-Go (pre-registered, so it cannot be rationalised after the fact)

**GO** requires **all** of:
1. `(b − a′)` gap is real (already established: pooled sign test p≈4e-4) **on balanced accuracy**;
2. **arm (c) recovers a material share** — `recoverable_frac` CI excluding 0, of a size worth a C++
   build (pre-register: **> 0.3**);
3. the payoff survives in an **interpretable** regime (`true_bal_acc > 0.60`), and is **not** confined
   to cells that only exist because SINGER ran sub-protocol;
4. the absolute recoverable accuracy is material where `both_collapsed` is false.

**NO-GO / STOP** if: `recoverable_frac` ≈ 0 (the oracle gap is real but unreachable by local
co-ancestry moves — E2.5's over-sort finding generalising); or the gap vanishes under balanced
accuracy; or it survives only at `thin=30`.

**Explicitly NOT a GO:** a large `(b − a′)` alone. That is the oracle, and v1's error.

## 7. Phasing (to fit usage limits)

- **P1 (decisive):** Ne=1e4, T_split=1 Ne, all 4 arms, 6 ages × 10 seeds, balanced accuracy. Answers
  the gate in the regime where the payoff lives.
- **P2:** dense µ×10 control at the best age (flaw 9) + the T_split=5 Ne depth control.
- **P3:** Ne=1e3 replication (tests the coalescent-scaling claim; connects to §9).

---

## 8. RESULT (2026-07-17) — gate complete, verdict NO-GO

Ran `experiments/plan_c/e3_gate.py`: the 5 P0-interpretable cells × 8 seeds, full protocol
(thin=50, burn-in 200, `Q0=None`, `estimate_pi=False`, balanced accuracy). Arms (b) true, (a´)
single-member SINGER, (a) merged. Addressable-market decomposition replaces the unrunnable v2 arm (c)
(§0/A1). Results in `experiments/plan_c/results/e3_gate_interpretable.jsonl` / `e3_gate_summary.txt`.

| cell | true | single(a´) | **oracle gap** | **addressable** | rev |
|---|---|---|---|---|---|
| moderate Fst.33, age 0.15 | 0.896 | 0.822 | +0.074 (p .005) | 0.06±.04 | .042 |
| moderate Fst.33, age 0.30 | 0.716 | 0.636 | +0.080 (p .023) | 0.13±.08 | .085 |
| strong Fst.50, age 0.60   | 0.813 | 0.705 | +0.109 (p .001) | 0.10±.05 | .080 |
| archaic Fst.71, age 1.50  | 0.815 | 0.716 | +0.099 (p .019) | 0.09±.03 | .089 |
| archaic Fst.71, age 2.00  | 0.713 | 0.614 | +0.099 (p .051) | 0.23±.08 | .123 |

**Finding 1 — the oracle gap is REAL.** Pooled over old-admixture cells (age≥0.3, n=32): **+0.097
bal-acc, paired p=3.6e-7, 29/32 positive**. Better ARG inference would improve LAI ~0.1 bal-acc — and
it survives the two corrections that inflated v1 (single-member arm removes the ~0.02 merge penalty;
balanced accuracy removes the class-imbalance artifact). Confirms §7.4 "bounded by ARG accuracy" with
honest stats.

**Finding 2 — the gap is NOT reachable by the PLAN C mechanism.** Addressable share (fix mass at
loci with a nearest-ref-wrong-ancestry `pull` AND a locally-reachable correct-ancestry ref — exactly
what co-ancestry-guided threading repairs): **0.06–0.23, no cell's CI reaches the pre-registered 0.3**;
mean 0.122; 3% of seeds >0.3. The build would capture ≈ 0.1 × 0.2 ≈ **0.02 bal-acc** from a C++
modification to SINGER's threading HMM.

**Verdict: NO-GO for the PLAN C build as scoped** (pre-registered STOP: addressable ≪ 0.3). The gap is
real but the *local*-co-ancestry mechanism reaches only a minority of it. **[The "rest is diffuse" claim
here was CORRECTED by the §9 attribution follow-up — the residual is mostly STRUCTURE the local move
cannot reach, not SMC/MCMC/diffuse.]**

**Caveats (both directions).** (i) Addressable **grows with age** (slope +0.039, p=0.005; 0.23 at the
oldest cell) — PLAN C's hoped direction — but even that optimistic edge is below 0.3 and sits where the
oracle gap itself washes out (rev 0.123, gap p=0.051 as §9 signal-loss bites). (ii) The reachability
proxy is **greedy** (correct-ref at TMRCA ≤ the pull TMRCA), so a soft-reweighting build could reach
somewhat more than credited — but E2.5's independent over-sort finding caps that optimism.

**What survives for the paper:** the oracle-gap result (ARG inference is the binding LAI constraint,
~0.1 bal-acc, quantified with proper stats across the interpretable regime) is a clean, publishable
finding. The structured-sampler build is not justified by it.

---

## 9. ATTRIBUTION follow-up (2026-07-18) — the residual is STRUCTURE, not "diffuse"

`experiments/plan_c/e3_attribution.py` (2 cells × 8 seeds; `results/e3_attribution.jsonl`). §8's
"diffuse topology error" was an unjustified label: the SINGER−true gap bundles ≥4 sources — (1)
panmictic-prior STRUCTURE [the build target], (2) SMC-vs-SMC´, (3) non-exact MCMC, (4) too-few-mutation
non-identifiability — and the gate could not separate them. Isolated (1) with a demographic test (at
each fix locus: nearest labelled ref wrong-ancestry AND coalescing **below `T_split`** = demographically
impossible).

| of fix-mass | STRUCTURE (impossible) | deep-pull (allowed/ILS/info) | diffuse (subtree/SMC/MCMC) |
|---|---|---|---|
| moderate age 0.30 | **0.48±0.06** | 0.26 | 0.26 |
| archaic age 2.00  | **0.45±0.07** | 0.41 | 0.15 |

**Structure is the plurality (0.46±0.04; dating-corrected topology ~0.30–0.41), NOT SMC/MCMC/identifi-
ability.** So the PLAN C *premise* was right and the *scope* was wrong: the gate's locally-reachable
`addressable` is only 0.13–0.23, so **structure 0.46 − local-reach 0.18 ≈ 0.28 is structure error with
no local correct target** → needs non-local rethreading a local co-ancestry move can't do. **Verdict
unchanged for the LOCAL build** (reaches ~0.02 bal-acc) **but the right instrument is a non-local /
whole-ARG structured prior** (MASCOT/BASTA over the ARG; SCAR §10) that could target the full
~0.30–0.41 (~0.03–0.04 bal-acc at archaic old admixture). Caveat: below-split test uses SINGER's
*inferred* times (over-counts structure — safe direction). Build-reach true bound [0.13, 0.46]; pin it
by measuring "impossible pull with a correct-ancestry lineage present *anywhere* in the local tree"
(not yet run).
