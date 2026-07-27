# PLAN C — Ancestry-guided (structured-coalescent) ARG sampling

> **⛔ CLOSED — DO NOT BUILD, local OR whole-ARG (final, 2026-07-26).** The redirection below (to a
> non-local structured prior) was itself killed by **Probe 1 (recoverability)**: at **98% of SINGER's
> painting-error loci the true topology fits the mutation data no better than SINGER's** (parsimony tie) —
> the archaic oracle gap is an **IDENTIFIABILITY floor, not a fixable inference error**, so NO
> topology-repair method (local, deep, or whole-ARG structured prior) can recover a topology the ~1-site/
> tract data does not identify, and a co-ancestry prior over-sorts past the truth (E2.5).
> `experiments/plan_c/{recoverability_probe.py,SWEETSPOT_NOTES.md}`; CLAUDE.md §6; process log
> `PLAN_C_process.md`. The right response to this regime is marginalising the ARG posterior (§7.4), not a
> better prior. **Everything below (both the local sketch and the whole-ARG redirection) is the closed
> reasoning record.** The earlier "reach-cap redirects rather than kills" banner (below) was superseded by
> the identifiability finding.
>
> ---
>
> **⛔ [SUPERSEDED] NOT AUTHORISED as a LOCAL threading tweak — gate E3 returned NO-GO (2026-07-17), but the
> attribution (2026-07-18) REDIRECTS rather than kills the idea.** `plans/PLAN_C0_E3_design.md` §8–§9 +
> CLAUDE.md §6. The oracle gap this targets is **real** (true ARG − single SINGER ≈ +0.10 bal-acc,
> p=3.6e-7) and — contrary to the first write-up — **~46 % of it is genuine panmictic-prior STRUCTURE
> error** (demographically-impossible below-split coalescences), not SMC/MCMC/diffuse. So the *premise*
> holds. **What fails is the LOCAL scope:** only ~0.13–0.23 of the error has a locally-reachable correct
> target, so a co-ancestry-guided *local threading* move (the build sketched below) buys ≈ 0.02 bal-acc —
> the other ~0.28 is structure error whose correct lineage is **not local** and needs non-local
> rethreading this design does not do. **Redirection:** the better instrument is a **non-local / whole-ARG
> structured-coalescent prior** (MASCOT/BASTA over the ARG; SCAR §10), which could target the full
> ~0.30–0.41 topology-structure share (~0.03–0.04 bal-acc at archaic old admixture). The local-threading
> sketch below is preserved as the reasoning record; **reopen as a global-prior design, or** with a
> measured build-reach in [0.13, 0.46] (the "correct lineage present *anywhere* local" number, not yet run).

> Design sketch, not built. It is the principled endpoint of the topology-error investigation in
> CLAUDE.md §6: SINGER's (near-)panmictic prior infers ARG topologies the demography forbids
> (~8–15 % impossible cross-population coalescences), those wrong nestings drive ~91 % of pure-sample
> mis-painting, and neither POLEGON (re-dating a fixed topology) nor post-hoc painting-likelihood
> reweighting can fix it (reweighting is ceiling-limited: it can only pick among trees SINGER already
> drew, and SINGER never draws a truth-quality one — measured, `reweight.py`). The fix is to change
> **which trees get drawn**, by making coalescence in the sampler depend on ancestry. This doc sketches
> that (A) as a textbook MH sampler, then (B) as it must actually be embedded in SINGER, whose proposal
> is **not** standard MH.
>
> **Prerequisite:** run the offline de-risking experiments in `plans/PLAN_C0_prelim_experiments.md`
> **before** planning this build — they gate it (build iff E1 ∧ E2 ∧ E3 are green) and define its
> acceptance baselines.
>
> **⚠ Known imprecisions to fix in Phase 1 (from the `PLAN_C_process.md` review) — this sketch is a first
> stab, not verified math.** (1) §1: computing $a_i$ from tspaint's pruning up-pass is a **cruder
> mugration-flavoured marginal, not MASCOT proper** (MASCOT adds a coalescent-coupling term); the
> *generative* joint model removes mugration, but this way of getting $a_i$ re-imports a marginal
> approximation — drop "exactly" / the bare "removes the mugration approximation". (2) §1 target: condition
> only on **reference** labels; **query demes are latent**, integrated via the soft $a_n$. (3) $M \equiv Q$
> holds **only at the fixed point** ($Q$ is fit on the initially panmictic-biased ARG). (4) §3: co-ancestry
> must scale **both** the attachment/emission weight **and** the recombination→re-coalescence **transition
> kernel** (SCAR's SC-with-recombination likelihood is the template). (5) The co-ancestry rate must be
> **time-inhomogeneous** (relax to panmictic above the split) — a homogeneous 2-state $Q$ over-suppresses
> legitimate ILS above $T_{\text{split}}$ and is the suspected cause of the measured over-sort. (6) §5/§7:
> BASTA is a *marginal* approximation, not the exact reference.

---

## 1. The model (shared by A and B)

**State** $G$ = the ARG (marginal-tree topologies + node times + recombination breakpoints).
**Parameters** $\theta = (N, M)$ — effective size(s) $N$ and the migration-rate matrix $M$ between demes.
**Data** $D$ = genotypes/mutations; $\ell$ = the sample deme labels (reference population memberships).

**Target.**

$$
\pi(G, \theta \mid D, \ell) \;\propto\; P(D \mid G)\, \cdot\, P_{\mathrm{SC}}(G \mid \ell, \theta)\, \cdot\, P(\theta)
$$

$P(D \mid G)$ is the mutation (infinite-/finite-sites) likelihood SINGER already uses. The only change
from panmictic ARG inference is the prior $P_{\mathrm{SC}}$ — the **structured coalescent** in place of
the panmictic coalescent.

**The one idea — coalescence rate depends on ancestry.** Under the panmictic coalescent any two extant
lineages coalesce at rate $1/N$. Under the (marginal / MASCOT-style, Müller–Rasmussen–Stadler 2018)
structured coalescent, each lineage $i$ carries a **deme-probability** $a_i(d, t)$ = P(lineage $i$ is in
deme $d$ at time $t$), and two lineages coalesce at the **co-ancestry (co-occupancy) rate**

$$
\mathrm{rate}(i, j;\, t) \;=\; \sum_d \frac{a_i(d,t)\, a_j(d,t)}{N_d}.
$$

For two demes with $p := P(A)$ this is $p_i p_j + (1-p_i)(1-p_j)$: **maximal when the two lineages share
an ancestry, $\to 0$ when they are confidently opposite.** That zero is exactly the term that would have
forbidden the impossible cross-population coalescences we measured. Recombination is deme-independent
(rate $\rho$, unchanged); migration moves probability mass between demes at rate $M$.

**Where the ancestry probabilities come from — and the reuse.** $a_i(d, t)$ (MASCOT integrates it with a
backward ODE) is, on a fixed tree, exactly **Felsenstein's partial likelihood of the deme character at
that point on lineage $i$, normalised** — i.e. tspaint's **pruning up-pass message** (`tspaint.pruning`,
the E-step object). So the co-ancestry rate is computed from the painting messages tspaint already
produces. And the migration rate $M$ **is tspaint's** $Q$ — the same generator that evolves ancestry
along branches now also governs coalescence. Using one process for both is the point: it removes the §6
*mugration approximation* (genealogy generated under one process, ancestry painted under a different,
inconsistent one) — genealogy and ancestry become a single joint model.

---

## 2. Part A — as a standard Metropolis–Hastings MCMC (reference formulation)

The clean, if inefficient, version — useful as a correctness reference and to see exactly what the
structured prior contributes.

**Moves** (the usual ARG operators): subtree-prune-and-regraft (SPR) on a marginal tree; add / remove a
recombination; perturb a node time. Propose $G \to G'$ with density $q(G' \mid G)$.

**Acceptance.**

$$
\alpha \;=\; \min\!\left(1,\;
\frac{P(D \mid G')}{P(D \mid G)}\;\cdot\;
\frac{P_{\mathrm{SC}}(G' \mid \ell, \theta)}{P_{\mathrm{SC}}(G \mid \ell, \theta)}\;\cdot\;
\frac{q(G \mid G')}{q(G' \mid G)}\right)
$$

Only the **middle factor is new**. $P_{\mathrm{SC}}$ is the structured-coalescent density of the ARG: a
product over events of the per-event rate and the $\exp\!\left(-\int (\text{total rate})\, dt\right)$
no-event gaps, where every **coalescence** contributes $\mathrm{rate}(i,j;t) = \sum_d a_i a_j / N_d$ (§1)
instead of $1/N$. Computing the ratio for a local move touches only the lineages whose co-ancestry the
move changes, and needs their $a_i(d,t)$ — from the pruning pass over $G$ and $G'$.

**$\theta$-updates.** Gibbs/MH on $(N, M)$ given $G$. $M$ is the migration generator; tspaint's
**closed-form M-step** (span-weighted expected dwell times & jump counts, `accumulate.py` / `em.mstep`)
gives it directly — either as $M$'s conditional or as a MH proposal.

**tspaint reuse:** $P(D \mid G)$ = SINGER's mutation likelihood; $a_i$ = pruning up-pass; $M$/$N$ = M-step.

**Why A is the wrong sampler (and this is the whole lesson).** The proposal $q$ is (near-)panmictic — it
proposes cross-ancestry regrafts as readily as within-ancestry ones — while the target now *penalises*
them through $P_{\mathrm{SC}}$. So the structured-prior ratio fires as a **rejection** on exactly the
moves that would improve structure, and the chain crawls. This is the `reweight.py` ceiling wearing MH
clothing: **changing the target without changing the proposal cannot escape the panmictic proposal
distribution.** You must make the *proposal* structured.

---

## 3. Part B — embedding it in SINGER, whose proposal is not standard MH

**What SINGER actually does.** SINGER does not do local SPR + accept/reject. Its engine is a
**blockwise-HMM "branch-sampling" (threading) move** (Deng et al. 2024, Methods): to (re)sample one
lineage $n$, it partitions the genome into bins, builds an HMM whose hidden state at bin $b$ is *which
branch of the partial ARG (for the other $n-1$ samples) lineage $n$ joins there*, with transitions
modelling recombination between bins and emissions the mutation likelihood, and samples the whole
threading by forward-filter/backward-sample. That is a **large, data-guided, near-Gibbs conditional
proposal** — it resamples an entire lineage from (an approximation of) its exact conditional posterior,
with a small MH accept/reject correcting the residual approximation (binning, SMC′). This is *why*
SINGER mixes well: its proposal $\approx$ its target's conditional.

**The key realisation.** The coalescent prior in SINGER **already lives inside the threading HMM** — the
weight of attaching lineage $n$ to candidate branch $e$ at bin $b$ is
$(\text{coalescent attachment rate for } e) \times (\text{mutation emission})$. So the structured
coalescent goes **into the HMM weights, not into an external accept/reject term.** Replace the panmictic
attachment weight with the co-ancestry-scaled one:

$$
w(n \to e,\ \text{bin } b) \;\propto\; \mathrm{coancestry}(n, e)\;\cdot\;(\text{panmictic attachment rate})\;\cdot\;(\text{mutation emission}),
\qquad
\mathrm{coancestry}(n, e) = \sum_d a_n(d)\, a_e(d).
$$

* $a_n(d)$ — the threaded lineage's deme-probability. For a **reference** it is (near) its known label;
  for a **query** it is its painting posterior.
* $a_e(d)$ — candidate branch $e$'s deme-probability computed **from the rest of the partial ARG, not
  counting $n$** — i.e. the **outside / leave-one-out** message. tspaint already computes exactly this
  (`PruneResult.loo`, `output.loo_posterior_table`); using it avoids letting $n$'s own label guide $n$'s
  own attachment.

Forward-filter/backward-sample on this modified HMM then **proposes structure-respecting threadings
directly** — the branch onto which an $A$-lineage recoalesces is drawn with weight $\to 0$ on
confidently-$B$ branches.

**Why this is efficient — the crux.** Write SINGER's threading acceptance for lineage $n$ (proposing a
new threading $\tau'$ against the current $\tau$):

$$
\alpha \;=\; \min\!\left(1,\;
\frac{\pi(\tau' \mid \text{rest}, D)\; q(\tau \mid \text{rest}, D)}
     {\pi(\tau \mid \text{rest}, D)\; q(\tau' \mid \text{rest}, D)}\right).
$$

Panmictic SINGER is fast because $q_{\mathrm{pan}} \approx \pi_{\mathrm{pan}}$ (proposal $\approx$
conditional $\Rightarrow \alpha \approx 1$). If you structure the **target only** ($\pi_{\mathrm{str}}$)
but keep $q_{\mathrm{pan}}$, the mismatch $\pi_{\mathrm{str}} / q_{\mathrm{pan}}$ tanks acceptance —
Part A's failure. Structuring the **proposal** so $q_{\mathrm{str}} \approx \pi_{\mathrm{str}}$ (the
modified HMM *is* the structured conditional, up to the same approximations SINGER already makes)
**restores $\alpha \approx 1$** — and, unlike reweighting, $q_{\mathrm{str}}$ now *draws* truth-quality
topologies, breaking the ceiling. So SINGER's non-standard proposal is not an obstacle: it is the ideal
host, because the structured coalescent belongs precisely where SINGER already puts the coalescent —
inside the threading HMM.

**Self-consistency (the chicken-and-egg).** $a_e$ needs a painting of the partial ARG, which grows as
threading proceeds. Handle it exactly as SINGER already handles the sequential build: maintain the
painting of the partial ARG incrementally (the pruning messages update locally as branches are added),
and refresh $\theta = (N, M) = (\cdot, Q)$ between sweeps with tspaint's M-step — an EM-style outer loop
(thread under current $Q$ $\to$ repaint $\to$ update $Q$ $\to$ re-thread) or a fully joint sampler if
$\theta$ is given a move. Because both the ancestry-probabilities and $Q$ are things tspaint computes,
the "painting" half is reused wholesale; the new C++ is confined to the HMM attachment weights and
carrying $a_e$ through the threading.

**What stays a genuine MH correction.** The marginal (MASCOT) structured coalescent, the binning, and
SMC′ are all approximations, so $q_{\mathrm{str}} \approx$ (not $=$) $\pi_{\mathrm{str}}$; keep SINGER's
accept/reject to absorb the residual, now with $P_{\mathrm{SC}}$ in the target ratio.

---

## 4. Reuse map (what is already in tspaint)

| Needed by the sampler | tspaint component |
|---|---|
| lineage deme-probabilities $a_i(d,t)$ | pruning up-pass messages (`pruning.py`, the E-step) |
| branch deme-probability $a_e$ (excluding the threaded lineage) | outside / LOO message (`PruneResult.loo`, `output.loo_posterior_table`) |
| migration generator $M \equiv Q$ and $N$ estimation | closed-form M-step (`accumulate.py`, `em.mstep`) |
| per-branch CTMC transition $e^{Qt}$ | `branch_stats.py` |
| mutation likelihood $P(D \mid G)$, the HMM threading engine | SINGER (C++) |

The genuinely new code: (i) co-ancestry scaling of SINGER's HMM attachment weights; (ii) carrying/
updating $a_e$ through the incremental threading; (iii) the EM/joint outer loop on $Q$.

---

## 5. Approximations & risks

* **Marginal-SC (MASCOT) lineage-independence.** Treating $a_i$, $a_j$ as independent biases migration
  estimates and is not the exact structured coalescent (BASTA/exact are costlier). It strongly suppresses
  cross-deme coalescence — the dominant error — but expect residual bias. Acceptable for v1; flag it.
* **Self-consistency convergence.** The paint$\leftrightarrow$thread loop must be shown to converge and
  not oscillate; damp $Q$ updates if needed.
* **Own-label leakage.** Must use the **outside/LOO** message for $a_e$ (§3), else a lineage's own label
  guides its own attachment — circular, over-confident.
* **$K > 2$ demes / continuous structure.** The co-ancestry rate is written for $K$ demes already
  (generator-agnostic, per §2.1); admixture graphs / isolation-by-distance are future.
* **It is a C++ build inside SINGER**, not a Python layer — the deepest of the levers considered.

---

## 6. Validation ladder (go/no-go, reuses the existing harness)

1. **Does it cut the pull rate below the reweighting ceiling?** Re-run the clean 2-pop-split,
   no-admixture harness (`link.py` / the §6 experiments): structured-SINGER pull/mis-paint should fall
   from SINGER's (naive $0.042$ / min-member $0.032$) **toward the true-ARG floor ($0.027$)** — i.e. below
   what post-hoc reweighting could reach. That is the decisive first test.
2. **Painting accuracy & calibration** on simulated admixture with known local ancestry (§9), esp. the
   **older-admixture** regime where the query$\leftrightarrow$reference link (not ILS) is the limit — the
   regime POLEGON, reweighting, and panmictic SINGER all left on the table.
3. **Migration-rate recovery** ($Q$/$M$) vs truth; **coalescent-time calibration** (does it also fix the
   §6 branch-length bias for free, making POLEGON redundant on its own output?).
4. **Cost**: threading with the extra co-ancestry factor and the painting refresh — target within a small
   constant of panmictic SINGER (the HMM structure is unchanged; only weights are rescaled).

---

## 7. Prior art / positioning

* **MASCOT** (Müller, Rasmussen & Stadler 2018) — the marginal structured coalescent we borrow, but for
  *single trees* in BEAST2, not ARG-scale. **BASTA** (De Maio et al. 2015) — a different SC approximation.
  This plan is *MASCOT's rate inside an ARG-scale SMC* — not known to exist.
* **ARGweaver-D** (Siepel fork) — samples ARGs under the *full* structured coalescent with migration
  bands, i.e. the exact thing, but its `.smc` output is cyclic/unreadable here and it is slow (CLAUDE.md
  §6, `install.py`). This plan trades exactness (marginal approx) for SINGER's speed + clean tskit output.
* **SCAR** (Guo et al. 2022) — structured coalescent on a **fixed** ARG (parameters + deme locations
  only); cannot change topology, so cannot cut the pull rate (checked, §6). This plan *re-infers* topology.
* **SINGER** (Deng et al. 2024) — the panmictic SMC engine we modify.
* **BFFG / twisted-SMC** (van der Meulen & Schauer; Whiteley & Lee; Naesseth et al.) — the general
  framing: SINGER's HMM threading is already a twisted-SMC kernel guided by mutations; §3 adds the
  ancestry potential as a second guiding channel. The generative (structured-prior) reading of §1–3 and
  the discriminative (guide-toward-painting-likelihood) BFFG reading coincide here — same modified HMM.
* **tspaint** — supplies the painting messages, the LOO/outside message, and the $Q$ M-step the modified
  HMM consumes; this sampler is the ARG-inference front end tspaint has been missing.
