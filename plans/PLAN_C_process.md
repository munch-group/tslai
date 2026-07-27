# PLAN C — process ("the plan for the plan")

> **What this is.** A living, evolving outline of *how* we will produce a correct, buildable plan for
> the structured-coalescent ancestry-guided ARG sampler (`plans/PLAN_C_structured_arg_smc.md`) — a deep
> C++ modification of SINGER — and then build and validate it. It is a **running best stab**, not a
> commitment: **each stage is expected to change as evidence accumulates.** The detailed plan for any
> *next* step must be written only after a **complete re-evaluation of all accumulated results and
> evidence to date** — not derived mechanically from this outline. Near-term stages are specified
> concretely; far-term stages are deliberately left light (over-detailing the far future is wasted —
> it will be rewritten from what we learn).
>
> **Standing commitment (Kasper).** *No resources are spared on planning, execution, or validation.* We
> optimise for getting it right the first time, not for speed or economy. Correctness > cost.
>
> **Gate evidence must be durable.** Every gate result that a build decision leans on must be **committed
> and re-runnable** (harness + artifacts in the repo, not left in `/tmp`), and the load-bearing numbers —
> true floor, reweighting ceiling, over-sort, prototype landing point — **reported with confidence
> intervals** (more seeds), not single-run point values. The prototype go/no-go is "**within CI of the
> true floor**," not "below the ceiling."
>
> **Working policy.** Run experiments to settle questions empirically rather than argue them. Use
> **ultracode / multi-agent workflows wherever they increase reliability, correctness, or security**
> (independent derivations, adversarial review, fan-out reading/search, redundant validation) — but
> **scale and phase** each so it fits inside usage limits (prefer several small, checkpointed workflows
> over one that overruns; a full one-shot adversarial-review workflow has overrun the session limit
> before — phase-split it, and recover interrupted runs from the workflow `journal.jsonl`).

---

## Key — abbreviations & lingo

| Term | Meaning |
|---|---|
| **ARG** | Ancestral recombination graph — the full genealogy with recombination; represented as a **tree sequence** (a sequence of **marginal trees**, one per non-recombining segment). |
| **LAI / painting** | Local ancestry inference — per-position, per-haplotype posterior over source population; tspaint's deliverable. |
| **SMC / SMC′** | Sequentially Markov Coalescent — the along-the-genome Markov approximation of the coalescent-with-recombination that SINGER samples under. |
| **threading / branch-sampling** | SINGER's core MCMC move: (re)sample one lineage's attachment to the partial ARG across the genome via a blockwise HMM (forward-filter/backward-sample). A large, data-guided **near-Gibbs** conditional proposal, *not* a local Metropolis–Hastings move. |
| **near-Gibbs** | A proposal that ≈ the exact conditional posterior, so its MH acceptance ≈ 1 (mixes well). |
| **panmictic** | Single well-mixed population; the (implicit) prior SINGER samples under — no population structure. |
| **structured coalescent** | Coalescent where lineages carry a deme and can only coalesce within a deme; migration moves lineages between demes. The "correct" model when there is population structure. |
| **mugration** | Treating deme/ancestry as a *trait* evolving on a *fixed* genealogy (a CTMC on the tree) — ignores that genealogy and ancestry are jointly distributed. tspaint's painting is a mugration model; its limitation is CLAUDE.md §6. |
| **MASCOT** | Marginal Approximation of the Structured COalescenT (Müller–Rasmussen–Stadler 2018): tracks each lineage's *deme-probability* and sets coalescence rate ∝ the probability two lineages share a deme. Fast; for single trees. **BASTA** — a related structured-coalescent approximation. |
| **co-ancestry (rate)** | For lineages $i,j$: $\sum_d a_i(d)a_j(d)/N_d$, where $a_i(d)$ = P(lineage $i$ in deme $d$). The MASCOT rate; →0 for confidently-opposite lineages. The quantity PLAN C scales SINGER's attachment weights by. |
| **$Q$ / migration rate** | The ancestry-CTMC generator tspaint estimates (M-step). In PLAN C it *is* the structured coalescent's migration rate — one process for both genealogy and ancestry (removes the mugration split). |
| **ILS** | Incomplete lineage sorting — lineages from different demes legitimately coalesce deep in the *ancestral* population (≥ split time). Real; not an error. |
| **pull / pull rate** | A pure-topology error metric: fraction (span-weighted) of samples whose *nearest neighbour* in the local tree is the *wrong* deme. In a clean 2-pop split it drives ~91 % of mis-painting. |
| **mis-paint rate** | Fraction of a pure sample's genome painted the wrong population (leave-one-out). |
| **true floor** | The pull/mis-paint rate of the *true* ARG — the best any inference could achieve (nonzero because of ILS). The target a correct sampler should hit. |
| **reweighting ceiling** | The best pull rate reachable by *importance-weighting* a fixed SINGER ensemble — limited because you can only *pick among* trees SINGER already drew (it never draws a truth-quality one). Measured ~0.032 vs floor 0.027. |
| **ceiling-limited** | An approach whose achievable quality is capped by the proposals it can only re-weight, not improve (e.g. post-hoc reweighting). |
| **over-sorting** | The opposite failure: forcing same-deme coalescence so aggressively that legitimate ILS is removed and the topology becomes *more* deme-sorted than reality (pull *below* the true floor). What data-blind greedy surgery does. |
| **twisted / controlled SMC** | An SMC where the base proposal is multiplied ("twisted") by a potential that pulls it toward a harder target, with importance-weight correction. SINGER's mutation-guided threading is already one; PLAN C adds ancestry as a second twisting channel. |
| **BFFG** | Backward Filtering Forward Guiding (van der Meulen & Schauer): compute backward messages (≈ Felsenstein pruning), then simulate a *guided* forward process tilted by them. The formal route to computing the twisting potential. |
| **inside / outside (LOO) message** | Felsenstein pruning halves: **inside** = deme-probability of a lineage from the samples *below* it; **outside / leave-one-out** = from the *rest* of the tree. PLAN C guides an attachment with the *outside* message of the target branch (so a lineage's own label doesn't score its own attachment). |
| **SPR** | Subtree-prune-and-regraft — the local topology move; used in the greedy-surgery de-risking proxy. |
| **reachability** | Offline test (E2): does a same-deme alternative branch *exist locally* for each impossible coalescence (so local guiding *could* have avoided it)? |
| **self-consistency loop** | The chicken-and-egg of the build: the guide needs the painting of the partial ARG, which grows as threading proceeds; resolved by an EM-style paint↔thread outer loop that also refits $Q$. |
| **POLEGON / SCAR / ARGweaver-D / SINGER / tspaint** | POLEGON: re-dates a fixed topology (no topology change). SCAR: structured coalescent on a *fixed* ARG (no topology change). ARGweaver-D: samples ARGs under the *full* structured coalescent (the exact thing) but is slow and its output is cyclic/unreadable here. SINGER: the fast panmictic SMC engine we modify. tspaint: supplies the painting messages and $Q$. |

---

## Core principle

The build's real risk is not the C++ labour — it is committing that labour to an algorithm that is
subtly wrong (bad acceptance ratio, mis-specified rate, a self-consistency loop that oscillates,
over-sorting). So the strategy is one move: **turn "modify SINGER's C++ and hope" into "port an
already-validated algorithm."** The single highest-leverage artifact is a **pure-Python reference
prototype** — slow, small, but provably correct — written and validated *before any C++*. Every phase
below either de-risks the *inputs* to that prototype or the *port* of it. A plan backed by a working
prototype is far more likely to be right first-time than one backed by reasoning alone.

We already have the two calibration targets the prototype must hit, from the de-risking so far:
it must land **at the true floor** — neither stall at the **reweighting ceiling** (too weak) nor
**over-sort** past the floor like data-blind surgery (too strong).

---

## Phases (each gates the next; re-evaluate fully before detailing the next)

**Phase 0 — Close the scientific gates (finish `PLAN_C0`), and test whether a C++ build is even needed.**
*Concrete / next.*
- **E2.5 — likelihood-arrested surgery (do this FIRST; it can moot the whole build).** E2's greedy SPR
  already *creates* corrected topologies offline in Python — the only thing it lacked was the mutation
  likelihood that stops over-sorting. So repeat E2's SPR but **accept a regraft only if it does not lower
  the mutation log-likelihood beyond a threshold** (soft co-ancestry × data likelihood — the build's
  *defining* mechanism, measured for the first time). Success = pull within CI of the true floor (~0.027),
  *not* the over-sorted 0.013. **Decision node after E2.5:** if likelihood-arrested surgery lands at the
  floor **and** delivers the E3 payoff, then an **offline Python tool may already suffice** → ship a Python
  v1 and **demote the in-SINGER C++ build to a later refinement** (it buys speed/joint-sampling, not the
  core correction). This single experiment tests the load-bearing thesis and the necessity of the most
  expensive lever at once.
- **E3 — LAI payoff (the "worth building at all" gate).** Admixed queries across admixture age, esp. the
  older-admixture regime. Sharpen it: require a band where the true ARG beats SINGER **and** local
  correction recovers most of it **and** the query→reference signal still exists; report **topology-fixable
  vs signal-lost loci separately** (§9's constraint at old admixture is signal-loss, which topology cannot
  fix). Bracket the payoff between the true-ARG upper bound and the E2.5 likelihood-arrested surgery.
  E1/E2 greens are **necessary, not sufficient**.
- **E4** (marginal-rate fidelity — now **gate-adjacent**, not merely design-informing: measure the bias
  *direction/magnitude at the ILS boundary*, since MASCOT-style marginal bias *over*-suppresses cross-deme
  coalescence — the same direction as the over-sort), **E5** (Q identifiability + convergence — see the
  reframe below), **E6** (cost).
- *Ultracode:* run sims as background experiments; a small workflow only where a result needs adversarial
  cross-checking.

**Phase 1 — Nail the math.** *Concrete / next.* Full generative model + target/proposal densities:
structured coalescent **with recombination**, the co-ancestry-rate derivation, the modified threading-HMM
weights, and the MH acceptance **with a detailed-balance argument**. **Correctness requirements (not
optional subtleties):**
- **Time-inhomogeneous rate.** A homogeneous 2-state $Q$ keeps suppressing cross-deme coalescence *above*
  $T_{\text{split}}$ — where it is legitimate ILS and lineages in the single ancestral deme *must*
  coalesce — which structurally removes real ILS and is the **likely mechanism of E2's over-sort to ≈½ the
  floor**. The co-ancestry rate **must be time-inhomogeneous, relaxing to panmictic $1/N_{\text{ANC}}$
  above the split**. (Diagnose in E2.5/E5: is the over-sort concentrated at node times $> T_{\text{split}}$?)
- **Must-fix claims carried over from `PLAN_C` §1/§3/§4** (currently imprecise, flagged there): (a) $a_i$
  from tspaint's pruning up-pass is the **cruder mugration-flavoured marginal, not MASCOT proper** (MASCOT
  adds a coalescent-coupling term) — the *generative* joint model removes mugration, but computing $a_i$
  this way re-imports a marginal approximation; (b) $M \equiv Q$ is valid **only at the fixed point** ($Q$
  is fit on the initially-panmictic-biased ARG); (c) the target conditions only on **reference** labels —
  **query demes are latent**, integrated under $P_{\mathrm{SC}}$ via the soft $a_n$; (d) co-ancestry must
  scale **both** the attachment/emission weight **and** the recombination→re-coalescence **transition
  kernel** (SCAR's SC-with-recombination likelihood is the template) — the impossible coalescences are
  born at re-coalescence, not just emission.
- *Ultracode (high value):* **redundant independent derivations** of the acceptance ratio and the rate +
  **adversarial verification**, required to prove-or-refute the generative/BFFG coincidence, carry $a_e$ as
  a **function of HMM state** through both proposals with the normalizer explicit, and bound the guiding
  discrepancy from a marginal $a_e$. Phase-split to fit limits.

**Phase 2 — Ground it in SINGER's source (EARLY hard gate — run concurrent with Phase 3, not after).**
*Medium detail.* Read the SINGER C++ (`external/SINGER`): enumerate **every BSP/TSP threading variant** the
coalescent rate flows through and which are on the production path; find where the panmictic rate enters
the attachment weight **and the re-coalescence transition**; name the exact $a_e$ object (§4 reuse map:
"branch $e$'s deme-marginal in the partial ARG *excluding* $n$" — verify tspaint's `loo` yields that or
whether a reduced-ARG branch-marginal must be built; keep it distinct from $a_n$'s own-label leakage).
**Kill criterion:** *can $a_e$ be threaded through the BSP state without re-architecting SINGER?* **Cheap
empirical spike (do this, don't just read):** inject a constant rescale of one attachment weight, compile,
run, confirm the output changes. **Named fallback** if the spike fails: fork depth vs an external
re-threading layer.

**Phase 3 — Pure-Python reference prototype (the linchpin).** *Light for now; detailed after Phases 0–2.*
Implement the structured-guided threading in Python (correctness over speed). Beyond "lands at the floor,"
require: **(i) a written one-to-one port map** of each prototype object to the SINGER structure it stands
for (naming the target BSP/TSP variant and marking every approximation — SMC′, binning, per-bin rate —
the prototype will *not* reproduce); **(ii) a panmictic-limit gate** — co-ancestry disabled, the prototype
reproduces panmictic SINGER's pull rate / topology distribution on the same seeds; **(iii) an oracle
contract** on **per-bin attachment-weight vectors** (not just the scalar pull), assert incremental
$a_e$ == full-recompute, and a distributional check on a tiny case vs ARGweaver-D / msprime structured
draws; **(iv) MEASURE** the empirical acceptance rate rather than assume near-Gibbs. The floor gate is
contingent on getting the time-inhomogeneous depth-dependence right.

**Phase 4 — Write & adversarially review the build plan.** *Light for now.* With math verified, source
mapped, algorithm proven, write the C++ plan and run an independent adversarial review of the plan itself.

*Sequencing:* E2.5 → decision node → (E3 ∥ Phase 1 ∥ Phase 2-recon) → **Phase 3 gates Phase 4.** E4→Phase 3
and E5→Phase 3 are hard dependencies. Each phase ends with a full re-evaluation of accumulated evidence
before the next is detailed.

---

## Living status / log (update as we go)

- ✅ **Motivation established** (CLAUDE.md §6): panmictic prior → ~8–15 % impossible cross-pop
  coalescences → ~91 % of mis-painting; POLEGON (re-dating) and post-hoc reweighting cannot fix it.
- ✅ **PLAN C sketched** (`PLAN_C_structured_arg_smc.md`) — MH form + SINGER-embedded form.
- ✅ **PLAN C0 defined** (`PLAN_C0_prelim_experiments.md`) — the de-risking gates.
- ✅ **E1 (co-ancestry discriminates): GREEN** — AUC 0.986, 0 % false-flag.
- ✅ **E2 (reachability + greedy surgery): GREEN with a twist** — reachability ~100 %; surgery pull
  0.041→0.013 (below ceiling *and* floor) ⇒ local moves are powerful (not ceiling-limited) but
  co-ancestry alone **over-sorts** (data-blind) ⇒ the build's defining ingredient is keeping the
  mutation likelihood to arrest over-sorting at the truth.
- ✅ **E2.5 (likelihood-arrested surgery) + decision node: RUN** — arrest is directionally right but the
  *greedy* shortcut over-sorts (monotone bias); reaches the floor only at low-ILS/dense. **Decision: do
  NOT ship the greedy offline tool.** Big reframe: on dense data **SINGER is already at the floor** — the
  topology error is a **sparse/low-information phenomenon**, so the build's value is the sparse/older-
  admixture regime. Harness committed to `experiments/plan_c/` with CIs.
- ⛔ **E3 (LAI payoff): DONE — NO-GO for the build as scoped** (`plans/PLAN_C0_E3_design.md` §8;
  `experiments/plan_c/e3_gate.py`; CLAUDE.md §6). The gate **reversed twice** before resolving: a v1 GO and
  a v2 design were each withdrawn under adversarial review (saturating fixed `Q0`; `mean_ci` z-not-t;
  plain-not-balanced accuracy; and an *unrunnable* arm (c) whose surgery guide needs a static per-sample
  deme that admixed queries lack). A **P0 interpretability map** (true-ARG-only) then showed the
  interpretable window is a diagonal `T_admix ≈ 0.3–0.8 × T_split` — **weak structure + old admixture is
  empty** in a 2-pop pulse, but the thesis survives at **archaic** (Fst 0.71, age 2 Ne). The real gate (5
  window cells × 8 seeds, full protocol, balanced accuracy) found: **oracle gap REAL** (true − single SINGER
  = +0.097 bal-acc, paired p=3.6e-7) **but NOT addressable** by the build's mechanism (locally-repairable
  `pull` share 0.06–0.23, none reaching the pre-registered 0.3 ⇒ build reach ≈ 0.02 bal-acc). Admixed-query
  error is **diffuse** topology error, not the pure-sample `pull` (E1/E2's 91%). **The oracle-gap result
  survives as a clean publishable finding (ARG inference is the binding LAI constraint); the structured
  sampler is not justified by it.**
- ⛔ **Phases 1–4 (build the sampler): not undertaken** — gated on E3, which is NO-GO. Reopen only if a
  soft-reweighting reach estimate (not the greedy proxy) or a different regime materially raises the
  addressable share above the ~0.02 bal-acc the current evidence implies.
- 🔁 **E3 attribution (2026-07-18) REDIRECTS the build** (`e3_attribution.py`; design doc §9; CLAUDE.md §6).
  Correcting the gate's "diffuse" label: **~46 % of the excess mis-paint is genuine STRUCTURE error**
  (demographically-impossible below-split pulls), not SMC/MCMC/identifiability — so the PLAN C *premise* was
  right and the *scope* was wrong. A **local** threading move reaches only the ~0.13–0.23 with a local
  correct target; the ~0.28 remainder is structure needing **non-local** rethreading. **The redirected
  candidate is a whole-ARG structured-coalescent prior** (MASCOT/BASTA over the ARG; SCAR §10), targeting
  the full ~0.30–0.41 (~0.03–0.04 bal-acc at archaic old admixture) — reopen there, not as the local tweak.
- ⛔ **FINAL (2026-07-26): the whole PLAN C build direction is CLOSED on evidence — identifiability floor.**
  The regime hunt (`SWEETSPOT_NOTES.md`) found the local move reach-capped at ~¼ in every regime, then
  located the archaic-like demonstration regime (deep split + short tracts + sparse data: oracle gap
  ~0.13–0.15, majority structure). The pivot to the whole-ARG (non-local) prior was gated on Probe 1
  (`recoverability_probe.py`), which found: **at 98%±3% of SINGER's painting-error loci the true topology
  fits the mutation data NO BETTER than SINGER's** (parsimony tie; 61% with local sites — genuine
  non-discrimination). ⇒ **the archaic oracle gap is an IDENTIFIABILITY floor, not a fixable inference
  error.** No topology-repair method (local surgery, deep surgery, whole-ARG structured prior) recovers a
  topology the ~1-site/tract data does not identify; and a co-ancestry prior over-sorts past the truth
  (E2.5) because the data can't arrest it there. **Nothing further to build here.** The right response to
  the archaic/sparse regime is **marginalising the ARG posterior** (SINGER ensemble merge → calibrated
  uncertainty, §7.4), not a better prior. This sharpens §7.4/§9: "bounded by ARG accuracy" is, in the
  sparse regime, bounded by ARG *identifiability*.
- 🔎 **Adversarial review of this process doc (4-agent workflow, 2026-07): folded in** — added E2.5 +
  "is the C++ build necessary?" decision node; reframed the time-inhomogeneous split from a subtlety to a
  correctness requirement (likely cause of the over-sort); flagged must-fix `PLAN_C` math claims (pruning
  $a_i$ ≠ MASCOT; query demes latent; scale the transition kernel too; $M≡Q$ only at the fixed point);
  made Phase 2 an early gate with a compile-spike + fallback; added Phase-3 port-map / panmictic-limit /
  weight-level-oracle contract; added the commit-evidence-with-CIs rule. Next: commit the E1/E2/E2.5
  harness, re-measure baselines with CIs.

> This log is the source of truth for "where we are." Every new result updates it, and the next detailed
> step is planned from the *whole* log, not from this outline alone.
