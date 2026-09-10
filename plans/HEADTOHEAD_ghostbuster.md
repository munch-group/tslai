# Benchmarking plan: tspaint vs GhostBuster

The Phase-0 head-to-head `PLAN_PUBLICATION.md` §2.2 calls decisive ("this single number decides whether a
methods paper exists"). **Verdict: GO — a live, clean head-to-head is feasible**, and most of the
infrastructure already exists. But the research also **contests two of tspaint's claimed novelties**, so
the benchmark's *job* has changed — read §1 before the design.

## 0. Verified provenance (corrects the plan's "Myers & Speidel" shorthand)

- **GhostBuster** = *"Genome-wide genealogies reveal deep admixtures forming modern humans"*, **Loya,
  Hinch, Palamara, Speidel & Myers** (Loya-first, Myers-senior — **not** "Myers & Speidel"), bioRxiv
  **2026-04-17**, DOI **`10.64898/2026.04.17.719197`** (preprint, not peer-reviewed). Palamara's presence =
  the ASMC coalescence-rate lineage.
- **Code: public, GPL-3.0, runnable** — https://github.com/MyersGroup/GhostBuster. Complete tool
  (`ghost_buster.py` EM/HMM driver), pinned deps (`msprime==1.3.0, tskit==0.5.8, numba, scikit-learn`),
  committed working example (`example/relate_chr22.trees`), **and its own scoring scripts**
  (`src/analysis/{calc_ground_truth,visualize_r2}.py` — R²/AUPRC/ECE). `external/tools.ini` `[ghostbuster]`
  already points here; the tspaint runner `benchmark/ghostbuster.py` is already written.
- **Relate-only front end.** README: *"GhostBuster currently only works with Relate-inferred trees"*
  (`--fb`-constructed, thinned to one tree / 10 kb). Consumes tskit `.trees` + rec map + poplabels +
  target sample IDs. Output = per-10 kb-window local-ancestry **posteriors** + per-epoch coalescence-rate
  tables + admixture proportions/dates.

## 1. ★ What the research changed — the benchmark's job has shifted

GhostBuster is a **much closer competitor than ARGMix**, and it dents two CLAUDE.md claims. The benchmark
must be designed around this, not around the old "we're calibrated, they're not" story:

1. **Calibration + uncertainty is NO LONGER uncontested.** GhostBuster ships **ECE calibration curves,
   expected-R² (accuracy without truth), and 1000-block-bootstrap standard errors.** So "calibrated soft
   posterior" is *not* a differentiator against GhostBuster. **tspaint's ONE surviving uncertainty edge is
   ARG-posterior marginalisation** (the SINGER ensemble, §7.4) vs GhostBuster's **single Relate
   point-estimate** genealogy — which their own limitation admits is a bias source: *"admixture dates
   exceeding 2,500 generations … may reflect biases in genealogical inference rather than true admixture."*
   → **Phase C is now the key differentiator, not calibration per se.**
2. **The §3.3 "edge-blocked sufficient statistics appear nowhere" novelty is CHALLENGED.** GhostBuster uses
   a **node-persistence** step (correlation-thresholded node identity across its 10 kb-thinned trees) to
   avoid **double-counting persistent branches** — the *same* autocorrelation concern tspaint's edge
   span-weighting addresses. Different mechanism (correlation-thresholded node identity + coalescence-times
   only, vs `--compress` edge spans + **full Felsenstein pruning**), but the *idea* now exists in a
   published LAI-on-genealogies method. → **Reframe the novelty** as the specific combination *generative
   ancestry-CTMC + Felsenstein pruning over the whole tree + edge-span weighting*, explicitly distinguished
   from GhostBuster's *mixture-of-coalescence-rate-profiles + node-persistence + coalescence-times-only*.
   The **thinning ladder (Phase B)** is what turns this reframe from assertion into a measured claim.

**Net:** the benchmark is no longer "show we're calibrated." It is three questions — (B) does keeping the
**whole topology** beat their coalescence-times-only summary on R²; (C) does **ARG-posterior
marginalisation** beat their single point estimate where their own caveat bites; (A) the headline R²
number on their scenario. If none win, the honest conclusion is GhostBuster dominates the direct methods
comparison and the paper must pivot to the baboon-validation flagship (Framing D), where the edge is *data*.

## 2. The decision & hypothesis (unchanged from §2.2, sharpened)

- **Scenario:** GhostBuster's headline ghost sim — focal = **20% Pop-A (unsampled "ghost") + 80% Pop-B**,
  **only Pop-B given as reference**; admix **10 kya (≈357 gen)**, A/B split **~100 kya (≈3571 gen)**,
  haploid **Ne = 10 000**, **45+45 dip refs, 5 dip focal**, µ=**1.25e-8**, HapMap3 rec map, msprime 1.3.0
  with **recorded migrations** (for truth). They report **R² = 0.59, AUPRC = 0.85.**
- **Metric (theirs, use verbatim):** R² = squared Pearson corr between per-10 kb-window posterior and the
  one-hot true local ancestry, pooled over all bins × samples, **dominant component dropped** (scores the
  minor/ghost ancestry). Their `visualize_r2.py` computes R²/AUPRC/ECE — **use their committed script** for
  apples-to-apples, don't reinvent the definition.
- **Hypothesis:** full-topology Felsenstein pruning over every edge extracts more per-locus ancestry
  signal than a coalescence-times-only summary over 10 kb-thinned trees → tspaint R² ≥ 0.59 on the **same
  Relate ARG**, with finer (per-edge, not per-10 kb) resolution.

## 3. Feasibility — what is built vs needed

| piece | status |
|---|---|
| GhostBuster runner (same-ARG, no front-end confound) | **BUILT** (`benchmark/ghostbuster.py`) — needs GhostBuster installed |
| Provisioning recipe | **BUILT** (`external/tools.ini [ghostbuster]`, `external/envs/GhostBuster/pixi.toml`) → `tspaint benchmark install ghostbuster` |
| Ghost sims | **BUILT** (`sim.simulate_admixture_with_ghost`, `admixture_demography_with_ghost`) — needs the *exact headline params* + `record_migrations=True` for their truth |
| tspaint painter + `detect_ghost` | **BUILT** |
| Relate front end (shared ARG) | **BUILT** (`io_relate`) — GhostBuster needs `--fb` 10 kb-forced Relate trees; verify the Convert flags |
| **R² / AUPRC / ECE scoring** | **USE THEIRS** (`visualize_r2.py`, committed) as authoritative; optionally add `validate.ancestry_r2` matched to it for tspaint's own harness |
| **E[r²]** (accuracy without truth) | **NEEDED** (MOSAIC's; steal — free for a calibrated method) |
| Read the **Supplementary Note** (exact likelihood + node-persistence detail) | **NOT DONE** — do before write-up; it grounds the §3.3 reframe |

## 4. Experimental design (phased)

**Phase 0 — prerequisites (days).**
- `tspaint benchmark install ghostbuster`; confirm it runs on its committed `example/relate_chr22.trees`.
- Reproduce the headline ghost demography (§2) as a `sim.py` preset with `record_migrations=True`;
  generate truth with **their** `calc_ground_truth.py` (10 kb-binned from `ts.migrations()`).
- Build the **shared Relate ARG**: VCF → Relate `--fb` (force build every 10 kb) → tskit (`io_relate`),
  fed identically to GhostBuster and tspaint. Verify tspaint paints Relate `--compress` trees here.
- Get **their** `visualize_r2.py` scoring working (this is the apples-to-apples R²/AUPRC/ECE oracle).

**Phase A — the headline number.** On the SAME Relate ARG, run GhostBuster and tspaint on the 20%-ghost
scenario; add the **"true trees" arm** (both on the true simulated genealogy = the upper bound). Score
R²/AUPRC/ECE with their script, ≥6 seeds. **Target: tspaint R² ≥ 0.59** with equal-or-better calibration
and finer resolution.

**Phase B — the mechanistic hypothesis / thinning ladder (§2.3), the §3.3 test.** Run tspaint at rungs:
(i) full topology + every edge; (ii) thinned to one tree / 10 kb (GhostBuster's genome resolution);
(iii) coalescence-times-only summary (GhostBuster's tree resolution). The R² drop across rungs **isolates
what full-topology span-weighted pruning buys** over their summary. **Favourable → §3.3 is a headline;
flat → §3.3 is machinery** and the paper leans on Phase C / Framing D.

**Phase C — the surviving differentiator: ARG-posterior marginalisation.** Paint tspaint on a **SINGER
ensemble** (posterior over genealogies) vs a single point estimate; report the R²/calibration and the
uncertainty band, focusing on the **old-admixture / >2500-generation regime** where GhostBuster's own
caveat says a single Relate estimate is biased. This is where tspaint can win when Phase A ties — but note
the **identifiability caveat** (`SWEETSPOT_NOTES.md`): in the very sparse regime the marginalisation
expresses uncertainty rather than recovering accuracy, so frame it as *calibrated honesty*, not higher R².

**Phase D — breadth (later, if A–C justify a paper).** The 72-setting admix-time × divergence-time grid
(AUPRC, their design); the four-way (each source 25%) and the 5% Denisovan-in-Papuan scenarios vs **HMMIX**
(Skov), their actual baselines. Establishes robustness and the archaic application.

## 5. Decision gate

- **Methods paper exists (Framing A)** iff Phase A: tspaint R² ≥ 0.59 on the shared ARG **and** Phase B:
  full topology materially beats the thinned/coalescence-times rungs (§3.3 real).
- **Machinery, not headline** if R² ties but Phase C (ensemble) or resolution gives a real, honest edge →
  lead on uncertainty propagation (Framing B/D), §3.3 demoted to method detail.
- **Pivot to the baboon flagship (Framing D)** if A–C all tie/lose — GhostBuster dominates the direct
  methods contest, and tspaint's edge must come from *validation on ground truth (baboons)*, not the
  method. This is the honest fallback the publication plan already recommends.

## 6. Risks & unknowns

- **Relate-front-end coupling.** The clean same-ARG comparison is **Relate-only**; feeding tspaint's
  SINGER/true-ARG *into GhostBuster* needs adapting its Relate-specific tree handling. Resolution: do the
  head-to-head on the shared Relate ARG (Phases A/B); run the SINGER-ensemble arm (Phase C) as a
  **tspaint-only** differentiator scored on the same truth, not as a GhostBuster input.
- **Supplementary Note unread** — the exact likelihood + node-persistence mechanism; read before claiming
  the §3.3 distinction in print (the reframe in §1.2 depends on it).
- **Component→reference mapping** on the ghost scenario: verify a GhostBuster component that matches **no**
  reference is correctly read as the ghost (the runner maps by fitted rates; check on this sim).
- **R² convention** (dominant component dropped) — must be identical for both arms; guaranteed by using
  their script.
- **Positioning risk is real regardless of the numbers:** the two contested claims (§1) must be corrected
  in `PLAN_PUBLICATION.md` / CLAUDE.md §10 *whatever* the benchmark shows.

## 7. Concrete work items

- [ ] Install + smoke-test GhostBuster on its example (`tspaint benchmark install ghostbuster`).
- [ ] Read the GhostBuster Supplementary Note (likelihood, node-persistence, Rst-if-any).
- [ ] `sim.py` preset for the exact headline ghost demography (`record_migrations=True`).
- [ ] Shared Relate `--fb` ARG pipeline; verify both tools consume it.
- [ ] Wire **their** `calc_ground_truth.py` + `visualize_r2.py` into `benchmark/score` (or a thin adapter);
      add `validate.ancestry_r2` + `E[r²]` matched to their definition.
- [ ] Phase A run (≥6 seeds) + "true trees" upper-bound arm.
- [ ] Phase B thinning ladder.
- [ ] Phase C SINGER-ensemble arm on the old-admixture regime.
- [ ] Correct the two contested claims in `PLAN_PUBLICATION.md` (calibration no longer uncontested; §3.3
      reframe) and CLAUDE.md §10 (add GhostBuster as the primary ARG-native prior-art threat).
