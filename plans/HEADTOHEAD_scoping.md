# Scoping: tspaint vs ARGMix / AncestralPaths (the ARG-native LAI head-to-head)

Purpose: decide whether/how to run the head-to-head against the two ARG-native LAI competitors CLAUDE.md
§10 names as the real threat to the framing. Verdict up front: **a live numerical re-run of either tool
is high-cost-to-blocked, but it does not matter much — because neither competitor is calibrated, so
tspaint's headline axis (calibrated soft posterior) is *uncontested*, and the reviewer-defensible
comparison is to run tspaint on THEIR published benchmark, not to run their code on ours.**

## Verified provenance (resolves the CLAUDE.md `[verify-DOI]` flags)

- **ARGMix** — Shanks, Bonet, Comajoan Cara & Ioannidis (verified order), *"Graph transformer for ancient
  ancestry inference"*, bioRxiv **2026-04-07**, DOI **`10.64898/2026.04.05.714076`** (PMC13082007 /
  PMID 41993422). **The unusual `10.64898/…` prefix is REAL** — bioRxiv migrated to the openRxiv DOI
  prefix; Crossref resolves it. This validates the prefix for *all* the 2026 bioRxiv entries in §10/§13.
  Group is **UCSC** (Ioannidis "AI-sandbox"), not Stanford.
- **AncestralPaths** — Pearson & Durbin (two authors), *"Local Ancestry Inference for Complex Population
  Histories"*, bioRxiv **2023-03-07**, DOI **`10.1101/2023.03.06.529121`** (verified). **Preprint only —
  never published in a journal.** The method was applied at scale in Irving-Pease et al. 2024 (the
  European aDNA "path ancestry" work), which is the "AncestralPaths" ARGMix actually baselines against.

## Per-tool feasibility

| | **ARGMix** | **AncestralPaths** |
|---|---|---|
| Public code | **NONE** (not in AI-sandbox org, not linked, not found) | `AliPearson/AncestralPaths`, **no LICENSE**, unmaintained ~2 yr |
| Pretrained weights | none released | none — full sim→train pipeline required |
| Input | Relate marginal trees (29-node subgraphs) | **Relate `.trees` only** (not tsinfer/generic ts) |
| Output | **accuracy only — no posterior/calibration** | **hard call + uncalibrated top-softmax; calibration never discussed** |
| Task | 4-way ancient-European classes | 6 fixed "path" classes (census@350), not 2-way source posterior |
| Training | supervised PyTorch graph transformer, 500k msprime examples, GPU; per-demography | Keras MLP (trivial), but **legacy TF** (`predict_classes`, `keras.backend.tensorflow_backend` removed ≥TF2.6); per-demography |
| Demography | hardwired ancient-European (Irving-Pease 2024 model) | hardcoded 9-pop European aDNA, census-350, hardcoded leaf-index ranges |
| Their baseline | **AncestralPaths** (accuracy) | **gnomix** (accuracy; GBR 74.7→**91.8**) |
| **Runnability on our sims** | **(c) BLOCKED** — no code, no weights | **(b) multi-day port** — rewrite simulate/train/paint, resurrect legacy TF env, unlicensed |

## The strategic finding

**Neither competitor produces a calibrated posterior, and neither discusses uncertainty** (verified by
verbatim search of both papers/repos). Both are hard-call accuracy classifiers. So:

1. **tspaint's calibration claim is uncontested by the field's ARG-native methods** — this is a fact about
   their *published methods*, established with zero code execution. It is the single strongest, cheapest
   head-to-head result, and it is exactly the differentiation the §10 positioning needs.
2. A live *accuracy* bake-off would compete on **their** turf (supervised deep models trained on matched
   data), which is **not tspaint's claim** — and it costs a multi-day port (AncestralPaths) or is
   impossible (ARGMix). Poor cost/benefit.

## Comparison strategies (cost → value)

1. **Positioning / capability table (cheap; DO IT — the core §10 contribution).** Grounded in verified
   method facts: supervised + per-demography-retrained + Relate-tied (or code-unavailable) + hard-call +
   uncalibrated, vs tspaint's generative, front-end-agnostic, EM-learned, **calibrated**, interpretable
   (explicit Q + credibility) posterior. No code needed.
2. **Triangulate via the shared baseline (cheap; DO IT).** Both papers report **gnomix** (and RFMix/MOSAIC
   context) numbers; gnomix/RFMix/MOSAIC/FLARE are **already wired in `tspaint.benchmark`**. Run them on
   matched sims to place tspaint against the same yardstick the competitors used, then cite their
   published tool-vs-gnomix / ARGMix-vs-AncestralPaths deltas to position indirectly. Legitimate, no
   competitor code.
3. **Reproduce THEIR benchmark, run tspaint on it (medium cost; RECOMMENDED as the reviewer-defensible
   arm).** Their demographies are fully specified in the papers (European aDNA graph, census/split times,
   populations). Simulate it, run tspaint via the **existing `io_relate` front end**, and compare tspaint
   accuracy to their **published** AncestralPaths (91.8 GBR) / ARGMix (94.84 present-day) numbers — AND
   add the **calibration (`validate.reliability_curve`, already exists) they never report.** This gives a
   direct accuracy comparison on their turf **without their code**, and showcases the calibration axis on
   the exact task they defined. Risk: fidelity of reproducing their sim + task (6 path classes vs 2-way);
   scope tspaint to a matched task (e.g. a source-pair subset) or paint their path-classes as K-way.
4. **Full port + retrain AncestralPaths on our demography (high cost, high risk; SKIP unless a reviewer
   explicitly demands a direct re-run).** Rewrite its three hardcoded scripts, stand up a legacy TF env,
   run Relate + train — days of work on an unlicensed, unmaintained codebase, for an accuracy comparison
   that isn't tspaint's claim. ARGMix cannot be ported at all (no code).

## Recommendation

- **For the paper now:** strategies **1 + 2** (both cheap, mostly in hand). The capability table + the
  shared-baseline triangulation cover the §10 head-to-head honestly and cite the competitors' own numbers.
- **Before submission (the reviewer-proofing arm):** strategy **3** — reproduce the European-aDNA benchmark,
  run tspaint via `io_relate`, report accuracy vs their published numbers **plus** calibration they omit.
  This is the arm that converts "we're calibrated, they're not" from a claim into a measured demonstration
  on their own task. Estimated: a few days (build the aDNA sim + Relate pipeline; the tspaint + scoring
  side is existing tooling).
- **Do not** attempt strategy 4 or a live ARGMix run. Re-check ARGMix for a code release in ~3–6 months
  (the Ioannidis group routinely releases code — gnomix, SALAI-Net, pclai — so the absence is likely
  preprint-stage); if it appears with weights, revisit.

## Work items for the recommended path (3)

- [ ] Build the European-aDNA demography sim (from the AncestralPaths/Irving-Pease specs: splits 600/800/1500,
      census@350, the WHG/EHG/CHG/Anatolian sources) in `sim.py` as a preset.
- [ ] VCF → Relate → `io_relate` → tspaint paint (front end exists; verify the label/panel wiring for the
      aDNA populations).
- [ ] Define the matched task (collapse their 6 path-classes to the K-way source set tspaint paints, or
      paint K-way and map).
- [ ] Score: balanced accuracy (vs their published numbers) + **reliability/ECE** (wire `reliability_curve`
      into `benchmark.score`) + switch-density.
- [ ] Also run the already-wired gnomix/RFMix on the same sim for the shared-baseline anchor (strategy 2).
