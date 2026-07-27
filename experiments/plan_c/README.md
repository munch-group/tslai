# PLAN C de-risking experiments (committed gate evidence)

Offline experiments that gate the structured-coalescent ancestry-guided ARG sampler
(`plans/PLAN_C_structured_arg_smc.md`), per `plans/PLAN_C0_prelim_experiments.md` and the process in
`plans/PLAN_C_process.md`. All run on a **clean two-population split, no admixture** (msprime), where the
true ARG has *zero* impossible cross-population coalescences below the split — so any inferred one is an
error, and the metrics have an exact ground truth.

Run any script with the project env, e.g.:
```
pixi run --manifest-path pyproject.toml python experiments/plan_c/e2_surgery.py
```

## Metrics (glossary → `plans/PLAN_C_process.md`)

- **pull rate** — fraction of pure samples whose nearest neighbour in the local tree is the *wrong*
  population (pure topology error; drives ~91 % of mis-painting).
- **co-ancestry** — same-deme probability of two lineages, `Σ_d a_i(d) a_j(d)`; the quantity the sampler
  scales attachment weights by.
- **true floor / reweighting ceiling / over-sort** — see the process-doc glossary.

## Files

| file | gate | what it measures | headline result |
|---|---|---|---|
| `_harness.py` | — | shared: clean-split sim, pull rate, co-ancestry (hard-label + CTMC inside), Fitch parsimony, greedy-SPR surgery with an optional `accept` gate, CI helper. | — |
| `e2_surgery.py` | **E2 / E2.5** | greedy co-ancestry SPR (data-blind) vs likelihood-arrested SPR (accept a regraft only if parsimony/mutation cost does not rise), with CIs; re-measures SINGER / over-sort / true floor. | E2: pull 0.041→0.013 (over-sorts *past* the floor). **E2.5:** arrest helps only partway on sparse data (SINGER 0.046→blind 0.015→arrest 0.018, floor 0.026); dense control (`MU=1.2e-7`) reaches the floor only at low-ILS/deep splits (T=20k arrest 0.015=floor). Greedy is monotone-biased → over-sorts regardless; a reversible full-likelihood sampler is needed. On dense data **SINGER is already at the floor** ⇒ the effect is sparse-data-only. |
| `e1_coancestry.py` | **E1 + E2-reachability** | does co-ancestry discriminate impossible attachments; is a same-deme alternative locally available. | E1: AUC 0.986, 0 % false-flag. Reachability ~100 %. |
| `reweight.py` | reweighting ceiling | weight a SINGER ensemble by `exp(painting log-lik)`; does pull drop toward the floor? | Discriminates (corr −0.58) but ESS≡1 and ceiling-limited (0.042→0.037; best member 0.032 > floor). |
| `link_topology_painting.py` | topology→painting link | LOO-paint pure samples; P(mis-paint \| topology pull) vs not. | 0.91 vs 0.04; SINGER ≈ doubles mis-paint over the true ARG at deep splits. |
| `crosspop.py` | impossible-coalescence rate | span-weighted fraction of A–B pairs with TMRCA < T_split (true = 0). | SINGER 0.08–0.12; POLEGON removes only the dating-fixable minority. |

`e2_surgery.py` is the canonical, refactored harness (uses `_harness.py`) and is re-run with CIs; the
others are the original self-contained gate scripts preserved as evidence. Full narrative + numbers with
CIs live in CLAUDE.md §6.

## Env knobs (e2_surgery.py)

`OUT` (jsonl path), `MU` (mutation rate — `1.2e-8` sparse ≈ 400 sites, `1.2e-7` dense ≈ 4k),
`TS` (SINGER ensemble size), `DEPTHS`, `SEEDS`, `SMOKE=1` (one tiny condition).
