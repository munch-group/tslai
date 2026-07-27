# CLAUDE.md — Tree-Sequence Local Ancestry Inference (working name: `tspaint`)

> Project memory for Claude Code. This file is the authoritative spec. Read it
> fully before writing code. It encodes design decisions, the math, the
> tree-sequence accounting that prevents silent bugs, the open validation
> questions, and a deferred alternative (loopy BP / EP) with criteria for when
> it becomes necessary.

---

## 0. One-paragraph summary

We infer **local ancestry** along individual haplotypes from an inferred
**tree sequence** (e.g. Relate → tskit, or tsinfer). Ancestry is modelled as a
discrete character (2 populations for v1, K-way later) evolving up the branches
of each marginal tree under a continuous-time Markov chain (CTMC) with generator
**Q** ("mugration" / discrete phylogeography). Reference haplotypes provide tip
labels through a **soft** noise model whose per-tip credibility `w_i` is
learned, so admixed references stop anchoring. We fit **(Q, root frequencies,
{w_i})** by **EM**: the E-step is Felsenstein pruning (exact, per marginal tree,
per root); the M-step is closed-form CTMC MLE from expected dwell times and jump
counts. Sufficient statistics are accumulated **per tree-sequence edge,
span-weighted**, so a clade persisting across many trees is counted **once** —
this both removes double-counting and is the channel through which genome-scale
autocorrelation enters. Output: for every haplotype, at every position, a
calibrated posterior `P(ancestry = A)` — soft, not a hard call. The same
machinery, run on reference tips, is a **leave-one-out introgression/mislabel
detector**.

The novelty is the **synthesis** (generative ancestry-CTMC on an inferred tree
sequence + EM-learned Q and per-tip credibility + edge-blocked span-weighted
sufficient statistics → calibrated soft local ancestry). Components individually
exist; this combination, for LAI, appears unoccupied (see §10).

---

## 1. Why this is not the obvious thing

- **Not global ancestry.** A haplotype is a tip in *every* marginal tree. If we
  kept one color per individual and pooled across trees, we'd converge to a
  global ancestry proportion. Local ancestry requires the latent state to be
  **per-tip-per-tree** (equivalently per-edge), free to vary along the genome.
- **Two Markov structures, both modelled.**
  - *Vertical* (up a tree): the ancestry CTMC with generator Q. Felsenstein
    pruning. Estimates the **ancestral-migration timescale**.
  - *Horizontal* (along the genome): ancestry tracts. **Carried by edge span**,
    not by a separate switch-rate parameter ρ. A lineage's ancestry can only
    change where its genealogical context changes — i.e. at recombination
    breakpoints where edges begin/end. Between breakpoints the context is
    identical, so there is nothing to switch against. This removes ρ as a free
    nuisance parameter; the recombination structure Relate/tsinfer already
    inferred supplies it.
- **Decomposition of state change (decided):** recombination (horizontal,
  topology change) vs. ancestral migration (vertical, Q). The edge
  representation separates them cleanly. Q therefore estimates *only* the
  ancestral-migration timescale; tract switching is handled entirely by topology.
  This is a more specific and more falsifiable model than a generic ρ-HMM.

---

## 2. Model

### 2.1 State space and generator
Ancestry state `s ∈ {A, B}` for v1 (generalize to `{1..K}`). CTMC generator on
each branch:

```
Q = [ -q_AB    q_AB  ]
    [  q_BA   -q_BA  ]
```

Transition over a branch of length `t`: `P(t) = expm(Q * t)`.
Root state drawn from root frequencies `π = (π_A, π_B)`.

For K states, `Q` is a `K×K` rate matrix (rows sum to 0); everything below
generalizes by swapping the generator — keep the code generator-agnostic.

### 2.2 Tip emission (soft clamping + learned credibility)
Each tip `i` has a sampled label `ℓ_i ∈ {A, B}` (queries: none / flat). Instead
of a one-hot clamp, the tip's Felsenstein likelihood vector is a noise model
parameterized by credibility `w_i ∈ [0,1]`:

```
emission_i(s) = w_i * 1[s == ℓ_i] + (1 - w_i) * π(s)      # labelled tips
emission_i(s) = π(s)                                       # query tips (flat/root-freq)
```

- `w_i = 1` ⇒ hard clamp. `w_i → 0` ⇒ tip is effectively re-inferred from the
  rest of the tree (like a query). Learned per tip (§4.3).
- **Anchor set:** keep a trusted subset with `w_i ≡ 1` (most-confidently
  unadmixed references). Put a `Beta(α, β)` prior with mass near 1 on the rest
  so labels are believed *unless the genealogy insists otherwise*. **Do not let
  the entire panel go soft simultaneously** — that reintroduces unsupervised
  degeneracy (label switching, Q/ w_i trade-off, collapse). See §6.

### 2.3 Full-introgression-mapping decision (committed)
Reference and query haplotypes are the **same kind of object**: every tip at
every tree has a latent ancestry state and yields a posterior. The only
difference is the strength of the Beta prior on label-emission. Consequence: a
reference's own posterior will dissent from its label over a genuinely foreign
tract — that *is* the introgression map, same machinery, no extra code path.

### 2.4 What the deliverable is
For each tip (haplotype) in each marginal tree (equivalently each tip-edge span),
the **down-pass posterior** `P(s = A | tree, params)`. Spatially smoothed because
the tree topology (shared across the span) and the edge-blocked accounting carry
autocorrelation. When the local tree cannot discriminate (query coalesces with
both source clades at similar depth), the posterior relaxes toward `π` / 50–50
rather than making a confident wrong call — this is emergent, not bolted on.

---

## 3. Inference: structured / blocked EM (the v1 method)

We do **exact pruning per marginal tree** for the E-step, but **accumulate
sufficient statistics per edge, span-weighted**. This captures the
double-counting fix and most of the autocorrelation benefit while keeping each
E-step exact. (The deferred tighter alternative — loopy BP/EP over the full ARG
coupling graph — is §7.)

### 3.1 E-step: Felsenstein pruning (per tree, per root)
Up-pass (post-order, tips→root) computes partial likelihoods `L_u(s)`:

```
L_u(s) = Π_{c ∈ children(u)} [ Σ_{s'} P(t_{u→c})[s, s'] * L_c(s') ]
```

- Tips: `L_u(s) = emission_u(s)` (§2.2).
- **Arbitrary arity (polytomies) handled natively** — product over *all*
  children. Traverse children via `left_child` / `right_sib` (quintuply-linked
  encoding); do **not** assume binarity.
Down-pass computes posterior marginals `γ_u(s) ∝ L_u(s) * M_{parent→u}(s)` and
joint parent-child posteriors `ξ_{(p,c)}(s_p, s_c)` (the K×K expected-transition
object per branch). Standard two-pass message passing.

### 3.2 Per-branch expected sufficient statistics (the CTMC reward / Phasic object)
For a branch of length `t` under `Q`, conditioned on the endpoint-pair posterior
`ξ`, we need **expected dwell time per state** and **expected jump counts per
ordered pair**. These are reward-accumulated CTMC functionals computed via the
**Van Loan block-triangular matrix exponential**:

Expected time spent in state `m` along the branch, integrated against the CTMC,
uses

```
expm( [ Q    E_m ] * t ) = [ P(t)   ∫_0^t P(τ) E_m P(t-τ) dτ ]
     ( [ 0    Q   ]       )   [ 0      P(t)                    ]
```

where `E_m` is the indicator matrix for the reward (for dwell time in state `m`,
`E_m = e_m e_m^T`; for the number of `m→n` jumps, `E = q_{mn} e_m e_n^T`). The
top-right block gives the integral needed to form the expected reward conditioned
on the branch endpoints. For 2 states these are closed-form scalars; **implement
via the block-exponential anyway** so K-way is a generator swap, not a rewrite.

```python
# branch_stats.py  (sketch — verify numerics, especially small/large t)
import numpy as np
from scipy.linalg import expm

def branch_expected_stats(Q, t, xi):
    """
    Q   : (K,K) generator
    t   : branch length (>0; skip root branches, see §3.4)
    xi  : (K,K) posterior over (parent_state s_p, child_state s_c) for this branch,
          normalized to sum to 1 (this branch's contribution weight is applied
          separately as span weight in the accumulator).
    Returns:
      dwell : (K,) expected time in each state along the branch,
              conditioned on endpoint posterior xi
      jumps : (K,K) expected number of m->n transitions, conditioned on xi
    """
    K = Q.shape[0]
    P = expm(Q * t)                       # (K,K) endpoint transition probs
    # Guard against zero entries when conditioning:
    Psafe = np.where(P > 0, P, 1e-300)

    dwell = np.zeros(K)
    for m in range(K):
        Em = np.zeros((K, K)); Em[m, m] = 1.0
        block = np.zeros((2*K, 2*K))
        block[:K, :K] = Q; block[K:, K:] = Q; block[:K, K:] = Em
        top_right = expm(block * t)[:K, K:]     # ∫_0^t P(τ) Em P(t-τ) dτ
        # E[time in m | start=s_p, end=s_c] = top_right[s_p, s_c] / P[s_p, s_c]
        cond = top_right / Psafe
        dwell[m] = np.sum(xi * cond)

    jumps = np.zeros((K, K))
    for m in range(K):
        for n in range(K):
            if m == n or Q[m, n] == 0:
                continue
            Emn = np.zeros((K, K)); Emn[m, n] = Q[m, n]
            block = np.zeros((2*K, 2*K))
            block[:K, :K] = Q; block[K:, K:] = Q; block[:K, K:] = Emn
            top_right = expm(block * t)[:K, K:]
            cond = top_right / Psafe
            jumps[m, n] = np.sum(xi * cond)
    return dwell, jumps
```

> NOTE: This is the natural home for **Phasic**. The per-branch expected
> occupation times and jump counts of a finite-state CTMC are exactly the
> reward-accumulated phase-type / Van Loan objects Phasic computes. Replace the
> `expm`-block calls with Phasic's machinery once the interface is settled.
> Keep `branch_expected_stats` as the seam.
>
> **[REFACTORED — the seam is exactly one function; caching now lives behind it].** Drop-in
> sandbox + harness: `examples/phasic_seam.py` (+ `tests/test_phasic_dropin.py`).
>
> `branch_expected_stats(Q, t, xi) -> (dwell, jumps)` is the **whole** seam: `accumulate.py`
> calls exactly this, once per edge, and a Phasic backend replaces exactly this. Everything
> underneath — the Van Loan `expm`, the `/P` conditioning, the memo on `(Q, t)` — is a private
> implementation detail (`_branch_kernel`, `_branch_kernel_cached`), so **a replacement is free
> to cache however it likes**: on `Q` rather than `t`, batched across branches, or not at all.
>
> This *restores* the §12 invariant. An earlier version had split the caching out into public
> `branch_kernel` + `stats_from_kernel`, which `accumulate.py` called directly — so the
> *documented* seam was dead code in the E-step, and the API prejudged a caching strategy. Both
> are now gone from the public surface (no external callers existed). The refactor is
> **bit-identical** on the sufficient statistics (verified by exact equality, not `allclose`)
> and costs **+0.8% on the seam calls** (~1.66 µs/edge for the cache key), i.e. ~0.1% of the
> E-step.
>
> **The caching was never worth much anyway.** Node times are near-continuous, so branch lengths
> are nearly all distinct: on a 4 Mb sim, **4313 edges carry 3369 distinct lengths** (~1.3
> edges/length), so memoising on `t` saves ~22% of the `expm` calls — not a factor of anything.
> (A 5e5 bp toy sim misleadingly suggests ~4×.)
>
> `vanloan_integral(Q, t, E)` stays public but is **not** part of this seam: only
> `dating/estep.py` calls it, for the raw **un-normalised** integral per time cell under a
> time-inhomogeneous generator. A separate consumer, a separate job.
>
> **[MEASURED — the motivation is throughput, NOT numerics; see §8.7].** The `expm` reference
> is machine-exact everywhere tspaint operates; there is no precision win available here, and
> a spectral/cancellation-based backend is *worse* precisely in tspaint's own regime.
>
> **The harness's `xi` battery is exhaustive by construction.** Any implementation ultimately
> forms `E[reward | s_p, s_c]` — a `K×K` matrix per reward — and contracts it with `xi`. Setting
> `xi` to the one-hot at `(i, j)` reads back exactly that matrix's `(i, j)` entry, so the `K²`
> one-hot `xi`s probe every internal entry individually: **comparing `(dwell, jumps)` is as
> sensitive as comparing internal kernels, without the seam having to expose one.** Mutation-
> tested — it catches a spectral backend, a `/P` omission, a transposed `xi`, an
> endpoint-marginalised (phase-type-shaped) reward, a mis-applied span weight, and a raise on
> `t ≤ 0`.

#### 3.2.1 `ξ/P` is rank-1 — and what follows [MEASURED; one consequence DEFERRED]

**The structural fact.** Felsenstein builds `ξ[i,j] ∝ α_i · P[i,j] · β_j` (parent outside-message,
transition, child inside-message), so in `W := ξ/P` **the `P` cancels exactly**:

```
W = (α ⊗ β) / (αᵀPβ)        # an outer product of the two messages; no 1/P anywhere
```

Verified to machine precision on 441 real E-step edges (σ₂/σ₁ ≤ 2.4e-16; `max|W|` = 8.97, i.e.
bounded). **The seam's reward is never an arbitrary matrix — it is rank-1.** This is a property of
the *inputs*, so it holds for any backend, and it is what makes both items below work.

**Consequence 1 — the whole seam is ONE Van Loan integral, not K² [DEFERRED — trigger: K > 2].**

```python
G = vanloan_integral(Q.T, t, ξ/P)      # ONE block-expm, general (rank-1) reward
dwell = diag(G);  jumps = Q * G        # diagonal / off-diagonal, scaled by the rate
```

Verified exact. Needs **no cache at all** (the reward depends on `ξ`). **Not adopted:** the *seam*
is 2.5× faster at K=2, but **pruning is 78% of the E-step**, so end-to-end it is only **+12%** —
not worth narrowing the contract. **The case reopens at K-way (§2.1)**, because it turns K²
block-`expm`s into 1: measured per-edge seam speedup **2.5× (K=2), 5.1× (K=3), 11.7× (K=4), 19.8×
(K=6)**. Contract caveat: it folds `1/P` into the reward, so it is exact only for `ξ` that pruning
can emit (machine-precise, 2e-14); on a synthetic `ξ` placing mass where `P` is tiny, `max|W| → 1e8`
and it degrades to ~3e-10. Harness has the reachable "message family" rows to validate it
(`examples/phasic_seam.py::xi_variants`).

**Consequence 2 — why Phasic cannot be dropped in as it stands.** `xi/P` rank-1 means the seam is a
forward–backward convolution `G = ∫ f(τ)g(t−τ)ᵀdτ`, `f = e^{Qᵀτ}α`, `g = e^{Qs}β` — exactly a graph
algorithm's shape, with `α` the initial vector and `β` a **terminal weighting**. But Phasic's
`accumulated_visiting_time(t) = α ∫₀ᵗ e^{Ss} ds` is *exactly* `α @ vanloan_integral(Q,t,E) @ ones`
(verified) — it **hardwires `β = ones`**, i.e. marginalises the child endpoint away, which is the one
thing Felsenstein forbids. Its rewards are also diagonal `△(r)`, but jump rewards are off-diagonal
`q_mn·e_m e_nᵀ`, and endpoint-*conditioned* jumps are **not** `q_mn ×` endpoint-conditioned dwell.
The natural fix — hand it the two-copy graph (2K vertices; crossing `(1,m)→(2,n)` at rate `E[m,n]`,
IPV `(α,0)`, read-out `(0,β)`) — **is provably not a CTMC**: crossing edges are rates so `E ≥ 0`, but
Van Loan needs copy 1 to keep generator `Q` exactly, i.e. `E@1 = 0`; together these force `E = 0`.
Building it anyway (auto-derived diagonal) gives **54.8% error**. A genuine-CTMC workaround exists
(scale the crossing by `ε`, divide back out; error ∝ `ε·t`, corr 0.999) but it is a finite
difference — machine precision unreachable, which `expm` gives for free. **The ask to Phasic, if
ever revisited: return `∫₀ᵗ e^{Qᵀτ}(αβᵀ)e^{Qᵀ(t−τ)}dτ` as a K×K matrix — not pre-contracted with
`α` on the left or `ones` on the right.**

### 3.3 The blocking: accumulate per edge, span-weighted (THE correctness core)
A tree-sequence **edge** is `(left, right, parent, child)` over half-open
`[left, right)`. A clade persisting across many marginal trees is **one set of
edges with wide span**, not repeated rows (given `--compress`, see §5/§8). Drive
the loop with `edge_diffs()`:

```python
# accumulate.py  (sketch)
# Sufficient-statistic accumulators (pooled over the whole genome):
#   S_dwell  : (K,) total expected dwell per state (span-weighted)
#   S_jumps  : (K,K) total expected jumps per pair (span-weighted)
#   S_root   : (K,) total expected root-state mass (per root, per span)
#   S_cred[i]: per-tip expected (agree, disagree) counts for Beta update

for (interval, edges_out, edges_in), tree in zip(ts.edge_diffs(), ts.trees()):
    left, right = interval
    span = right - left

    # Maintain an incremental forest. For each ROOT in tree.roots:
    #   run up-pass + down-pass pruning (handles polytomies via sib pointers),
    #   tip messages = emission_i (refs) or flat/root-freq (queries).
    # This yields, per branch active on this interval, the endpoint posterior xi,
    # and per tip the marginal gamma.

    # Bank an edge's contribution ONCE, when it enters (edges_in), weighted by
    # the edge's own span. While it persists, do nothing. (Blocked approx: hold
    # the child's pruning MESSAGE as of entry; see §3.5 for the controlled error.)
    for e in edges_in:
        if tree.parent(e.child) == tskit.NULL:      # root branch -> skip dwell/jumps
            continue                                  # (root handled via S_root)
        t = node_time[e.parent] - node_time[e.child]  # branch length (> 0; see §2 polytomy note)
        xi = endpoint_posterior(e.parent, e.child)    # (K,K), from down-pass
        w_edge = (e.right - e.left)                    # span weight
        dwell, jumps = branch_expected_stats(Q, t, xi)
        S_dwell += w_edge * dwell
        S_jumps += w_edge * jumps
        # credibility evidence for the CHILD tip if it is a labelled sample:
        if is_sample[e.child] and e.child in soft_refs:
            g = tip_marginal(e.child)                  # (K,)
            agree    = g[label[e.child]]
            disagree = 1.0 - agree
            S_cred[e.child][0] += w_edge * agree
            S_cred[e.child][1] += w_edge * disagree

    # Root-state mass for this interval's roots:
    for r in tree.roots:
        S_root += span * root_marginal(r)             # (K,)
```

Why this is exact for the double-counting fix: the edge-table invariant is that
**"the set of intervals on which each node is a child must be disjoint."** So
summing a child-edge's contribution weighted by `(right - left)` partitions the
genome without overlap and cannot double-count that child's branch.

### 3.4 M-step (closed form, O(#edges))
```
q_mn  = S_jumps[m, n] / S_dwell[m]        for m != n   (then set q_mm = -Σ_n q_mn)
π     = S_root / sum(S_root)
w_i   = (α - 1 + S_cred[i].agree) / (α + β - 2 + S_cred[i].agree + S_cred[i].disagree)
        # MAP under Beta(α, β); use posterior mean if preferred
```
All are sums over per-edge accumulators ⇒ M-step is `O(#edges)`, not
`O(#trees × #nodes)`.

### 3.5 What "blocked" approximates (be honest in the paper)
The horizontal Markov structure is **not dropped** — it is encoded *in the
blocking*: holding an edge's contribution constant over its span and keying by
edge asserts the lineage's ancestry state is constant while its genealogical
context (the edge) persists, i.e. the near-identity horizontal coupling, enforced
structurally rather than by BP messages. What is approximated: when a **node
persists but its parent edge is swapped** at a breakpoint, the node-state
posterior can be slightly inconsistent across the breakpoint (uncertainty does
not propagate through that swap). This residual **breakpoint flicker** is the
quantity to measure (§7.3). If small, blocked EM was the right call and loopy BP
is unnecessary.

---

## 4. Edge cases the tskit data model forces (do not skip)

These come straight from the tskit data model and will silently corrupt
sufficient statistics if traversed naively.

1. **Multiple roots / forests.** A marginal tree can have several roots
   (unlinked topologies jointly describing the samples). **Run pruning per root**
   (`for r in tree.roots`), each with its own `π` prior. There may be no single
   root.
2. **Isolated samples = "no information," not "uncertain."** A tip with no parent
   and no children over an interval is a root unto itself; the tree says nothing
   about its ancestry there. Its posterior must fall back to the prior, and the
   output must **tag this span as missing-info, distinct from 50–50 uncertain.**
   Conflating them is a real interpretive error for introgression mapping.
3. **Span accounting must cover the whole sequence per sample.** If you only
   accumulate over `Tree.nodes()`-reachable edges, isolated stretches contribute
   nothing to Q (correct) but must still emit prior-fallback output (else gaps
   look like missing output, not missing data).
4. **Virtual root is bookkeeping.** Its children are the real roots; its time is
   +∞; real roots have parent `tskit.NULL (-1)`, **not** the virtual root. Never
   let Q act on an edge to the virtual root (there are none). `tree.virtual_root`
   is a convenient root enumerator but has no node-table row — accessing its
   attributes throws.
5. **Root branch length is defined as 0** in tskit (definitional, traversal
   artifact). **Skip root branches** for dwell/jump accumulation; handle root
   state purely via `π` (`S_root`). See §3.3.
6. **Polytomies are real and first-class.** Internal nodes with >2 children
   exist. `time[parent] > time[child]` is strictly required, so you will never
   see a literally-zero branch in a valid tree sequence — a polytomy is many
   children at strictly positive lengths, not a zero-time knot. `expm(Q*t)` is
   always well-defined. Soft polytomies are integrated under
   conditional-independence-of-children-given-parent (ordinary product pruning
   with each child's own `t`). The only requirement is sib-pointer traversal.

---

## 5. Input pipeline: Relate → tskit (load-bearing flag)

**Convert with `--compress`. This is not optional.**

```bash
# Relate inferred trees -> tskit, unifying persistent clades.
relate_lib/bin/Convert --mode ConvertToTreeSequence \
    --compress \
    --anc example.anc.gz \
    --mut example.mut.gz \
    -o example
```

- `--compress` (added by Nathaniel S. Pope) assigns the **same age to nodes with
  identical descendant sets across adjacent trees**, unifying a persistent
  subclade into a single long-span set of edges. **This is what makes a subclade
  one node ID across trees**, which is the invariant the edge-blocking and the
  horizontal coupling depend on.
- **Without `--compress`**, Relate's conversion can mint fresh node IDs per local
  tree even for unchanged descendant sets ⇒ short churning edges ⇒ you keep the
  double-counting fix but **lose almost all autocorrelation benefit** (method
  still correct, just no better than per-tree pruning). Don't.
- **Caveat (source-confirmed in `relate_lib`, §8.1):** `--compress` unifies on
  *identical descendant set* — **exact sorted-leaf-set equality, no threshold**
  (`tree_sequence.hpp::FindIdenticalNodes`) — provably **stricter** than Relate's
  own "equivalent branch" notion (Pearson correlation ≥ 0.9, `anc.cpp::Branch‑
  Association`; Relate Supp. §4.1). A clade that persists but gains/loses one tip at
  a breakpoint is **split** into separate node IDs — autocorrelation capture is
  therefore slightly **conservative** (safe direction: never falsely merges
  distinct lineages, but under-links near-equivalent clades). Matters only if
  breakpoint flicker is high.
- **Refinement 1 — the global root is *not* one persistent node.** `--compress`
  deliberately re-IDs the root whenever either of its children changes (avoiding a
  forced genome-wide constant TMRCA), so the top node churns even though its
  descendant set is invariant. Benign — we skip root branches (§3.4, §4.5) — but do
  not expect the global root to be a single long-span node.
- **Refinement 2 — `--compress` reconciles node ages.** Each merged node ID gets a
  **span-weighted-average age**, then a monotonicity constraint (least-squares,
  `--tolerance` 1e-3, `--iterations` 500). Compressed branch lengths are thus *not*
  any single marginal tree's lengths but a smoothed reconciliation — an extra
  calibration layer **on top of** Relate's panmictic-prior branch lengths, which
  compounds the §6 time-calibration concern (the order-only/ranked ablation hedges
  it).

`tsinfer`/`tsdate` tree sequences have native cross-tree node-ID stability by
construction and are an alternative (or even preferable) front end; the method is
front-end agnostic as long as the persistence invariant holds.

### 5.1 First diagnostic, BEFORE any inference code
Put this in `notebooks/00_persistence_check.ipynb`. It tests whether the central
premise is delivered by the input:

```python
import tskit, numpy as np
from collections import Counter

ts = tskit.load("example.trees")

# (a) edge span distribution
spans = ts.tables.edges.right - ts.tables.edges.left
print("edge span: median", np.median(spans), "max", spans.max())

# (b) how many distinct trees each internal node survives  <-- THE key histogram
node_tree_count = Counter()
for (_interval, eout, ein), tree in zip(ts.edge_diffs(), ts.trees()):
    for u in tree.nodes():
        if not tree.is_sample(u):
            node_tree_count[u] += 1
counts = np.array(list(node_tree_count.values()))
print("internal-node persistence across trees: median", np.median(counts),
      "max", counts.max(), "frac==1", np.mean(counts == 1))
```
- If `frac==1` is near 1 (persistence spiked at a single tree), `--compress`
  didn't take / something upstream is wrong — **the method's premise is not met.**
- If there is real mass above 1, horizontal coupling is getting signal. Proceed.

---

## 6. Identifiability and stability (the collapse modes)

Once labels can move, the model can explain disagreement three ways — lower
`w_i` (this haplotype is admixed), inflate Q (everyone switches fast), or relabel
a whole clade. With a hard-clamped core these are pinned; fully soft they trade
off. Guards:

- **Keep a trusted anchor set** with `w_i ≡ 1`. Only the rest float.
- **Informative `Beta(α, β)` prior near 1** on soft refs: labels believed unless
  the genealogy insists otherwise.
- **Never let the whole panel go soft simultaneously** (label switching, unstable
  Q).
- **[MEASURED — softening slightly-impure references]** For references carrying a known
  minority of foreign tracts, **un-clamp them** (soft `w` + strong `Beta` prior) rather than
  hard-clamping — but the payoff is **introgression recovery, not query accuracy**, and it is
  **bound by the genealogical foreign-tract signal**, not the impure:pure ratio. A hard clamp
  makes the emission one-hot, so the impure-ref posterior is pinned (down-pass foreign recall
  **0 by construction**); any `w < 1` restores local override. On strong-structure true-ARG
  sims (`experiments.impure_reference_experiment` / `impure_reference_sweep`,
  `sim.simulate_admixture_impure_refs`): the payoff is **maximal with strong source anchoring +
  recent admixture** (many pure anchors, T_admix≈120) — down-pass recall **0 → 0.76**, the
  leave-one-out introgression map (`output.loo_posterior_table`) **0.64 → 0.92**; **moderate**
  at baseline (down-pass 0.18 but LOO 0.56 — the LOO lens recovers ~3× more, since the down-pass
  hides foreign tracts behind the tip's own soft emission); and it **vanishes at old admixture**
  (T_admix≈1000: LOO Δ≈0.01, down-pass 0) where the query↔reference link is itself gone (§9
  signal-loss). The **query bal-acc gain is small everywhere (+0.01–0.03)** and ceiling-limited —
  the pure anchor core already carries the painting. Benefit is from **un-clamping, not prior
  strength**: learned `w` is flat across `Beta` α∈[2, 2000] (genome-scale span-weighted evidence
  swamps the prior ⇒ `w →` the ref's empirical purity), so the per-tip prior override
  (`em.fit(priors=...)`, `paint(..., priors=...)`) is available but ~inert at genome scale. Keep
  the pure anchors hard-clamped.
- **[MEASURED — fragment masking (`paint(mask=)` / `fit(mask=)`): the *local* alternative to soft `w`;
  NOT a query-accuracy win].** Instead of down-weighting a whole impure reference (global scalar `w_i`),
  mask its flagged spans as **unlabelled** — the tip emits the query emission there, so it anchors at
  full strength on its clean spans and contributes nothing exactly where it is foreign (the
  position-dependent generalisation of §2.2's `w_i`, in-model per §2.3). **Built:** `model.MaskedEmissions`
  + `emissions_for`; `build_emissions(mask=)`; `paint(mask={ref:[(l,r)]})` / `fit(mask=)` /
  `fit_rate_through_time(mask=)` threaded through the serial **and** parallel paths (the *painters* are
  byte-identical to serial for any `n_jobs`; the E-step accumulator is byte-identical to the same chunk
  partition reduced serially and `allclose` — a few ULP — to the serial single loop, float `+` not being
  associative); feeds directly from `ReferenceQC.mask()` /
  `foreign_tracts`; arm `experiments.impure_reference_experiment["fragment_mask"]` (two-pass:
  hard-clamp LOO → flag the impure refs' foreign tracts → mask → re-fit/paint); demography
  `sim.simulate_admixture_source_gene_flow` (the sources exchange genes via a prior A↔B pulse, so the
  SOURCE_A panel carries *real, demographically-generated* B tracts — not a synthetic mix).
  **Measured verdict across three scenarios — it does not beat the whole-individual approaches on
  *query* bal-acc:** (i) impure_refs, strong anchors (n_pure=6, purity 0.88) — **ties** `soft_strong` at
  the ceiling (both 1.000, slightly more confident); (ii) impure_refs, weak anchors (n_pure=2, purity
  0.64) — **worse** (0.837 vs soft 0.887): it over-masks (21/32 refs, ~31% each) and is *confidently*
  wrong (conf ↑, acc ↓), the hard-vs-soft robustness cost — masking commits the LOO detection as hard
  local decisions and strips anchors, where soft `w` averages the detection noise; (iii)
  `simulate_admixture_source_gene_flow` (all A-refs ~10% B, no pure A core) — marginally **worse** (0.984
  vs 0.987), and **soft also gives nothing** (0.987 = hard): mild real contamination doesn't hurt query
  painting, so there is nothing to fix and masking pays a small anchor-removal cost. A demography-specific
  trap: when the impurity is a **shared** event (the sources' own prior admixture), a query's co-located
  ancestry inherits the *same* deep affinity, so the census-"A" truth is genealogically ambiguous there —
  **unrecoverable by any reference re-weighting** (soft or mask). **The one robust benefit is orthogonal:
  the down-pass foreign recall goes 0 → ~1** (a hard clamp pins a ref to its label; masking unlabels it),
  so masking is a tool for **introgression-*mapping the references*** (the standard painting then annotates
  a ref's own foreign tracts), **not** for query accuracy — matching the "un-clamping recovers
  introgression, not accuracy" finding above. **Recommendation:** keep it as a shipped
  introgression-mapping / hard-exclusion capability; do not reach for it to improve query painting.
- Degenerate fixed points to watch in tests: `Q → 0` freezes initialization;
  `Q → ∞` washes everything to `π`; unsupervised mode label-switches/collapses.
- **Branch-length / time-calibration risk.** Relate estimates branch lengths
  under a *panmictic* coalescent prior — misspecified precisely in the
  structured/admixed regime of interest (Relate Supp. Fig. 3c: TMRCA bias under
  wrong Ne). If Q depends on calibrated `t`, this bias propagates. **Mitigation /
  ablation:** an order-only / ranked-topology variant of the ancestry model
  (trade calibration for robustness, in the spirit of Relate's order-based
  selection test) — `tspaint.ranked.ranked_tree_sequence`, `tspaint_paint(...,
  ranked=True)`.
  - **[MEASURED — order-only ablation is NOT beneficial; do not use for inference.]**
    Dense-ranking node times collapses true-ARG painting ~1.0 → ~0.50. Mechanism:
    rank compresses the timescale → EM fits a much larger Q (~1e-2 vs ~5e-5) → deep/
    root branches wash → **π becomes unidentifiable and drifts to a degenerate extreme**
    (`π≈[0.96,0.04]`) → confident-wrong painting. The §6 worry (mis-calibration hurts)
    was right; this particular cure is wrong — it discards the coalescence-depth
    *magnitudes* the CTMC needs, and worsens the π degeneracy below. Kept as a runnable
    ablation only (`notebooks`/`compare`), not a recommended mode.
- **π-identifiability (the real failure mode; the order-only ablation surfaced it).**
  When deep/root branches wash (large `Q·t`, e.g. sparse/short ARGs or the order-only
  variant), each tree's **root marginal just echoes π**, so π is under-determined and
  the M-step drifts it to a degenerate extreme → the painting collapses to one colour
  with high confidence (the head-to-head's confidently-wrong short-genome row, §9).
  **Fix — hold π fixed (`estimate_pi=False`, the `tspaint_paint` default).** π is a prior
  on the *arbitrary* GMRCA state, so uniform is principled; estimating it from washing
  roots is what breaks. **[MEASURED]** recovers both failures — true-ARG ranked
  0.50→0.94, tsinfer L=5e4 0.50→1.00 — and is harmless on good, long data (the regime
  where π *is* identified: L=2e5 tsinfer 0.984→0.999). The short/sparse regime itself is
  an edge case (real LAI runs on long genomes with many roots, where π is identified and
  tspaint already paints 0.98–1.0); the fix is a free robustness default, not a fix to a
  practical limitation. `estimate_pi=True` remains for π-recovery studies (`em.fit`).
- **Mugration approximation.** Treating ancestry as a trait on a *fixed*
  genealogy ignores that genealogy and ancestry are jointly distributed (lineages
  in different demes cannot coalesce) — the structured-coalescent point.
  BASTA/MASCOT correct it. For a v1 LAI tool the naive version is likely fine but
  **biases Q**; state this limitation explicitly.
  - **[MEASURED — first cut, single seed; the error is upstream in the ARG, not in painting].**
    The deeper problem is that the ARG *inference* itself uses a (near-)panmictic prior, so it
    infers topologies the demography forbids. Clean null: msprime **two-pop split, NO migration/
    admixture** (Ne=1e4, n=10+10, L=2e5, µ=1.2e-8), so every cross-population coalescence must be
    ≥ T_split and the true ARG scores **exactly 0** below it. Measured the span-weighted fraction of
    A–B sample pairs whose local TMRCA < T_split (`/tmp` script `crosspop.py`; metric = impossible
    coalescences): **SINGER 0.081 / 0.092 / 0.115** at T_split = 4k / 10k / 20k (and 6–25% of its
    *below-split coalescence nodes* are cross-population) — i.e. **8–11% of cross-pop relationships
    are topologically impossible**, rising with divergence depth (deep cross-pop nodes sit on
    mutation-poor branches). **POLEGON removes only the dating-fixable fraction** (36% / 22% / 12%
    reduction → 0.052 / 0.072 / 0.101); **64–88% survive re-dating because they are topological**
    (a wrongly-*nested* lineage cannot be un-nested by moving node ages within the DAG). **This is
    the mechanistic explanation of the POLEGON painting null (§7.4): the residual, painting-relevant
    error is in the topology, which POLEGON does not touch.** ⇒ the real lever is
    **structured-coalescent-aware ARG inference** (SCAR, §10; MASCOT/BASTA priors), not re-dating.
    Caveat: tsinfer's much lower rate (~0.02) is partly an artifact — tsdate forests leave deep
    pairs *unresolved* (no MRCA in the local tree → not counted), so it is under-resolving, not
    necessarily right.
  - **[MEASURED — the topology-error → painting-error link, CONFIRMED; 3 seeds × 3 depths]
    (`/tmp` script `link.py`).** LOO-paint every pure sample (fit θ, `estimate_pi=False`, all samples
    labelled; read each one's `output.loo_posterior_table` = ancestry from the rest of the tree) and
    ask whether mis-painting sits where the **topology pulls a sample toward the wrong population**
    (`pull` = its nearest-neighbour TMRCA is to the opposite pop). **The per-locus link is ironclad:
    P(mis-paint | pull) = 0.913 vs P(mis-paint | no-pull) = 0.044** (21×; 0.88–0.96 vs 0.01–0.12 in
    every one of the 9 cells), and **68% of all mis-paint mass sits on `pull` loci** (which are only
    ~9% of the genome×samples). **SINGER adds real excess mis-painting over the true ARG** — its
    impossible coalescences create extra `pull` events: depth-resolved mean mis-paint **true
    0.179/0.057/0.024 → SINGER 0.232/0.086/0.040** at T_split 4k/10k/20k, i.e. **SINGER ≈ doubles the
    painting error once populations are well-sorted** (the true ILS floor falls with depth; SINGER's
    inference-error excess does not). **Honest caveat — the naive across-condition correlation is
    NEGATIVE (−0.80): a depth confound.** Total mis-paint is dominated by the irreducible **ILS
    floor** (huge at shallow splits), while the crosspop-*pair*-<T_split rate *rises* with depth
    because a higher threshold mechanically catches deep impossible pairs that are **not** nearest-
    neighbour and so don't drive painting — so that rate over-counts painting-irrelevant errors. The
    painting-relevant quantity is `pull` (nearest-neighbour), and the per-locus contrast + the
    SINGER-vs-true excess carry the causal claim, not the raw pair-rate correlation. **Net: the
    causal chain is established — panmictic prior → impossible topology → wrong nearest-neighbour →
    mis-paint (~91% at those loci), un-fixable by POLEGON (re-dating). The lever is
    structured-coalescent-aware ARG inference (SCAR §10 / MASCOT / BASTA priors).** Outstanding: a
    fairer front-end metric (unresolved-cross-pop as its own category for tsinfer); does a structured
    front end actually cut the `pull`/mis-paint rate; and whether this recovers the older-admixture
    regime (§9) where the query↔reference link — not ILS — is the limit.
  - **[CHECKED — SCAR is the WRONG tool for the "cut the pull rate" test].** Confirmed from the paper
    + repo (`sunnyfangfangguo/SCAR_project_repo`; Guo et al. 2022, PLOS CB): SCAR is Bayesian MCMC
    over **parameters** (migration/recombination rates, Ne) and ancestral **deme-locations** on a
    **FIXED, pre-reconstructed ARG** — its MCMC does **not** resample topology (`SCARLikelihood` scores
    a given ARG; `ARGSimulator` only simulates). So SCAR inherits whatever (panmictic-inferred)
    topology it is handed; the `pull`/mis-paint rate is a **topology** property, so SCAR **cannot**
    change it — running SCAR on a SINGER ARG would reproduce SINGER's pull rate by construction (a
    vacuous test; not run). **What the hypothesis actually needs is a structured-coalescent ARG
    *sampler* (topology inferred under the structured prior).** We *already have* the idealised upper
    bound: the **true ARG** IS the correct structured-coalescent topology, and it cut mis-paint to the
    ILS floor (≈ halved SINGER's at deep splits) in the linkage run above — so the achievable gain is
    real and quantified. The practical candidate is **ARGweaver-D** (Siepel fork — samples ARGs under
    migration bands), but it is **blocked**: its `.smc` output has cyclic node identity that
    `io_argweaver.read_argweaver_smc` cannot order (install.py), and plain ARGweaver was already
    ~all-cyclic on these regimes. So the enabling work is a **descendant-set node identity that
    survives an SPR** in the ARGweaver-D converter (or another structured ARG sampler that emits clean
    tree sequences); MASCOT/BASTA are single-tree/phylogenetic, not ARG-scale. Net: **SCAR ≠ the test;
    the structured-*sampler* path is the right lever but currently tool-blocked.**
  - **[MEASURED — painting-likelihood reweighting go/no-go; the guide is informative, post-hoc
    reweighting is not enough] (`/tmp` script `reweight.py`).** Test of the cheap version of a
    structured-guided sampler: run a decorrelated SINGER ensemble (ts=24, thin=50), weight each member
    by `exp(painting-loglik)` (= `accumulate_sufficient_statistics(...).loglik`, the span-integrated
    deme-label likelihood — the twisting potential a BFFG-guided sampler would use), and see if the
    weighted ensemble's **pull** rate drops toward the true-ARG floor. Clean 2-pop split, no admixture,
    T_split 10k/20k × 2 seeds. **(i) The potential DISCRIMINATES: corr(painting-loglik, pull) = −0.58**
    (−0.36…−0.78; and it works with the *self-fit* θ, not just the idealised true-ARG θ — fitted
    migration q≈2e-5 either way, not inflated). So higher-likelihood members really do have
    better topology — the necessary condition for a guided/BFFG sampler is **met (GO for the guided
    method)**. **(ii) But post-hoc whole-ARG reweighting is WEAK (soft no):** pull true-floor 0.027 |
    naive 0.042 | reweighted **0.037** — only ~⅓ of the way down — for two structural reasons: the
    span-integrated loglik is so peaked that **ESS≡1.0** (softmax collapses to the single best member),
    and even the **min-pull member (0.032) sits above the true floor (0.027)** — SINGER's panmictic
    proposals never *propose* a truth-quality topology, so no reweighting of its output can reach the
    floor. This is the LOCAL-error/GLOBAL-weight mismatch made concrete: the impossible coalescences are
    a few nodes per tree, but a whole-ARG weight can only pick among trees SINGER already drew.
    **Conclusion: the twisting potential is informative enough to be worth guiding with, but you must
    guide the *proposal* (per-branch threading), not reweight the *output*** — i.e. the BFFG /
    twisted-SMC build, not a post-hoc reweighter. Caveats: small sims (400–540 sites), 4 conditions,
    first cut; ESS≡1 is partly the blocked model over-counting each bp as independent label evidence
    (tempering the weights would soften it but cannot beat the min-member ceiling).
  - **[DESIGN — the principled endpoint: `plans/PLAN_C_structured_arg_smc.md`].** Sketch of an
    ancestry-guided structured-coalescent ARG sampler: coalescence rate ∝ co-ancestry probability
    (MASCOT-style, using tspaint's `Q`/pruning), (A) as textbook MH — which is inefficient because a
    panmictic proposal + structured target just *rejects* the good moves (the reweighting ceiling in MH
    clothing) — and (B) embedded in SINGER by scaling its **blockwise-HMM threading** attachment weights
    by co-ancestry (`Σ_d a_n(d)·a_e(d)`, with `a_e` the LOO/outside message): structure goes *into the
    proposal HMM*, not an external accept/reject, so it proposes truth-quality topologies and keeps
    SINGER's near-Gibbs acceptance. Decisive first test: does it cut the `pull` rate below the
    reweighting ceiling toward the true floor.
  - **[MEASURED — PLAN C0 de-risking gates E1 + E2-reachability: GO] (`/tmp` script `e1e2.py`).** Both
    offline, on SINGER's existing output (clean 2-pop split, no admixture, T_split 10k/20k × 2 seeds,
    ~3.7–5.5k impossible merges/cell). **E1 (does co-ancestry discriminate the impossible attachments the
    modified HMM would down-weight?):** at every coalescence node, co-ancestry `Σ_d a_c1(d)a_c2(d)` of its
    two children (CTMC inside messages propagated to the merge time under the fitted `Q`) is **0.335 at
    impossible (below-split cross-deme) merges vs 0.909 at ok merges, AUC 0.986** — and, crucially,
    **0.00 false-flag** (no ok merge scores < 0.5), i.e. the guide is *specific*: it would suppress the
    bad attachments without penalising the good ones (75 % of impossible merges score < 0.5; the rest are
    mixed-subtree cases, still well below the ok mean). Kill criterion was AUC ≈ 0.5 → passed by a mile.
    **E2-reachability (could local guiding actually avoid them?):** **~100 %** of impossible merges have a
    *same-deme alternative branch available at that time* (mean best-alternative co-ancestry 0.856) — so
    the guided threading essentially always had a correct, compatible attachment to choose instead. Two of
    the three build gates are green; remaining before writing the SINGER-modification plan: E2's greedy-
    surgery ceiling (does local repair actually reach the true floor) and E3 (payoff in admixture LAI,
    esp. older admixture). Plan: `plans/PLAN_C0_prelim_experiments.md`.
  - **[MEASURED — PLAN C0 gate E2 greedy-surgery: GO, with a design-defining twist] (`e2surgery.py`).**
    Applied the co-ancestry guide as actual per-marginal-tree SPR surgery (detach the low-co-ancestry
    child of each below-split cross-deme merge, regraft onto the co-ancestry-maximising extant branch at
    the same time) and re-measured pull. Robust across 4 conditions: **SINGER pull 0.041 → surgery 0.013**
    — **not just below the reweighting ceiling (0.032) but below the true floor (0.027)**, in every cell
    (~350–540 moves/member). **Two conclusions.** (i) **Local co-ancestry moves are decisively powerful —
    NOT ceiling-limited.** The reweighting ceiling was a *reweighting-specific* artifact (it could only
    pick among trees SINGER drew); local moves *create* better topologies and blow past it. The E2
    keystone question — can local guiding fix these errors — is a clear **GO**. (ii) **But co-ancestry
    *alone* OVER-sorts: it overshoots the truth (0.013 ≈ ½ the true floor).** Being **data-blind**, greedy
    surgery also "fixes" the *legitimate* ILS cross-deme coalescences (which have low co-ancestry too),
    producing topologies more deme-sorted than reality. **This defines the build.** Reweighting and greedy
    surgery are the two degenerate limits — reweighting keeps the mutation likelihood but has no move
    power (ceiling-limited); surgery has surplus move power but discards the likelihood (over-sorts). The
    full guided sampler (PLAN C) is exactly the middle: **local-move power × soft co-ancestry rate × the
    mutation-data likelihood that arrests over-sorting at the truth.** So the data likelihood SINGER
    already computes is not incidental — it is the *calibrating* force the guide needs, and the build is
    the only one of the three that keeps all three ingredients. E1 ✓, E2 ✓; remaining gate: E3 (LAI payoff,
    esp. older admixture).
  - **[MEASURED — E2.5 likelihood-arrested surgery: directionally confirms the thesis, but the greedy
    shortcut does NOT suffice; and the whole effect is a SPARSE-data phenomenon] (`experiments/plan_c/`,
    committed with CIs).** Repeated E2's greedy SPR but accepted a regraft only if it did not raise the
    **parsimony (mutation) cost** — the build's defining "soft co-ancestry × data likelihood" mechanism,
    measured for the first time; 6 seeds × 2 depths, 95% CIs. (i) **Sparse (~500 sites, the standard
    regime):** the arrest helps only *partway* — pull SINGER 0.046 → blind 0.015 → **arrest 0.018** (true
    floor 0.026); at T=10k it still clearly over-sorts (E2.5 0.026±0.004 vs true 0.039±0.006). The
    likelihood is **too weak on mutation-poor data** to arrest the over-sort. (ii) **Dense control (µ×10,
    ~4–6k sites):** the arrest **reaches the floor where ILS is low** (T=20k: E2.5 0.015 = true 0.015) but
    **still under-shoots where ILS is high** (T=10k: 0.031 vs 0.040). (iii) **The greedy shortcut is
    inherently biased:** it only ever *removes* cross-deme merges, never adds a legitimate ILS one back, so
    it systematically over-sorts; the arrest slows but cannot cancel this — a *reversible, full-likelihood*
    sampler (the real build, ideally with the **time-inhomogeneous** rate) would not have the bias. So the
    **decision node resolves toward "do NOT ship the greedy offline tool"** — it is not a clean solution;
    the proper sampler is still the path. (iv) **The big reframe:** on the dense control **SINGER is already
    ≈ at the floor** (pull 0.029 ± 0.011 vs true 0.028 ± 0.012) — the impossible-coalescence topology error,
    and thus the entire structured-guiding opportunity, is a **sparse / low-information phenomenon**; on
    adequate data SINGER's topology is already fine (consistent with SINGER painting ~1.0 on dense data,
    §7.4). **This makes E3 the pivotal gate:** the build's value is specifically for the sparse / low-
    diversity / **older-admixture** regime (§9), so E3 must show the sparse-regime topology benefit
    translates into LAI accuracy there — otherwise the payoff is confined to data where SINGER already wins.
    Caveats: parsimony is a cruder likelihood than the real model; greedy ≠ the reversible sampler; 6 seeds.
  - **[MEASURED — E3 the payoff gate: NO-GO for the PLAN C build as scoped]** (`experiments/plan_c/e3_gate.py`,
    `plans/PLAN_C0_E3_design.md`; `results/e3_gate_interpretable.jsonl`). E3 asks whether a structured
    ancestry-guided ARG sampler would materially improve LAI. **Two prior verdicts were withdrawn** after
    adversarial design review: a v1 GO (four independent flaws — a saturating fixed `Q0` inverting the arm
    ordering; a `mean_ci` using z not t so every PLAN C CI ran ~42% too narrow; **plain** not balanced
    accuracy on an age-drifting class balance; and a "grows with age" trend that was just `gap ≈ 0.42 ×
    singer_error`, flat in relative terms) and a v2 design (arm (c)/`recoverable_frac` **unrunnable** — its
    surgery guide needs a static per-sample deme, which admixed queries lack). A **P0 interpretability map**
    (true-ARG-only, no SINGER; `e3_p0_interpretability.py`) then fixed the regime: the interpretable window
    (`0.60 < true_bal_acc < 0.95`) is a **diagonal `T_admix ≈ 0.3–0.8 × T_split`** at every depth — so **weak
    structure + old admixture is empty** in a 2-pop pulse (`T_admix < T_split ⇒ age/2Ne < τ`), but the
    thesis **survives at strong (archaic) structure**, reaching age 2 Ne at Fst 0.71. The real gate (5
    window cells × 8 seeds, thin=50/burn-in 200, `Q0=None`, `estimate_pi=False`, balanced accuracy; arms
    (b) true / (a´) single-member / (a) merged) gives: **(1) the oracle gap is REAL** — true ARG − single
    SINGER = **+0.097 bal-acc pooled over old-admixture cells, paired p=3.6e-7, 29/32 seeds positive**
    (survives removing the merge penalty via (a´) and the class-imbalance via balanced acc — confirms §7.4
    "bounded by ARG accuracy" with honest stats); **(2) but the gap is NOT reachable by the build's
    mechanism** — the **addressable share** (fix-mass at loci with a nearest-ref-wrong `pull` AND a locally
    reachable correct-ancestry ref — what co-ancestry-guided threading repairs) is **0.06–0.23, no cell's CI
    reaching the pre-registered 0.3**; the build would capture ≈ 0.1 × 0.2 ≈ **0.02 bal-acc** from a C++
    modification to SINGER. **Verdict: NO-GO for the LOCAL build.** [CORRECTED characterisation — see the
    attribution follow-up below: the residual is NOT "diffuse", it is STRUCTURE error the local move cannot
    reach.] The `pull` that dominates PURE-sample error (E1/E2's 91%) does not carry over to admixed queries
    at full strength, but the reason is reachability, not absence of structure. Caveats
    (both ways): addressable **grows with age** (slope +0.039, p=.005; 0.23 at the oldest cell — PLAN C's
    hoped direction) but stays < 0.3 and peaks where the oracle gap itself washes out (rev 0.12, gap p=.051,
    §9 signal-loss); the reachability proxy is **greedy** so a soft-reweighting build could reach a little
    more, but E2.5's over-sort finding caps that. **What survives for the paper:** the oracle-gap result
    (ARG inference is the binding LAI constraint, ~0.1 bal-acc, quantified across the interpretable regime)
    is clean and publishable; the *local* structured-sampler build is not justified by it. Process
    artifacts: [[no-premature-conclusions]] — this gate reversed twice before the pre-registered,
    design-reviewed run.
  - **[MEASURED — E3 attribution: the residual is STRUCTURE, not "diffuse"; correcting the gate note above]**
    (`experiments/plan_c/e3_attribution.py`; `results/e3_attribution.jsonl`; 2 cells × 8 seeds). Prompted by
    the objection that the SINGER−true gap bundles ≥4 sources — (1) panmictic-prior STRUCTURE [the build's
    target], (2) SMC-vs-SMC´, (3) non-exact MCMC, (4) too-few-mutations non-identifiability — and my gate
    could not separate them, so "diffuse topology error" was an unjustified label. Isolated (1) with a
    demographic test: at each fix locus, is the query's nearest labelled ref the wrong ancestry **and** does
    it coalesce **below `T_split`** (a coalescence the demography *forbids*)? **Result: STRUCTURE = 0.46±0.04
    of the fix-mass** (moderate 0.48±0.06, archaic 0.45±0.07) — the plurality, NOT SMC/MCMC/identifiability;
    dating-error-corrected (crosspop 12–36% is dating) topology-structure ~**0.30–0.41**. deep-pull
    (wrong-ancestry but *above* split — allowed ILS/info) 0.26–0.41; diffuse (nearest-ref-correct-or-none)
    0.15–0.26. **So the PLAN C premise was RIGHT — the error is largely structure — but the local SCOPE is
    wrong:** the gate's locally-reachable `addressable` share is only 0.13–0.23, i.e. **the gap
    (structure 0.46 − local-reachable 0.18 ≈ 0.28) is structure error with no local correct target**, needing
    non-local rethreading a local co-ancestry move cannot do. **Reconciles the NO-GO:** the *local* build
    reaches ~0.13–0.23 of a ~0.1 bal-acc gap ≈ **0.02 bal-acc** (NO-GO stands), but the right instrument is a
    **non-local / whole-ARG structured prior (MASCOT/BASTA-style over the ARG, SCAR §10), not a local
    threading tweak** — that could target the full ~0.30–0.41 topology-structure share (~0.03–0.04 bal-acc at
    archaic old-admixture, where nothing else works). Caveat: below-split test uses SINGER's *inferred* times
    (over-counts structure by the dating-error fraction — safe direction, real component smaller).
    **[MEASURED — reach pinned]** (`e3_reach.py`; `results/e3_reach.jsonl`; 2 cells × 8 seeds): the LOCAL
    build's reach (impossible pull WITH a correct-ancestry ref below the split = a valid local re-attach
    target) is **0.21±0.04** (moderate 0.24, archaic 0.18) — i.e. only ~half of the 0.46 structure error
    has a local correct target; the other ~0.25 needs NON-LOCAL rethreading. So the local build reaches
    ~0.21 × ~0.1 gap ≈ **0.02 bal-acc — local NO-GO firm.** Sharp mechanistic detail: reach is *lower* at
    older admixture (0.18 vs 0.24) because the query's correct-ancestry lineage has drifted away and
    survives only *above* the split (§9 signal loss) — so exactly where structure error is worst (old
    admixture), the local move can reach it least, which is the decisive argument for a **non-local /
    whole-ARG structured prior** over the local threading tweak. **Lesson:** the gate's
    "diffuse" was a guess my experiment couldn't support — the attribution turned a labelled residual into a
    measured decomposition, and changed the recommended build (local→global), not the local NO-GO.
  - **[MEASURED — the WHOLE PLAN C build direction is CLOSED: identifiability floor, not a fixable error]**
    (`experiments/plan_c/{e3_reach_scan,recoverability_probe}.py`, `reach_probe.py`; `SWEETSPOT_NOTES.md`;
    `results/{e3_sweetspot,recoverability}.jsonl`). Hunting a regime where the redirected (whole-ARG) build
    could help: (1) **the local move is reach-capped at ~¼ of SINGER's errors in EVERY regime** (2-pop 0.21,
    scan 0.29) regardless of the reachability *ceiling* — a selection effect (SINGER errs where the correct
    target is ambiguous); reach *falls* with admixture age. (2) The **demonstration regime** is
    archaic-like: **deep split + short tracts + sparse data** (a large window keeps reachability while short
    tracts starve SINGER's local threading) — the largest oracle gap of the whole study (~0.13–0.15), majority
    structure, interpretable. (`reach_probe` first REFUTED an Ne_admix hypothesis cheaply — reachability =
    f(window=T_split−T_admix), not admixed-Ne — before any SINGER compute.) (3) But the pivot's premise
    (whole-ARG escapes the cap) was gated on **Probe 1 (recoverability)** and FAILED decisively: carriers are
    tree-independent, so comparing local Fitch parsimony of SINGER's vs the true topology at painting-error
    loci asks whether the data even prefers the truth — **at 98%±3% of error loci it does NOT (parsimony tie;
    61% with local sites, ~1.2 sites/locus → genuine non-discrimination, not empty intervals); data prefers
    truth at ~1%.** ⇒ **the archaic oracle gap is an IDENTIFIABILITY floor, not an inference-quality gap.** No
    topology-repair method (local surgery, deep surgery, whole-ARG structured prior) recovers a topology the
    ~1-site/tract data does not identify; and a co-ancestry prior **over-sorts past the truth** (E2/E2.5)
    because the data can't arrest it there (identifiability + over-sorting together kill it — no force lands
    on the truth). **Nothing further to build in PLAN C.** This sharpens §7.4/§9: "bounded by ARG accuracy"
    is, in the sparse regime, bounded by ARG **identifiability** — so the response is **marginalising the ARG
    posterior** (SINGER ensemble merge → calibrated uncertainty, §7.4), NOT a better prior. Caveat: parsimony
    is cruder than the branch-length Poisson likelihood, but at ~1 site/locus the mutation signal is minimal,
    so the indifference is robust. Process: the deep-surgery prototype was killed pre-build by adversarial
    review (`plans/PLAN_C_prototype_global.md`); Probe 1 is the cheap decisive gate it recommended.

---

## 7. DEFERRED ALTERNATIVE: loopy BP / EP over the full ARG coupling graph

Kept for future reference. Build only if §7.3 says blocked EM is insufficient.

> **[DECISION — superseded; see the loopy-bp-ep update below]:** Not needed *on the true ARG*.
> On strong-structure msprime sims (true ARG), breakpoint flicker at persist-but-reparent
> boundaries is ~0.001 vs. ~0.95 discontinuity at true switches, with per-base accuracy ~1.0 and
> good calibration (Rung 8, `notebooks/02`). Blocked EM is sufficient there. The flagged revisit
> on **inferred ARGs** has now been done — and there the verdict flips.

> **[MEASURED — `loopy-bp-ep` branch, BUILT].** Implemented the **single-pass horizontal BP/EP
> smoother** (`tspaint.bp` — `bp_smooth`, `bp_smooth_track`, `bp_paint`): a genome-axis
> forward-backward over each tip's per-tree beliefs with a per-breakpoint switch penalty ``ε``
> (the EP first half of §7.2's schedule, factorised per tip; full loopy = re-feeding into the
> vertical pruning of shared internal nodes, the ``n_sweeps>1`` extension, not yet built).
> Compared head-to-head against the per-position `output.hard_segments` **deadband** for
> *segmentation* fidelity (breakpoint F1 at the switch-density-matched operating point), over
> seeds, true vs inferred ARG (`tspaint.bp.bp_vs_deadband_experiment`):
>
> - **True ARG (4 seeds, T_admix 500/700/900):** the deadband **wins** — F1 0.95–0.99 (±≤0.03)
>   vs BP 0.89–0.93 (±~0.08), and BP's even-max-F1 is below it. The single-seed hint that BP won
>   at T=700 was seed noise. On clean per-tree posteriors a per-position confidence threshold is
>   near-optimal; BP's run-length smoothing trades calibration away and adds variance.
> - **Inferred ARG (tsinfer, 3 seeds): BP wins decisively** — F1 **0.71→0.98** at T_admix=500 and
>   **0.74→0.90** at T_admix=700. Tree inference scatters spurious breakpoints whose per-tree
>   posterior is *not* low-confidence, so the deadband cannot filter them; BP's spatial smoothing
>   recovers the tract structure. BP also nudges per-base balanced accuracy up (+0.005–0.016)
>   in every regime.
>
> **Verdict: §7's horizontal coupling is needed on inferred ARGs — the realistic input — and
> redundant on the true ARG.** `bp_paint` is the recommended segmentation path when painting on a
> tsinfer/Relate ARG; on a true/known ARG, blocked EM + deadband suffices. The single-pass tip
> smoother already captures a large effect; full-loopy (internal-node coupling) is a further
> possible gain, now well-motivated but lower priority. Driver: `bp.bp_vs_deadband_experiment`;
> tests: `tests/test_bp.py`.

### 7.1 Why it exists
The inference object is a graph: nodes are (lineage, genomic-span) edges; couplings are
- **vertical** (within a tree): parent-edge ↔ child-edge via the CTMC `expm(Qt)`;
- **horizontal** (along genome): a node's state across a breakpoint where it
  persists but its parent edge is swapped — near-identity coupling.

This graph **has cycles** (a subclade persisting across a region where another
part of the tree recombines forms a loop in the coupling graph). Exact marginals
are therefore unavailable in general. Blocked EM (§3) sidesteps this by doing
exact pruning per tree and folding the horizontal coupling into the blocking; it
loses only the propagation of *uncertainty* across persist-but-reparent
breakpoints.

### 7.2 What the upgrade is
Run **loopy belief propagation** (or **expectation propagation**) on the full
edge graph:
- Messages along **vertical** edges = the usual CTMC factor `expm(Qt)`.
- Messages along **horizontal** links = near-identity factor (small switch noise)
  between a node's state on the left vs. right of a breakpoint.
- Schedule: forward–backward *along the genome* interleaved with up–down *within
  trees*; iterate to message convergence; then EM on the resulting (approximate)
  marginals. EP if the horizontal factor needs a Gaussian/Dirichlet relaxation
  for stability or for K-way.

Tighter coupling ⇒ better propagation of uncertainty across breakpoints ⇒
smoother, better-calibrated tracts at the cost of approximate (non-exact)
marginals and a convergence loop.

### 7.3 Decision criterion — is loopy BP/EP required?
Measure on blocked-EM output:
1. **Breakpoint flicker.** For tips/queries, quantify posterior discontinuity at
   persist-but-reparent breakpoints: e.g. mean `|P_left(A) - P_right(A)|` across
   such breakpoints, and rate of sign flips of `argmax` across them. Compare to a
   simulated truth (known tracts) discontinuity.
2. **Calibration.** Reliability diagram of `P(A)` vs. empirical correctness on
   simulated admixture (msprime with known local ancestry). If blocked EM is
   under/over-confident specifically near breakpoints, that's the BP-shaped gap.
3. **Tract-boundary accuracy.** Compare inferred vs. true switch points
   (breakpoint localization error) against blocked EM.

**Build loopy BP/EP only if** breakpoint flicker is large relative to true-tract
discontinuity AND it materially degrades tract-boundary accuracy or calibration
near boundaries. If flicker is small, blocked EM is the published method and BP
is a footnote.

> **[MEASURED — Rung 8]:** flicker at non-true boundaries ≈ 0.001 vs. ~0.95
> discontinuity at true switches (ratio ~1e-3); accuracy ~1.0; calibration
> ~diagonal — on strong-structure, true-ARG sims. Criterion **not met ⇒ `bp/`
> deferred.** Metric: `experiments.flicker_vs_true_boundaries`; notebook
> `02_calibration_flicker`. Caveat: favorable regime; the inferred-ARG / ancient
> stress test is the outstanding work.
>
> **[UPDATE — older-admixture stress, via the §9 fragmentation finding]:** at *older*
> admixture (T_admix=200, true ARG) the flicker is no longer negligible — it surfaces as
> ~3× over-fragmentation in the **hard** `argmax` segmentation (the dating-relevant output),
> because the posterior hovers near 0.5 in places and argmax flips there. This is the first
> regime where §7.3's criterion is genuinely approached. **It does not yet trigger `bp/`:** the
> flips are low-confidence, so a post-hoc confidence **deadband** (`output.hard_segments`)
> recovers the true tract-length distribution (switch-density ratio 1.00) without message
> passing. `bp/` becomes the principled fix only in the *weak-signal* regime where real
> short-tract switches also go low-confidence and the deadband can no longer separate them from
> spurious flips (precision↔recall no longer cleanly splittable) — the outstanding trigger to
> watch.

### 7.4 ARG-posterior ensemble merging (SINGER) — the front-line answer to §9

§9 shows painting is **bounded by ARG accuracy**, and §7's `bp/` only addresses
*within-ARG* uncertainty. The larger, binding uncertainty is **which ARG** — the
topology/time error of a point estimate (tsinfer/Relate). The principled fix is to
**marginalise the ARG posterior**: given an ensemble of tree sequences sampling
`P(ARG | genotypes)` — e.g. thinned MCMC samples from **SINGER** (Deng et al., 2024) —
the deliverable is

```
P(s_i(x)=A | data) = E_{G~P(G|data)}[ γ_i^G(x,A;θ) ] ≈ (1/M) Σ_m γ_i^{G_m}(x,A;θ)
```

i.e. paint each member and **average the per-position posteriors**; the spread is an
ARG-uncertainty band. This is a modular ("cut") model: the ARG posterior comes from the
genotypes, not the ancestry labels (sparse tip annotations) — a standard, well-justified
cut that keeps SINGER outside the EM loop. SINGER's coalescent-calibrated times also
mitigate the §6 time-calibration bias and propagate its uncertainty.

**Implemented (prototype):** `ensemble.merge_posterior_tables` (N-way breakpoint
refinement → mean + std + status, duck-compatible with `Segment` so `validate` scores it
directly); θ fit pooled across the ensemble **reuses** `em.fit([G_1..G_M], [labels]*M)`
(scale-invariant M-step). Driver `experiments.arg_ensemble_experiment`. **Surfaced in the
high-level API:** `paint([G_1..G_M], labels)` does the pooled fit → per-member paint → merge
in one call and returns a `Painting` whose `posteriors` carry the mean + `posterior_std` band
(`Painting.introgression_map` likewise merges the leave-one-out map across the ensemble).

> **[MEASURED — prototype].** The merge layer is correct and, on **independent** noisy
> inputs, averaging clearly improves accuracy (synthetic test: ~0.65 → >0.9). But a
> **tsinfer point-estimate ensemble does NOT help** (e.g. 0.73 → 0.71 in a noisy regime):
> its members share tsinfer's bias and the same genealogy, so their errors are
> *correlated* and averaging dilutes confident-correct calls instead of fixing them.
> **That is the point** — the benefit needs genuine *posterior* draws (independent-ish
> errors), which SINGER provides and a point-estimate ensemble does not.

> **[BUILT + MEASURED — SINGER].** `io.singer` (formerly `io_singer.singer_tree_sequences`) runs the SINGER
> binary (haploid VCF → `singer -ploidy 1` with an auto-retry loop → tskit; sample order
> preserved, order-aligned = 1.000; node times in generations). Driver
> `experiments.singer_ensemble_experiment`. The headline **flips the §9 story**: SINGER
> single posterior samples already paint at **~0.99 even at very sparse data (~160–300
> sites) and older admixture** — where tsinfer gives ~0.58 (chance). SINGER's Bayesian SMC
> inference **largely lifts the §9 ARG-quality bound by itself**, so merging adds little
> *accuracy* (single is already near-ceiling) but provides a **calibrated uncertainty
> band** (merged confidence falls 0.88→0.52 as data thins — correctly widening). Takeaway:
> **the ARG inference method dominates the merge; tspaint + SINGER is the strong
> combination.** The merge's accuracy benefit should surface where SINGER's posterior is
> genuinely broad and accuracy-limiting (much larger samples / very low diversity) —
> outstanding. (SINGER's own `convert_to_tskit` omits `compute_mutation_parents()` and
> crashes on recurrent mutations; `io_singer` fixes that.) This direction **supersedes
> `bp/`** for ARG uncertainty and fixes a §6 caveat (calibrated times).

> **[BUILT — POLEGON, the default SINGER post-processing].** `io.singer(...)` now recalibrates each
> posterior sample's **node ages** with **POLEGON** (Deng, 2025; bioRxiv 10.1101/2025.02.14.638385;
> https://github.com/YunDeng98/POLEGON) **by default** (`polegon=True`), directly attacking the §6
> time-calibration risk that biases Q. POLEGON re-estimates node ages on the **fixed topology** from
> the mutation clock alone — Poisson mutation counts `k(i,n) ~ Poisson(μ·s(i,n)·|t_i−t_n|)`, MCMC
> under the **full-DAG** constraint `max(child) < t < min(parent)` (node persistence across trees, so
> tighter than Relate's per-marginal-tree constraint), an **improper uniform prior**, and a final
> **ARG-rescaling** step (constant-rate-through-time) that corrects the prior misspecification — no
> coalescent/demographic prior. The paper shows SINGER+POLEGON beats SINGER-alone on pairwise-TMRCA,
> its distribution, local diversity, and local mutation density. **Integration** (mirrors the
> `io.tsinfer(date=True)`→tsdate hook and `io_singer`'s own bare-binary pattern): tspaint calls the
> **bare `polegon` C++ binary** (not upstream's `polegon_master` Python wrapper), writing/reading the
> **same plain-text node/branch/mut tables** `_read_singer_arg` already handles. POLEGON rewrites
> **only node ages** (posterior-average, rescaled); tspaint swaps just the node-time column on a copy
> of the member so edges, sites, mutations, individuals and any stamped sample ids are preserved
> byte-for-byte (per-mutation *times* are cleared to UNKNOWN — the axis changed). Runs **per ensemble
> member, before the pooled `fit`/`merge`**, so `paint([G_1..G_M])`, `ensemble.merge_posterior_tables`
> and `singer_ensemble_experiment` inherit it with no contract change. Defaults follow the paper
> (`polegon_samples=100`, `polegon_thin=10`, `polegon_scaling=5`; all tunable). **Provisioned like
> SINGER** (an ARG front-end tool, not a comparator): `tspaint install polegon` clones+builds the
> single-C++17-glob binary (no external libs — it reads/writes text tables, no tskit C API) into
> `external/POLEGON/…/polegon`; a missing binary is a **hard error** (`FileNotFoundError` →
> `tspaint install polegon`), scoped **SINGER-only**. Also `io.polegon(arg, mutation_rate=…)` (public
> wrapper) and CLI `tspaint trees polegon` for the GWF cluster path (after `merge-arg`, before
> `fit`). `install_polegon` + path helpers in `io_singer` (`polegon_binary_path`, `DEFAULT_POLEGON`,
> `$TSPAINT_POLEGON`); tests `tests/test_io_polegon.py`, `tests/test_install.py`.

> **[⚠ CORRECTION — a fixed `Q0` SATURATES the ancestry CTMC on deep genealogies; every painting result
> below at Ne=1e4 is suspect].** Found while debugging E3 (§6). `em.fit` **only auto-scales the initial
> generator to the node-age axis when `Q0=None`** — its docstring warns a fixed rate "washes out
> (`expm(Q0 t) -> stationary`) on a large, calibrated axis … which freezes the EM at the initial Q and
> collapses the painting toward `pi`". But `singer_ensemble_experiment` **hardcodes**
> `Q0 = make_generator_2state(1e-3, 1e-3)`, and `polegon_lift_experiment` /
> `polegon_frontend_comparison` inherited that pattern. On **Ne=1e3** sims (node ages ~1e3–5e3) that
> gives `Q·t ~ 1–5` — fine. On **Ne=1e4** sims (weak-structure T_split=2e3, and the whole deep/scaled
> T_split=5e4 sweep) node ages are ~1e4–5e4 ⇒ **`Q·t ~ 10–50`, the CTMC saturates, the painting washes to
> π and accuracy collapses.** Measured on the scaled regime (Ne=1e4, T_split=5e4, T_admix=300, seed 2):
> fixed `Q0=1e-3` → fitted q≈9e-4, **confidence 0.07**, SINGER bal-acc **0.899**, true-ARG **0.764**
> (nonsense — a *perfect* topology painting *worse* than an inferred one, because its branches are
> correctly the deepest and so saturate hardest); `Q0=None` → q≈5e-6, **confidence 0.98**, SINGER
> **0.995**, true **1.000** (correct ordering). ⇒ **The deep/scaled painting numbers were understated by
> ~0.10–0.24 and the "deep/sparse regime is hard for painting" characterisation is largely an artifact.**
> Specifically suspect: the weak-structure POLEGON arm (0.748 vs ceiling 0.779), the deep/sparse
> `polegon_lift` painting (0.859/0.726), and the deep/sparse 3-front-end comparison (SINGER 0.859 vs
> tsinfer 0.769). POLEGON *changes node ages*, so with a fixed `Q0` the two arms sit at different `Q·t`
> and wash differently — the deep-regime POLEGON **painting** A/B is confounded (the **node-age** results,
> and the strong-structure/dense painting where `Q·t~1`, are unaffected). **Unaffected:** the PLAN C gate
> evidence (E1/E2/E2.5, pull/mis-paint, reweighting) — those call `fit` **without** `Q0`, i.e. auto-scaled
> (fitted q≈2e-5, consistent).
>
> **[FIXED — 2026-07-17].** (1) `em.fit` now emits a `RuntimeWarning` when `Q0 × mean(node age) >
> _QT_SATURATED` (=10): the fixed-`Q0` saturation can no longer bite silently (regression test
> `tests/test_em.py::test_fit_warns_when_fixed_Q0_saturates_the_time_axis`). (2) **Ten call sites** —
> `compare.tspaint_paint` (the flagship head-to-head painter), `introgression`, `bp`, `dating`, all
> `experiments.py` painters, and the **`tspaint fit` CLI** — used to intercept `Q0=None` and substitute a
> fixed `make_generator_2state(1e-3,1e-3)`, defeating the auto-scale; they now pass `Q0` through, so `None`
> reaches the node-age scaling. The `tspaint fit` CLI hardcode was a genuine **user-facing bug** (any
> human-scale dataset silently washed to π, no override). The public `api.paint` was already correct.
> Full suite green (457 passed). **Still OUTSTANDING:** re-run the invalidated Ne=1e4 painting numbers
> above (weak-structure POLEGON 0.748, deep/sparse `polegon_lift`, 3-front-end SINGER-vs-tsinfer) with
> the corrected paths — they remain suspect in the §7.4 notes until re-measured. Separately, the PLAN C
> `mean_ci` helper was **corrected z→t** the same day (see the E3 note in §6): every PLAN C CI published
> before then ran ~42% (n=5) / ~31% (n=6) too narrow — E2/E2.5's headline conclusions survive the
> correction; one dense-regime E2.5 sub-claim (over-sort distinguishable at T=10k) softens to p=0.067.

> **[MEASURED — the POLEGON lift on SINGER, `experiments.polegon_lift_experiment`].** Controlled A/B:
> run SINGER **once**, then apply POLEGON to each member (identical topologies, recalibrated ages),
> score both against local-ancestry truth. Strong-structure sims (Ne=1e3, T_split=5e3, L=1e5, ~10+10
> haps, 3 seeds each):
> - **Node ages — POLEGON delivers, reproducing the paper.** Mean pairwise-TMRCA error vs the true
>   ARG **drops ~37–40%**: T_admix=300 **0.020→0.012**, T_admix=700 **0.057→0.036** (4/6 seeds
>   improve; metric `diversity(mode="branch")/2`, the paper's headline stat). This is the real,
>   measured benefit — and exactly what the downstream demography/dating consumers read.
> - **Painting — no lift in ANY regime tested.** Merged balanced accuracy is **unchanged**: strong
>   structure Δ=+0.000 at both ages (base already 1.000 @ T=300, 0.965 @ T=700 — at/near the true-ARG
>   ceiling); and, crucially, **weak** structure (Ne=1e4, T_split=2e3, 4 seeds — painting has real
>   headroom, base 0.748 vs ceiling 0.779) still shows **no gain** (Δ=−0.015, within seed noise;
>   individual seeds −0.037/−0.003/+0.004/−0.022). Calibration is not improved either (ECE Δ ≈ 0,
>   noisy). Painting is bound by tree topology and the query↔reference genealogical signal, not by
>   node-age calibration, so POLEGON's better times don't move argmax — consistent with §9's "bounded
>   by ARG accuracy" and the head-to-head "tspaint's edge is calibration, not raw accuracy". The
>   node-age lift itself persists at weak structure (TMRCA relerr 0.072→0.065).
> - **Deep human-scale / sparse (Ne=1e4, T_split=5e4, µ=1.2e-8, r=1e-8, ~420–460 sites, 3 seeds/age)
>   — same story, with a noisy calibration hint.** Node-age error still drops (TMRCA relerr T=300
>   0.063→0.055, T=700 0.042→0.034, ~13–17%). Painting accuracy again **does not improve** (Δ −0.013 /
>   −0.055, dominated by ±0.09–0.12 seed swings — ARG-inference noise, not node-age-limited). The one
>   new signal: **ECE improves at both ages** (T=300 0.303→0.247, T=700 0.255→0.236) — the first
>   painting-side benefit, on the *calibration* axis, plausibly because better-calibrated times give
>   better-calibrated posteriors; noisy at 3 seeds, do not overclaim.
> - **[CORRECTION — decorrelated large ensemble, thin=50 / M≈40].** Re-running the deep/sparse regime
>   with **40 genuinely independent** SINGER draws (saved 50 iters apart, vs the 6 *autocorrelated*
>   draws at thin=8 above) **weakens every signal**: node-age lift shrinks into the noise and **flips
>   sign by age** (TMRCA relerr T=300 0.063→0.059 Δ−0.005; T=700 0.031→0.041 Δ**+**0.010); painting
>   accuracy still shows no consistent effect (T=300 Δ−0.035, T=700 Δ+0.021 — opposite signs); and the
>   ECE "hint" **does NOT hold** — better at T=300 (0.317→0.251) but worse at T=700 (0.264→0.275). So
>   the M=6 deep/sparse lifts above (node-age −13–17%, ECE both ages) were **partly small-sample /
>   autocorrelation artifacts**. **[RESOLVED below]** but the strong-structure −37–40% **re-confirms at
>   thin=50/M≈40** (next bullet), so the lift is **real on dense data, not a universal artifact** — the
>   sparse washout is a **data-density** limit, not merely ensemble size. In the sparse regime the
>   dominant noise is **data sparsity** (~450 sites), which more members cannot average away — only more
>   seeds / more sites can. (Credit to the reviewer who flagged that 6 correlated draws ≠ 6 independent
>   samples, and that `thin` must decorrelate the chain.)
> - **[MEASURED — strong structure at thin=50/M≈40 + tsinfer head-to-head] (`polegon_frontend_comparison`).**
>   Dense sims (Ne=1e3, T_split=5e3, ~860–1273 sites, 3 seeds/age), four arms vs truth — SINGER,
>   SINGER+POLEGON, tsinfer+tsdate, tsinfer+POLEGON (`estimate_pi=False`). **SINGER node-age lift SURVIVES
>   decorrelation** (unlike sparse): TMRCA relerr **T=300 0.012→0.008, T=700 0.041→0.029 (~−30%, better on
>   5/6 seeds)** — smaller than the thin=8 −37–40% (base is also better at M=40) but real and consistent.
>   **Painting: still no accuracy gain** (SINGER 0.992→1.000 / 0.955→0.956, at ceiling; only a noisy +0.016
>   on tsinfer at T=700 from one seed). **ECE slightly WORSE with POLEGON on dense data** (+0.018 / +0.023)
>   — the sparse-regime ECE hint did NOT generalise. **tsinfer comparison:** on adequate data
>   tsinfer+tsdate **paints as well as SINGER** (0.999 vs 0.992–1.000 @ T=300; 0.962 vs 0.955 @ T=700) with
>   comparable, mixed node ages (tsdate relerr 0.027 / 0.025 — worse than SINGER @ T=300, better @ T=700).
>   **POLEGON is an *inconsistent* calibrator for a tsinfer point estimate** (vs tsdate: node −0.013 @
>   T=300 but +0.016 @ T=700; ECE up) — **tsdate is the more reliable tsinfer calibrator; POLEGON's home is
>   the SINGER pipeline it was built for.**
> - **[MEASURED — deep/sparse 3-front-end at thin=50/M≈40] (`polegon_frontend_comparison`, `include_argweaver`).**
>   Scaled regime (Ne=1e4, T_split=5e4, µ=1.2e-8, r=1e-8, ~420–460 sites, 3 seeds/age). (i) **SINGER (ensemble)
>   beats tsinfer (point estimate) on painting where data is thin** — bal-acc T=300 **0.859 vs 0.769**, T=700
>   **0.726 vs 0.655** — SINGER's Bayesian posterior lifts the sparse-data ARG-quality bound (§7.4; tsinfer's
>   lower ECE just tracks its lower accuracy). (ii) **POLEGON on SINGER: mixed / no reliable gain on sparse
>   data** (painting T=300 0.859→0.824, T=700 0.726→0.746; node 0.063→0.059 / 0.031→0.041) — the data-density
>   washout again. (iii) **POLEGON is a *bad* calibrator for a tsinfer point estimate on sparse data** — it
>   **wrecks** node ages vs tsdate (T=300 relerr 0.033→0.128) and doesn't help painting — confirming, now on
>   sparse data too, that **tsdate is tsinfer's calibrator and POLEGON's home is the SINGER pipeline**. (iv)
>   **ARGweaver is non-viable here**: at L=1e5 essentially **all** its posterior SMC samples accumulate a
>   cyclic (parent,child) edge set with no valid node-time ordering (0/28 usable; 2/14 at L=5e4; the rate
>   rises with recombination/length), so no ARGweaver arm could be scored. Added opt-in
>   `io.argweaver(..., skip_unreadable=True)` to keep the readable samples instead of failing the whole
>   ensemble — but on this regime there are none (a documented tspaint↔ARGweaver SMC-cycle limit, install.py).
> **Takeaway (final): POLEGON's robust, real benefit is node-age calibration on WELL-INFERRED (dense)
> SINGER ARGs — ~30% lower pairwise-TMRCA error, surviving proper decorrelation — exactly what downstream
> demography/dating consumes. It washes into the noise on sparse data (a data-signal limit, not just small
> ensembles), does NOT improve painting *accuracy* in any regime, and slightly worsens painting calibration
> on dense data. As the default post-processing of SINGER output it is justified as a node-age quality step
> that is harmless to painting — not a painting booster. tsinfer+tsdate is a comparable front end on
> adequate data and its own better calibrator.** Remaining **outstanding**: whole-genome / very-low-diversity
> data; any regime that moves painting *accuracy*; and mutation-map passthrough (v1 requires a scalar `_m`).

> **[MEASURED — merge-helps hunt].** No regime found where merging SINGER samples improves
> *argmax accuracy* (gain ≤ 0 across weaker structure / more diversity / sparse data;
> single SINGER stays 0.87–0.99, e.g. single 0.87 / merged 0.85 / true 0.97). Averaging
> posteriors then taking argmax dilutes confident-correct calls, so the merge's value is
> the **calibrated uncertainty band**, not accuracy — the **number of samples is a user
> knob for uncertainty/robustness, spent only when needed** (`singer_ensemble_experiment`,
> `n_singer`). A genuine accuracy gain awaits an ARG-uncertainty-limited regime (much
> larger samples / very low diversity / whole-genome) not reached in these sims.

---

## 8. Open issues requiring validation (do these early)

1. **`--compress` semantics (source-level). [RESOLVED — §5 caveat + refinements.]**
   Confirmed against `relate_lib` source (`tree_sequence.hpp::FindIdenticalNodes`,
   `anc.cpp::BranchAssociation`): unifies on **exact identical descendant set, no
   threshold** — stricter than the equivalent-branch notion; ±1-tip clades split
   (conservative). Two refinements found: the global root is re-IDed on any child
   change, and node ages are span-weighted-averaged then monotonicity-constrained.
2. **Node-persistence delivered in practice.** Run §5.1 on a real converted file.
   The persistence histogram is the go/no-go on the method's premise.
3. **Prior-art pass. [DONE — see §10.]** The **mechanism** appears unpublished
   (moderate-to-high confidence), but the **framing** is contested: a live
   ARG-native-LAI cluster exists (ARGMix; Pearson & Durbin), and the
   structured-coalescent-on-inferred-ARG lineage *is* published — **SCAR** (Guo,
   Carbone & Rasmussen, 2022) — but for migration demography, not per-haplotype
   painting. Residual terminology to sweep before the intro: "stochastic mapping /
   Markov jumps & rewards on tree sequences"; phylogeographic painting along a
   chromosome (SCAR citing-lit); tsinfer/tsdate ecosystem (tskit-dev#11 "chromosome
   painting"); archaic-introgression papers formalizing Relate deep-branch labelling.
4. **Time-calibration ablation.** Quantify Q bias from panmictic branch lengths;
   compare time-calibrated vs. order-only ancestry model (§6).
5. **Blocked-EM error (the §3.5 approximation). [MEASURED — Rung 8.]** On
   strong-structure true-ARG sims, flicker at non-true boundaries ≈ 0.001 vs. ~0.95
   at true switches; accuracy ~1.0; calibration ~diagonal ⇒ blocked EM validated,
   §7 (`bp/`) deferred. Still to stress: inferred ARGs (Relate/tsinfer) and
   weak-structure / ancient-admixture regimes.
6. **`edge_diffs()` / `trees()` alignment.** Confirm `zip(ts.edge_diffs(),
   ts.trees())` yields matched `(interval, tree)` pairs in your tskit version,
   and that `edges_in`/`edges_out` reference stable child/parent IDs and
   `left/right` as assumed. Cheap to assert; expensive to discover wrong three
   weeks in.
7. **Numerics of `branch_expected_stats`. [RESOLVED — MEASURED; the premise was wrong.]**
   Stress-tested against a **60-digit mpmath ground truth** over `t ∈ [1e-12, 2e4]`, `λ·t` from
   `1e-12` to `1e5`, K=2 and K=3 non-reversible (harness `examples/phasic_seam.py`; pinned in
   `tests/test_phasic_dropin.py::test_reference_is_machine_exact`).
   - **The `scipy.linalg.expm` Van Loan reference is not fragile.** Over all 515 integral entries:
     **median relative error 4.6e-16, worst 3.2e-12**. The few above 1e-13 are Padé-truncation
     artefacts confined to the *smallest, most deeply nested* entries (those ~`(λ·t)²` below the
     leading term) in two narrow bands — `‖Qt‖ ≈ 1e-2` and stiff `‖Qt‖ ≳ 1e3`; twelve good digits
     on the worst entry the method has. What the EM actually **consumes** (dwell/jumps, after the
     `/P` and the contraction with `ξ`) is accurate to **3.3e-15**, and entries that are genuinely
     `O(t³)` come back fine (4.2e-38 at `t`=1e-12, recovered to 2.7e-16 relative). Neither the
     small-`t` nor the stiff-`Q*t` worry survives contact with measurement. **⇒ The case for Phasic
     at this seam is throughput and K-way scale, not numerics. Do not expect a precision win; do
     not "fix" the reference.** Corollary: because the reference is this accurate, **comparing a
     candidate against it IS the precision test** — which is exactly what the harness does (no
     separate ground truth). (Ground truth validated three ways: scipy `expm` vs mpmath `expm` at
     60 dps vs adaptive quadrature on the closed-form 2-state `P` — the latter two agree exactly.)
   - **The counterpart risk is the replacement.** The *spectral* route (eigendecomposition — the
     natural fast drop-in, and plausibly what a graph/phase-type backend does internally) builds
     the integral as a difference of `O(t)` terms, so every `O(t²)` entry is cancellation noise —
     and those are exactly the entries divided by an equally small `P` entry to form
     `E[reward | s_p, s_c]`, so the error survives at **full relative size**. Relative error ≈
     `ε_machine / (λ·t)`, driven by the **dimensionless `λ·t`** (rate scale × branch length),
     **not** by `t`: flat in `t` at fixed `λ·t` (1.2e-8 → 1.4e-9 as `t` moves 1e-8 → 1), and
     tracking `λ·t` at fixed `t` (1e-8 → 1.4e-9; 1e-4 → 1.6e-13; 1 → 4.2e-16). **tspaint lives at
     small `λ·t`** (fitted `Q` ~5e-5, so a 1-generation branch has `λ·t` ≈ 1e-4) — i.e. it degrades
     in exactly the direction we operate: a spectral backend that is machine-exact at `λ·t`=1 is
     wrong in the **4th significant digit at `λ·t`=8e-5**. The harness's `branch_inputs()` therefore
     deliberately includes the small-`λ·t` rows, and its `RTOL`=1e-10 sits ~30× above the
     reference's own worst error — **a backend failing only those rows has a real defect; guard
     small `λ·t`** (fall back to `expm`, or to the series `V ≈ tE + t²(QE + EQ)/2 + …`, accurate
     precisely where the spectral form is not) **rather than loosening `RTOL`.**

---

## 9. Validation / experiment plan

- **Simulated truth (primary).** `msprime` admixture scenarios with **known local
  ancestry** (record true ancestry along each haplotype). Vary: admixture age
  (recent → ancient), admixture fraction, reference panel purity, sample size.
  Infer ARG with Relate (`--compress`) and with tsinfer; run `tspaint`.
  - Metrics: per-base ancestry accuracy; calibration (reliability diagram);
    tract-boundary localization error; behaviour vs. admixture age.
- **Headline hypothesis (now a head-to-head, not a novelty claim).** Tract-/
  copying-based methods (RFMix, MOSAIC, FLARE) degrade as admixture ages and tracts
  shorten below their resolution. A tree-native method may reach **older** admixture,
  because the genealogical relationship of a query to source references at a locus
  survives even after recombination shreds the surrounding haplotype — **bounded by
  tree accuracy**, which becomes the binding constraint rather than tract length.
  **Caveat (prior art, §10):** this older-admixture thesis is no longer unoccupied —
  ARGMix (Shanks et al., 2026) and Pearson & Durbin (2023) stake it with ML/
  transformer machinery. So pitch `tspaint` not on *category* ("first tree-native
  LAI") but on what those competitors structurally lack: **generative, calibrated,
  interpretable (an explicit Q + readable per-tip credibility), label-noise-robust**,
  with the **edge-blocked span-weighted sufficient statistics (§3.3) as the lead
  novelty** (found nowhere else in the LAI/ARG literature). Test directly: accuracy +
  calibration vs. admixture age, `tspaint` vs. RFMix/MOSAIC/FLARE **and head-to-head vs.
  ARGMix / Pearson & Durbin**.
- **[MEASURED — Rung 8] Bounded by ARG accuracy, confirmed.** On strong-structure
  sims the true ARG paints at accuracy ~1.0; on a **tsinfer-inferred** ARG accuracy
  is data-density-dependent — ~0.53 at ~650 sites (poor ARG, near chance), ~0.64 at
  ~2100, ~0.88 at ~5400 (good ARG) — for balanced 50/50 admixture (chance 0.5). Tree
  accuracy, not tract length, is the binding constraint, exactly as predicted. Front
  end `io_tsinfer.py`; driver `admixture_experiment(infer=True)`. Outstanding: Relate
  front end, ancient / weak-structure regimes, and the head-to-head vs. comparators.
- **[MEASURED — Rung 8] Discrimination vs. admixture age (true ARG, deep split so
  only tract length varies; balanced 50/50).** Balanced accuracy / mean confidence:
  T_admix=30 → 0.99 / 0.72; 300 → 0.93 / 0.36; 1000 → 0.50 / 0.15; 3000 → 0.50 / 0.18.
  Discriminates well at recent–moderate admixture; the **reference signal is lost at
  old admixture** — here *not* from tree-inference error but from coalescent structure:
  admixed individuals sampled at the present coalesce **among themselves** before the
  old pulse, severing the query→reference genealogical link. **Refines the headline:**
  tract length is not the binding constraint, but the query↔reference link is, and it
  decays with admixture age under present-day admixed sampling. Crossover age is
  scenario-specific (scales with Ne / sampling); the qualitative loss-at-old is robust.
  Methodological note: plain accuracy is misleading on a lopsided truth (argmax on
  P≈0.5) — **report balanced accuracy + confidence** (`validate.balanced_accuracy`,
  `validate.mean_confidence`).
- **Baselines / comparators.** *Segment/copying incumbents:* RFMix (**wired** —
  `io_rfmix.py`, see the RFMix head-to-head below), MOSAIC, FLARE.
  *ARG-native LAI (same task, different machinery — the real head-to-head):* ARGMix
  (Shanks et al., 2026; graph transformer on Relate trees), Pearson & Durbin (2023,
  "AncestralPaths"; NN on inferred tree sequences). *Nearest ARG-native but different
  objects:* ARGformer (embedding+retrieval, unsupervised), `sticcs`+topology
  weighting (topology frequencies), SCAR (Guo et al., 2022; structured-coalescent
  migration rates on inferred ARGs, not painting). See §10.
- **[BUILT — VCF-native benchmark harness] (`tspaint.benchmark`; CLI `tspaint benchmark`).** All
  four field comparators run from **VCF input** through one uniform contract — library
  `benchmark.run(tool, query_vcf, ref_vcf, sample_map=…, out=…)` and CLI `tspaint benchmark
  <tool> --vcf … [--ref-vcf …] --sample-map … -o out.npz` for `tool ∈ {rfmix, gnomix, salai,
  recombmix}`. Each writes the tool's inputs, shells out to **its own pixi env / binary**
  (`pixi run --manifest-path external/<tool> …`, overridable via `TSPAINT_<TOOL>_DIR` / `_CMD` /
  the binary path vars), and parses its calls into the **tspaint-painting `.npz`** (`save_painting`):
  posteriors for RFMix/gnomix (the `.fb`), **one-hot 0/1** for SALAI-Net/Recomb-Mix (hard calls
  only — "report 0 or 1"). Input is two VCFs (query + reference) **or** one combined VCF split by
  the sample map; output is keyed by **query haplotype index** `2j+h` (tree-free, recoverable —
  the `<sample>.<hap>` names are stored in the npz). The RFMix/gnomix `.fb` and the
  RFMix/gnomix/SALAI `.msp.tsv` share one parser (`benchmark._msp`); decoupled from the ts-native
  `io_rfmix`. `benchmark.export_vcf(ts, labels, …)` writes diploid query/ref VCFs + sample map +
  a **truth table re-keyed to the same hap index** (pairs nodes; works from haploid or diploid
  sims), and `benchmark.score` / `tspaint benchmark score --truth … *.npz` builds the leaderboard
  (balanced accuracy, confidence, switch-density ratio) — closing the **simulate → benchmark →
  score** loop. **[MEASURED]** live end-to-end on Recomb-Mix (bal-acc 1.0, switch-ratio 1.0 on a
  strong-structure true-ARG sim). Offline parser / panel-resolution / round-trip / CLI tests in
  `tests/test_benchmark_*.py`; opt-in live runs (`tests/test_benchmark_integration.py`) gated by
  `TSPAINT_BENCHMARK_LIVE`. Distinct from the ts-native `compare.py` painter harness (which scores
  `rfmix_paint` etc. on a tree sequence); this is the genotype/VCF entry point.
  **Provisioning the git-only tools.** gnomix / SALAI-Net / Recomb-Mix are not on conda/PyPI — each
  is a GitHub repo cloned + built into its own env. Two committed pieces capture the whole recipe:
  a pinned manifest `external/tools.ini` (repo + commit + steps) and, per tool, a tracked pixi env
  recipe `external/envs/<tool>/pixi.toml` (deps + build tasks). The env recipes are **our own glue
  — NOT in the upstream repos** (a fresh clone lacks them), so `tspaint benchmark setup` (CLI) /
  `benchmark.setup()` (lib) clones at the pin into `external/<dir>` (gitignored; relocate with
  `TSPAINT_TOOLS_DIR`), **copies the tracked `pixi.toml` into the clone**, `pixi install`s it, runs
  the env's build task(s) (e.g. Recomb-Mix's `build` — the boost/openmp compile), and extracts
  models (SALAI-Net); `tspaint benchmark status` shows what's installed. **Not** git submodules — a
  submodule pins source but not the env/build/model-extract (the actual work), and the env recipes
  aren't upstream anyway; the manifest + tracked pixi.toml + setup captures the whole recipe and
  keeps the tool repos out of the workspace. Env recipes are osx-arm64 in-repo (add `linux-64` for
  CI). RFMix stays a bioconda dep in the `compare` pixi feature, not in the manifest. Tests:
  `tests/test_benchmark_setup.py`.
- **[MEASURED — head-to-head harness] (`compare.py`).** A uniform painter-scoring harness
  (`head_to_head`, `score_painter`); painters = the full method (`tspaint_paint`) and a
  runnable **ARG-native baseline** `nearest_reference_paint` (paint each query by its
  nearest labelled reference in the local tree — no CTMC/EM). External tools (RFMix/…,
  ARGMix, Pearson & Durbin) slot in as painters (not bundled — separate installs). Two
  findings: (i) on **adequate genomes** tspaint matches the baseline's accuracy (~0.98–1.0,
  true & tsinfer) but is **honestly calibrated** (confidence ~0.69–0.85) where the baseline
  is blindly overconfident (1.0) — tspaint's edge is the calibrated soft posterior +
  credibility, not raw accuracy; (ii) on **short/sparse regions** tspaint *was* confidently
  wrong (balanced 0.50 / conf 0.98 at L=5e4) where the topology-only baseline is robust.
  **Diagnosed and fixed:** the cause is **π-identifiability** (§6), not branch-length
  magnitudes per se — sparse ARGs wash the deep branches, π drifts to a degenerate extreme,
  and the painting collapses to one colour. Holding π fixed (`estimate_pi=False`, now the
  `tspaint_paint` default) recovers it: L=5e4 tsinfer **0.50→1.00**, and L=2e5 tsinfer
  0.984→0.999 (harmless on good data). The order-only/ranked variant was the *hypothesised*
  fix but makes it worse (§6 — it inflates Q and deepens the same π degeneracy). Net: tspaint
  now matches the baseline's accuracy on both short and long genomes while staying
  calibrated; the regime is an edge case anyway (real LAI is long-genome, π-identified).
- **[MEASURED — RFMix head-to-head] (`io_rfmix.py`, `rfmix_paint`).** RFMix v2.03 (Maples
  et al., 2013), the field-standard segment / random-forest+CRF incumbent, wired as a painter
  through the same harness. Being **genotype-native** it ignores the ARG: the bridge writes
  phased query/reference VCFs + a reference sample-map + a linear genetic map from the sim, runs
  the binary, and parses its `.fb.tsv` per-marker **posteriors** back to per-haplotype Segments
  (a fair soft-vs-soft comparison). Isolated in the `compare` pixi env (bioconda; binary via
  `TSPAINT_RFMIX` / `.pixi/envs/compare/bin/rfmix`), so the core stack is untouched. Results
  (balanced / mean-confidence; 6 admixed, 6+6 refs, T_admix=30, f_A=0.5): **strong structure**
  (Ne=1e3, T_split=5e3, L=1e6) — rfmix 0.99/1.00, tspaint 0.99/0.68, nearest_ref 0.99/1.00: all
  three tie on accuracy, only tspaint stays soft (RFMix's posteriors **saturate to 0/1**). **Weak
  structure** (Ne=1e4, T_split=2e3) — rfmix 0.78–0.85 / conf 0.92–1.00 vs tspaint 0.77–0.80 / conf
  0.10: balanced accuracy comparable (neither consistently ahead), but RFMix is **overconfident**
  (conf ≫ accuracy) where tspaint's posteriors relax toward 0.5 as the query↔reference genealogical
  signal fades. **Takeaway: against the field standard, tspaint matches RFMix's accuracy across
  regimes and neither dominates on accuracy; tspaint's distinguishing value is the calibrated soft
  posterior + readable Q/credibility** — the same conclusion reached vs. the topology-only
  baseline, now confirmed against RFMix. (Cost: RFMix ~9–125 s/run; tspaint ~7–86 s; nearest_ref
  <1 s.) Outstanding: MOSAIC/FLARE, and the ARG-native ARGMix / Pearson & Durbin (separate
  installs slotting in as painters).
- **[MEASURED — fragmentation / tract-length distribution] (`output.hard_segments`,
  `validate.breakpoint_precision_recall`, `validate.switch_density`).** Downstream
  admixture-pulse dating reads the **segment-length distribution**, so spurious short
  opposite-ancestry calls (fragmenting a long tract) bias the inferred pulse *older*, and
  over-smoothing biases it *younger*. Measured over **6 seeds** (`experiments.fragmentation_experiment`;
  true ARG, strong structure Ne=1e3 / T_split=5e3, T_admix=200, L=5 Mb; true 0.83±0.15 switches/Mb,
  inferred/true switch-density **ratio** as mean±std): **naive `argmax` over-fragments, tspaint worst**
  — ratio **1.95±0.58** (precision 0.66±0.15, median tract 371 kb); nearest_ref **1.53±0.28** (prec
  0.76); **RFMix native (.msp Viterbi) least but still 1.35±0.22** (prec 0.79). *No* method misses
  real switches (recall ~1.0; true tracts here all ≥100 kb, and 100–500 kb tracts recovered 100% by
  all — short-segment *sensitivity* is fine, the problem is false positives). Mechanism: at older
  admixture the posterior hovers near 0.5 in places and argmax flips there — the §7.3
  breakpoint-flicker surfacing in the *segment* output. **But tspaint's flips are exactly the
  low-confidence ones**, so a confidence **deadband** on the calibrated posterior
  (`hard_segments(deadband=c)`) removes them: c≈0.3–0.5 recovers the true distribution almost
  exactly and **tightly** — ratio **0.99±0.01**, precision **0.99±0.01**, recall **0.99±0.01**
  across the 6 seeds; c≥0.9 over-smooths. **Takeaway: for dating, do not argmax tspaint — threshold its
  posterior.** Done so, tspaint *beats* RFMix native on tract-length fidelity (ratio 0.99 vs 1.35): the
  calibrated soft posterior is a tunable precision/recall dial RFMix's hard CRF does not expose.
  Caveat: one regime (6 seeds). At *weak* signal real short-tract switches *also* go low-confidence,
  so the deadband then genuinely trades precision against recall — the regime where §7's uncertainty
  propagation (not a post-hoc threshold) would be the principled fix, and the subject of the
  `loopy-bp-ep` branch.
- **Sanity baseline (free).** Relate's own Neanderthal/Denisovan deep-branch
  labelling (Speidel et al. 2019, Fig. 4b–c) is a hand-rolled 2-color tip-down
  instance of this scheme. `tspaint` with hard clamps should reproduce their
  archaic-tract calls.
- **Leave-one-out / introgression detection.** On reference tips, the learned
  `w_i < 1` (global) and locally-dissenting posterior (per-locus) flag mislabels
  and foreign tracts. Direct application: CASK/DMD-style "is this LoF region
  introgressed or just mislabelled" — inherently a *where on the chromosome*
  question, which is why full local introgression-mapping (§2.3) is the right
  target, not a global scalar.
  - **[MEASURED — the introgression map is leave-one-out.]** A reference's *own* foreign
    tracts are hidden in the down-pass posterior by its (still-confident) tip emission; read
    them instead from the **outside message** (`output.loo_posterior_table`, the LOO marginal
    `PruneResult.loo`). Hard-clamping pins the down-pass (foreign recall 0); softening the
    suspect refs surfaces them (down-pass up to ~0.76, LOO up to ~0.92 with strong source
    anchoring + recent admixture; signal-bound — see the §6 "softening slightly-impure
    references" note). Tools: `experiments.impure_reference_experiment` /
    `impure_reference_sweep`, `sim.simulate_admixture_impure_refs`.
  - **[MEASURED — Plan A: three shipped workflows]** Now user-facing (`tspaint.introgression`;
    top-level `reference_qc` / `foreign_tracts` / `detect_ghost` + `Painting.introgression_map`),
    all on one new primitive `introgression.foreignness_track` (per locus: `loo`;
    `fit = max_s loo[s]`; nearest-ref coalescence `depth`, rank-normalised — they nest:
    QC ⊂ anonymous-foreign ⊂ ghost). (1) **Reference QC** (`reference_qc`, two-pass: hard-clamp
    LOO self-agreement → soften suspects keeping a clean anchor core) — impure refs rank
    least-credible (pure−impure credibility gap 0.18–0.26), their LOO maps recover the foreign
    tracts (~0.9), *assuming the clean refs are the majority*. (2) **Anonymous foreign tracts**
    (`foreign_tracts`) — label-dissent for refs / normalised fits-nothing for queries,
    source-agnostic. (3) **Ghost detection** (`detect_ghost` = low `fit` AND deep) — on an
    archaic-like ghost sim (`sim.simulate_admixture_with_ghost`, deep unsampled outgroup) ghost
    vs other segs separate cleanly (fit 0.51/0.81, depth 0.92/0.42); default recall 0.58 /
    precision 1.0, ghost burden 0.10 vs **no-ghost-control false positive 0.01** (~10×).
    Detection (*that* a tract is foreign-to-panel), not attribution; the depth threshold scales
    with ghost prevalence (tune vs your own no-ghost control). Plans:
    `plans/PLAN_A_workflows.md` (shipped) and `plans/PLAN_B_archaic_detector.md`
    (depth-as-a-generative-state — reference-free archaic). Tests:
    `tests/test_introgression.py`.
  - **[MEASURED — Plan B: reference-free archaic detector is a GO]** The "depth-as-a-generative-state"
    path is **built and beats the Plan A flag** (`tspaint.archaic`, top-level `detect_archaic`): a
    per-sample 2-state genome-axis HMM on nearest-modern-ref `log`-depth — modern emission anchored
    by the panel, **archaic emission learned with no archaic reference** but constrained ABOVE the
    panel's deepest coalescence (a high quantile of the reference depths). That floor — plus widening
    modern to cover its own deep (cross-source) tail and capping the archaic σ tight — is the §6
    identifiability fix; the naive version collapsed (no-ghost control → 0.92 archaic). Head-to-head
    vs `detect_ghost` on the archaic-like ghost sim (`experiments.archaic_detection_experiment`,
    reference-free): the HMM gives **per-locus recall 0.99–1.00 vs the flag's 0.38–0.54 at equal
    precision 1.0**, recovers the ghost **burden near-exactly** (vs the flag's fixed-quantile
    under-detection), keeps a **lower control false-positive** (~0.002 vs ~0.009), is **calibrated**,
    needs **no manual threshold**, and **learns μ_archaic = the true source-divergence depth**
    (recovers `log T_split_ABC` across 6k/10k/20k). Caveats: tested on the msprime true ARG (clean
    times) — raw depth is branch-length-calibration-sensitive (§6; the rank-variant / Relate test is
    outstanding), and the posterior is near-hard in this clean-signal regime. Plan:
    `plans/PLAN_B_archaic_detector.md`. Tests: `tests/test_archaic.py`.
  - **[UPDATE — two-task UI consolidation + rename].** The introgression tools are now organised by
    the two user tasks. **Task 1 (reference QC — *control* panel contamination):** `reference_qc`,
    whose result is **actionable** — `ReferenceQC.soft_refs()` (the suspect set to down-weight) and
    `.mask()` (per-reference foreign spans to drop) feed straight into `paint(..., soft_refs=...)`;
    plus `foreign_tracts`. **Task 2 (dedicated ghost / archaic *search* — accurate segments):** the
    depth-emission HMM is **renamed `detect_ghost`** (the obvious name for the accurate detector;
    `detect_archaic`/`ArchaicResult` kept as deprecated aliases of `detect_ghost`/`GhostResult`). It
    now (a) accepts a **SINGER ensemble** (`detect_ghost([G_1..G_M], labels)` — one pooled fit,
    per-member decode, averaged P(ghost), like `paint(ensemble)`) and (b) takes **`depth="rank"`**, a
    monotonic (calibration-invariant) depth transform that closes the raw-`log`-depth
    calibration-sensitivity caveat above — **[MEASURED]** ×7 node-time rescaling leaves rank-mode
    P(ghost) identical; only the Relate end-to-end test is still outstanding.
  - **[BUGFIX — rank floor overshoot; was silently non-functional].** The above "identical under
    rescaling" was originally **vacuous**: in the bounded `[0,1]` rank space the log-time rule
    `archaic_floor = q_ref + sd_m` overshoots the ceiling (q_ref→1, sd_m~0.25 ⇒ floor>1), parking the
    ghost emission *above every observation* so P(ghost)≈0 — **no detection** — in **both** the
    human-Ne (gf=0.02, Ne=10⁴) and the original gf=0.25/Ne=10³ regimes (the old test passed on a ratio
    of two ≈0 burdens; max P(ghost) was ~0.02). **Fix:** a rank-specific **bounded floor**
    `floor = q_ref + ½(1−q_ref)` with a `ghost_scale = ½(1−q_ref)` decoupled from `sd_m` (new
    `_baum_welch(ghost_scale=…)` arg, used for the ghost init and σ-cap); **`depth="time"` is
    byte-identical**. Rank now actually detects (recall 0→1.0, AUC≈0.97) *and* stays exactly invariant
    (×7 rescale ⇒ max|ΔP|=0); the test now asserts a confident call (max P>0.9) so the vacuous pass
    can't recur. **Caveat:** at human Ne rank's *fixed-threshold* precision is below `depth="time"`
    (the rank transform compresses the modern↔ghost separation, and a ref-anchored floor under-covers
    the deeper admixed-query loci in the separate-ADMIX-pop sim) — threshold higher or prefer SINGER
    calibrated times. Driver `experiments.archaic_detection_experiment`; tests `tests/test_archaic.py`.
    The former Plan-A
    `detect_ghost` *flag* (low fit AND deep) is **folded into `foreign_tracts(mode="fit",
    min_depth=)`** (the fast, deterministic, rank-depth alternative); `archaic_detection_experiment`
    still scores the HMM against it (recall 0.99–1.00 vs ~0.4–0.5). CLI: `tspaint qc` / `ghost`
    (ensemble, `--depth`) / `introgress` (`--min-depth`).
  - **[REFACTOR — `GhostResult` is a `SoftTrack`; ensemble band fixed].** The per-locus soft-posterior
    read-out shared by both deliverables — `segments(deadband)`, `posterior_at`, `plot` — is factored into
    a `SoftTrack` mixin (`tspaint.track`, exported `tspaint.SoftTrack`); `Painting` and `GhostResult` both
    subclass it. `GhostResult.posteriors` is now per-sample `output.Segment`s with
    `posterior = [P(modern), P(ghost)]` (state 1 = ghost), so the ghost detector gains the painting's `plot`
    (colour scale highlights `P(ghost)`), `segments`, and `posterior_at`, and the calibrated-deadband tract
    extraction (`hard_segments`) now applies to ghost calls too. Its **ensemble** path reuses
    `ensemble.merge_posterior_tables` → `MergedSegment`, which **delivers the `posterior_std` band that was
    documented but never produced** (the bespoke `_merge_ghost_tracks` is deleted). Deliberately **not** a
    literal `Painting` return: that would bolt the ancestry-CTMC tail (`Q`/`π`/`rate_through_time`/
    `introgression_map`) meaninglessly onto a depth-HMM result — the mixin shares the read-out *surface*
    without the coupling. `Painting` behaviour is byte-identical (state 0 / "P(ancestry A)"); the on-disk
    ghost `.npz` format is unchanged. Tests: `tests/test_archaic.py` (`test_ghost_result_is_softtrack`,
    ensemble std-band assertion), `tests/test_serialize.py`.

---

## 10. Prior art (as surveyed; see §8.3 for the remaining check)

The exact **mechanism** (generative ancestry-CTMC on an inferred tree sequence +
EM-learned Q and per-tip credibility + edge-blocked span-weighted sufficient
statistics → calibrated soft LAI) was **not found** as published (prior-art pass
§8.3 done; moderate-to-high confidence). The **edge-blocked span-weighted
sufficient statistics (§3.3) in particular appear nowhere** in the LAI/ARG
literature — lead the novelty there. But the *framing* ("tree-native LAI reaching
older admixture") now has direct neighbours; treat the first two below as the real
head-to-head, the rest as distinct objects.

> **[VERIFIED — 2026-07-27, `plans/HEADTOHEAD_scoping.md`].** The `10.64898/…` prefix is **REAL, not an
> error** — bioRxiv migrated to the openRxiv DOI prefix (Crossref resolves it), so it is legitimate for
> all 2026 bioRxiv entries below. **ARGMix** = Shanks, Bonet, Comajoan Cara & Ioannidis (order confirmed),
> DOI **`10.64898/2026.04.05.714076`** (PMC13082007), UCSC "AI-sandbox" group. **ARGMix has NO public code
> or weights; both ARGMix and Pearson & Durbin output HARD CALLS with NO calibration/uncertainty** (verbatim
> search) — so a live re-run is blocked (ARGMix) / a multi-day legacy-TF port (AncestralPaths), but the
> calibration axis is **uncontested**: run tspaint on THEIR published benchmark, don't run their code on
> ours (scoping doc, strategy 3). Pearson & Durbin = bioRxiv preprint only (never journal-published);
> applied at scale as Irving-Pease et al. 2024.

- **ARGMix** (Shanks, Bonet, Comajoan Cara & Ioannidis, 2026; bioRxiv [verify-DOI])
  — graph transformer doing LAI on the marginal coalescent trees of a Relate ARG,
  using ancient samples as references, **explicitly motivated by reaching older
  admixture where segments are too short** for RFMix/MOSAIC/FLARE. Same task and the
  same headline thesis as `tspaint`, but a black-box transformer — **no generative
  CTMC, no Felsenstein pruning, no EM-learned Q, no per-tip credibility, no
  calibrated posterior**. Chief threat to the novelty *framing*; primary head-to-head
  comparator.
- **Pearson & Durbin** (2023, "AncestralPaths"; bioRxiv 10.1101/2023.03.06.529121) —
  neural-network LAI on *inferred tree sequences* under complex/ancient histories
  ("path ancestry"); the most direct prior tree-native LAI. ML classifier on a
  deterministic population-structure model — **not** a generative mugration
  posterior, EM, or edge-blocked sufficient statistics; calibration not claimed.
  Must-cite head-to-head.
- **ARGformer** (Bonet, Shanks, Comajoan Cara, Abante & Ioannidis, 2026; Ioannidis
  "AI-sandbox" group — **not** Lewanski; bioRxiv [verify-DOI]) — ancestry from ARGs
  via *learned transformer embeddings + clustering/nearest-neighbour retrieval*,
  "without genotype matrices," supporting *unsupervised* ancestry. Black-box
  embedding, global structure/retrieval — **not** a generative mugration posterior,
  **not** calibrated per-locus painting. Comparator + cite (sibling work to ARGMix).
- **`sticcs` + topology weighting** (Martin, *Genetics* 2025, doi
  10.1093/genetics/iyaf181) — model-free genealogical inference + topology
  weighting; keywords "ancestry, introgression, tree sequence." But topology
  weighting summarizes *frequencies of topologies* among predefined groups (à la
  Twisst), not a CTMC-on-branches posterior; no soft per-haplotype assignment, no
  credibility learning. Neighbour, not duplicate.
- **Generalized pruning on a subsplit DAG** (Algorithms Mol Biol 2023, doi
  10.1186/s13015-023-00235-1) — extends Felsenstein pruning to a *multi-tree DAG*
  marginalizing over topologies via DP. Closest methodological precedent for
  "pruning that respects structure shared across many trees," but applied to
  Bayesian tree-space inference, not ancestry on a fixed ARG. Reviewers will know
  it — cite and distinguish.
- **Mugration / discrete phylogeography** (Lemey et al.) — the trait-CTMC-on-tree
  construction we reuse. **Relate Fig. 4b–c** is itself a hand-rolled 2-color
  instance.
- **Structured-coalescent-aware** methods (BASTA — De Maio et al., 2015; MASCOT —
  Müller, Rasmussen & Stadler, 2018) — correct the joint genealogy↔ancestry
  dependence the mugration approximation ignores (§6). The "on inferred ARG" variant
  flagged in §8.3 **exists**: **SCAR** (Guo, Carbone & Rasmussen, 2022, *PLOS Comput.
  Biol.*, doi 10.1371/journal.pcbi.1010422) runs the structured coalescent on an
  inferred ARG — but its deliverable is migration-rate/Ne/recombination demography
  and ancestral lineage locations, **not** per-haplotype painting with credibility.
  Closest "structured-coalescent-on-inferred-ARG" precedent; different object. Cite
  and distinguish.
- **Commercial LAI** (23andMe-style "ancestry painting" patents,
  e.g. US10755805 / US10572831) — haplotype-graph / copying-model / HMM
  constructions. Prior art for the *problem* and the incumbent paradigm we depart
  from, not for the *method*.

---

## 11. Repository layout (proposed)

```
tspaint/
  CLAUDE.md                      # this file (authoritative spec)
  README.md                      # short public-facing summary
  pyproject.toml                 # pixi/conda; deps: tskit, numpy, scipy, msprime, (phasic)
  src/tspaint/
    __init__.py
    model.py                     # Q, pi, emission, K-way generator-agnostic
    branch_stats.py              # branch_expected_stats (Van Loan; Phasic seam)
    pruning.py                   # per-root up/down pass, polytomy-safe (sib pointers)
    accumulate.py                # edge_diffs loop, span-weighted sufficient stats
    em.py                        # E-step orchestration + closed-form M-step
    io_relate.py                 # Relate->tskit (--compress) wrappers + checks
    output.py                    # per-haplotype per-position posterior; missing-info tagging
    benchmark/                   # VCF-native runners for RFMix/gnomix/SALAI-Net/Recomb-Mix + export + score (§9)
    bp/                          # DEFERRED loopy BP/EP (empty until §7.3 triggers)
  notebooks/
    00_persistence_check.ipynb   # §5.1 — RUN FIRST
    01_sim_admixture_truth.ipynb # msprime known-truth scenarios
    02_calibration_flicker.ipynb # §7.3 metrics; blocked-EM-vs-BP decision
  tests/
    test_branch_stats.py         # block-exp vs closed-form 2-state; small/large t
    test_pruning_polytomy.py     # arity, multi-root forest, isolated samples
    test_accumulate_nodoublecount.py  # span-weight == sum-over-trees on a toy ts
    test_em_degenerate.py        # Q->0, Q->inf, label-switch guards
```

### 11.1 Build order (so each step is checkable)
1. `00_persistence_check.ipynb` on a real `--compress` file — **go/no-go**.
2. `branch_stats.py` + `test_branch_stats.py` (block-exp vs analytic 2-state).
3. `pruning.py` + polytomy/forest/isolated tests on hand-built toy tree sequences.
4. `accumulate.py` + the no-double-count test: on a toy ts where a clade spans N
   trees, assert span-weighted stats == naive sum-over-trees stats.
5. `em.py`: hard-clamp-only first (no `w_i`); reproduce Relate archaic calls
   (§9 sanity baseline).
6. Add soft credibility `w_i` + anchor set + Beta prior; degenerate-case tests.
7. `01`/`02` notebooks: simulated-truth accuracy, calibration, flicker (§7.3).
8. Only if §7.3 triggers: implement `bp/`.

---

## 12. Key invariants to never violate (quick reference)

- Accumulate **per edge, span-weighted**, banked once on edge entry. Never sum
  per-(tree×branch).
- Prune **per root**; a marginal tree may be a **forest**.
- **Skip root branches** for dwell/jumps (length 0 by definition); root via `π`.
- **Polytomy-safe** traversal via `left_child`/`right_sib`; product over all
  children.
- **Isolated span = missing info ≠ uncertain**; tag separately in output.
- Keep a **hard-clamped anchor set**; never let the whole panel float.
- Keep `branch_expected_stats` **generator-agnostic** (2-state today, K-way by
  generator swap). It is the **Phasic seam**.
- Input **must** be `--compress`d (or tsinfer-native); verify persistence
  histogram first.

---

## 13. References

- Speidel, L., Forest, M., Shi, S. & Myers, S. R. (2019). A method for
  genome-wide genealogy estimation for thousands of samples. *Nature Genetics*
  51, 1321–1329. (Relate; equivalent-branch identification = Supp. §4.1;
  panmictic-prior TMRCA bias = Supp. Fig. 3c; archaic deep-branch labelling =
  Fig. 4b–c; coalescence-order selection test = main text / Supp. Note.)
- Relate documentation & `relate_lib` (`Convert --mode ConvertToTreeSequence
  --compress`): https://myersgroup.github.io/relate/ ;
  https://github.com/leospeidel/relate_lib ; `relater` R package:
  https://github.com/leospeidel/relater
- tskit data model (edges, quintuply-linked encoding, virtual root, multiple
  roots, isolated nodes, root branch length = 0):
  https://tskit.dev/tskit/docs/stable/data-model.html ;
  `edge_diffs` / Python API: https://tskit.dev/tskit/docs/stable/python-api.html
- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum
  likelihood approach. *J. Mol. Evol.* 17, 368–376. (Pruning.)
- Lemey, P., Rambaut, A., Drummond, A. J. & Suchard, M. A. (2009). Bayesian
  phylogeography finds its roots. *PLoS Comput. Biol.* 5, e1000520. (Mugration /
  discrete trait CTMC on trees.)
- Van Loan, C. F. (1978). Computing integrals involving the matrix exponential.
  *IEEE Trans. Automat. Contr.* 23, 395–404. (Block-triangular exponential for
  CTMC reward integrals — `branch_expected_stats`.)
- Hobolth, A. & Jensen, J. L. (2011). Summary statistics for endpoint-conditioned
  continuous-time Markov chains. *J. Appl. Probab.* 48(4), 911–924. (Expected dwell
  times & jump counts conditioned on branch endpoints; stochastic mapping; EM for
  CTMC on trees. **Verified.**)
- Tataru, P. & Hobolth, A. (2011). Comparison of methods for calculating conditional
  expectations of sufficient statistics for continuous time Markov chains. *BMC
  Bioinformatics* 12, 465, doi 10.1186/1471-2105-12-465. (EXPM/Van Loan vs.
  eigendecomposition vs. uniformization for `branch_expected_stats`; the numerics
  fallback for §8.7 / the Phasic seam.)
- Wong, Y., Ignatieva, A., Koskela, J., Gorjanc, G., Wohns, A. W. & Kelleher, J.
  (2024). A general and efficient representation of ancestral recombination
  graphs. *Genetics* 228(1), iyae100. (ARG/tree-sequence representation.)
- Deng, Y. (2025). POLEGON: Prior-Oblivious Length Estimation in Genealogies with
  Oriented Network. *bioRxiv* 2025.02.14.638385, doi
  10.1101/2025.02.14.638385. https://github.com/YunDeng98/POLEGON (Prior-free
  node-age recalibration on a fixed ARG topology from the mutation clock; the
  default post-processing of SINGER output — §6, §7.4. [verify-DOI/author-list on
  bioRxiv before citing in a write-up].)
- Brandt, D. Y. C., Huber, C. D., Chiang, C. W. K. & Ortega-Del Vecchyo, D.
  (2024). The Promise of Inferring the Past Using the ARG. *Genome Biol. Evol.*
  16(2), evae005.
- Lewanski, A. L., Grundler, M. C. & Bradburd, G. S. (2024). The era of the ARG.
  / Nielsen et al. (2025). Inference and applications of ancestral recombination
  graphs. *Nat. Rev. Genet.* 26(1), 47–58, doi 10.1038/s41576-024-00772-4.
- Martin, S. H. (2025). A model-free method for genealogical inference without
  phasing (`sticcs`) and topology weighting. *Genetics*, doi
  10.1093/genetics/iyaf181. (Nearest tree-sequence ancestry/introgression
  neighbour.)
- Bonet, D., Shanks, C., Comajoan Cara, M., Abante, J. & Ioannidis, A. G. (2026).
  ARGformer: learning on ancestral recombination graphs with transformers. bioRxiv
  [verify-DOI]. (Ioannidis "AI-sandbox" group — **not** Lewanski. ARG embeddings for
  ancestry via retrieval/clustering; embedding, not generative.)
- Shanks, C., Bonet, D., Comajoan Cara, M. & Ioannidis, A. G. (2026). ARGMix: graph
  transformer for ancient ancestry inference. bioRxiv [verify-DOI]. (Tree-native LAI
  on Relate ARGs; primary head-to-head; verify author order on PDF.)
- Pearson, A. & Durbin, R. (2023). Local ancestry inference for complex population
  histories ("AncestralPaths"). bioRxiv, doi 10.1101/2023.03.06.529121. (NN LAI on
  inferred tree sequences; most direct prior tree-native LAI.)
- Guo, F., Carbone, I. & Rasmussen, D. A. (2022). Recombination-aware phylogeographic
  inference using the structured coalescent with ancestral recombination (SCAR).
  *PLOS Comput. Biol.* 18(8), e1010422, doi 10.1371/journal.pcbi.1010422. (Structured
  coalescent on inferred ARGs; migration demography, not painting — §8.3, §10.)
- Generalized phylogenetic pruning on a subsplit DAG (2023). *Algorithms Mol.
  Biol.* doi 10.1186/s13015-023-00235-1. (Pruning across shared multi-tree
  structure.)
- Müller, N. F., Rasmussen, D. & Stadler, T. — MASCOT; De Maio, N. et al. — BASTA.
  (Structured-coalescent-aware approaches; §6, §8.3.)

> Citation hygiene: Hobolth & Jensen (2011) now **verified**; ARGformer
> re-attributed to the Ioannidis "AI-sandbox" group (was wrongly "Lewanski").
> **Still unverified — do not propagate blind:** all 2026 bioRxiv DOIs (unusual
> `10.64898/…` prefix reported; confirm against bioRxiv), ARGMix author order, and
> whether Pearson & Durbin / Medina Tretmanis consume tree sequences vs. genotype
> matrices and whether their outputs are calibrated. Inline citations in write-ups
> use reference-style links (Author–Year, ≤2 authors then "et al.") with verified
> source–claim links.
