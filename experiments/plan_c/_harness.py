"""Shared harness for the PLAN C de-risking experiments (CLAUDE.md §6; plans/PLAN_C0*).

Clean two-population split, NO migration/admixture — so every cross-population coalescence must be at
or above T_split and the true ARG scores exactly 0 impossible ones below it. Committed gate evidence
(see README.md); reused by e1_coancestry.py, e2_surgery.py, reweight.py.

All metrics operate on a per-marginal-tree parent/children/time representation extracted from tskit, so
surgically-modified topologies (which are not valid tree sequences) can still be scored.
"""
from __future__ import annotations
import numpy as np
import msprime
import tskit
from scipy.linalg import expm

NULL = tskit.NULL


def clean_split_ts(T_split, Ne=1e4, n=10, L=2e5, r=1e-8, seed=1):
    """msprime two-pop clean split (A, B → ANC at T_split), no migration; n haploid samples per pop."""
    d = msprime.Demography()
    for p in ("A", "B", "ANC"):
        d.add_population(name=p, initial_size=Ne)
    d.add_population_split(time=T_split, derived=["A", "B"], ancestral="ANC")
    return msprime.sim_ancestry(
        samples=[msprime.SampleSet(n, population="A", ploidy=1),
                 msprime.SampleSet(n, population="B", ploidy=1)],
        demography=d, sequence_length=L, recombination_rate=r, random_seed=seed)


def pop_of_samples(ts, n):
    """{sample_id: 0/1} for the first-n-A, next-n-B convention (order preserved through SINGER/tsinfer)."""
    return {int(s): (0 if int(s) < n else 1) for s in ts.samples()}


def extract(tree, node_time):
    """(parent, children, time) dicts over the nodes of one marginal tree."""
    par, ch, tm = {}, {}, {}
    for u in tree.nodes():
        par[u] = tree.parent(u)
        ch[u] = list(tree.children(u))
        tm[u] = float(node_time[u])
    return par, ch, tm


def roots_of(par):
    return [u for u in par if par[u] == NULL]


# --- ancestry (deme) probabilities ---------------------------------------------------------------

def descendant_pops(ch, roots, samples, is_pop):
    """comp[node] = np.array([#A, #B]) among the node's descendant samples (hard-label composition)."""
    comp = {}
    def rec(u):
        if not ch.get(u):
            v = np.zeros(2)
            if u in samples:
                v[is_pop[u]] = 1.0
            comp[u] = v
            return v
        v = np.zeros(2)
        for c in ch[u]:
            v = v + rec(c)
        comp[u] = v
        return v
    for rt in roots:
        rec(rt)
    return comp


def a_of(comp, u):
    s = comp[u].sum()
    return comp[u][0] / s if s > 0 else 0.5


def coanc(comp, x, y):
    """Co-ancestry (same-deme probability) of two lineages from their descendant composition."""
    ax, ay = a_of(comp, x), a_of(comp, y)
    return ax * ay + (1 - ax) * (1 - ay)


def crossdeme(comp, x, y):
    """The merge of x and y unites A-carrying and B-carrying subtrees."""
    return bool((comp[x][0] > 0 and comp[y][1] > 0) or (comp[x][1] > 0 and comp[y][0] > 0))


def inside_messages(ch, roots, samples, is_pop, Q, tm):
    """CTMC inside message L[node] = P(descendants | deme at node), under generator Q (2-state).

    Faithful to the build's ancestry-probability (E1 uses this); descendant_pops is the hard-label proxy.
    """
    Pcache = {}
    def P(dt):
        k = round(dt, 6)
        if k not in Pcache:
            Pcache[k] = expm(Q * max(dt, 0.0))
        return Pcache[k]
    L = {}
    def rec(u):
        if not ch.get(u):
            v = np.zeros(2)
            v[is_pop[u]] = 1.0 if u in samples else 0.5
            if u not in samples:
                v[:] = 0.5
            L[u] = v
            return v
        v = np.ones(2)
        for c in ch[u]:
            v = v * (P(tm[u] - tm[c]) @ rec(c))
        s = v.sum()
        L[u] = v / s if s > 0 else np.ones(2) / 2
        return L[u]
    for rt in roots:
        rec(rt)
    return L, P


# --- mutation data / parsimony (for the E2.5 likelihood arrest) -----------------------------------

def site_carriers(tsm):
    """{position: frozenset(derived-allele sample ids)} — the genotype data, tree-independent."""
    out = {}
    samples = [int(s) for s in tsm.samples()]
    for v in tsm.variants():
        out[float(v.site.position)] = frozenset(int(s) for s, g in zip(samples, v.genotypes) if g)
    return out


def fitch_cost(ch, roots, carriers):
    """Min number of 0/1 mutations to explain one site (its derived-carrier set) on the topology."""
    cost = 0
    def rec(u):
        nonlocal cost
        if not ch.get(u):
            return {1} if u in carriers else {0}
        inter = None
        uni = set()
        for c in ch[u]:
            s = rec(c)
            uni |= s
            inter = s if inter is None else (inter & s)
        if inter:
            return inter
        cost += 1
        return uni
    for rt in roots:
        rec(rt)
    return cost


def parsimony(par, ch, carrier_list):
    """Total parsimony (sum over sites) of the topology given a list of carrier sets."""
    rts = roots_of(par)
    return sum(fitch_cost(ch, rts, c) for c in carrier_list)


# --- topology metrics ----------------------------------------------------------------------------

def mrca_time(par, tm, i, j):
    anc = {}
    u = i
    while u != NULL:
        anc[u] = tm[u]
        u = par[u]
    u = j
    while u != NULL:
        if u in anc:
            return tm[u]
        u = par[u]
    return None


def pull_rate(par, tm, samples, is_pop):
    """Fraction of samples whose nearest neighbour (min TMRCA) is the wrong deme (span-unweighted)."""
    cnt = pl = 0
    for i in samples:
        ns = no = np.inf
        for j in samples:
            if j == i:
                continue
            t = mrca_time(par, tm, i, j)
            if t is None:
                continue
            if is_pop[j] == is_pop[i]:
                ns = min(ns, t)
            else:
                no = min(no, t)
        cnt += 1
        if no < ns:
            pl += 1
    return pl / cnt if cnt else np.nan


# --- SPR surgery (E2 unconstrained; E2.5 = pass an `accept` gate) ---------------------------------

def _apply_spr(par, ch, tm, u, c, a):
    """Detach child c from merge u, reconnect u's other child to u's old parent, regraft u above a."""
    p_old = par[u]
    c_other = [x for x in ch[u] if x != c][0]
    if p_old != NULL:
        ch[p_old] = [x for x in ch[p_old] if x != u] + [c_other]
    par[c_other] = p_old
    pa = par[a]
    ch[pa] = [x for x in ch[pa] if x != a] + [u]
    par[u] = pa
    par[a] = u
    ch[u] = [c, a]


def _subtree(ch, root):
    out, stack = set(), [root]
    while stack:
        v = stack.pop()
        out.add(v)
        stack += ch.get(v, [])
    return out


def surgery(par, ch, tm, samples, is_pop, T_split, budget, accept=None):
    """Greedy co-ancestry SPR on below-split cross-deme merges.

    Each iteration: rank co-ancestry-improving regrafts by gain; apply the best one whose `accept`
    returns True (trying next-best if rejected). ``accept(cur_state, cand_state) -> bool`` gates each
    move, where each state is the tuple ``(par, ch, tm)`` (None = always accept, i.e. E2). Mutates
    par/ch/tm in place; returns the number of moves applied.
    """
    moves = 0
    for _ in range(budget):
        rts = roots_of(par)
        comp = descendant_pops(ch, rts, samples, is_pop)
        cands = []  # (gain, u, c, a)
        for u in list(par):
            if len(ch.get(u, [])) != 2 or tm[u] >= T_split:
                continue
            c1, c2 = ch[u]
            if not crossdeme(comp, c1, c2):
                continue
            for c, sib in ((c1, c2), (c2, c1)):
                cur = coanc(comp, c, sib)
                bad = _subtree(ch, c) | {u}
                for v in par:
                    if v in bad or v == sib or par[v] == NULL:
                        continue
                    if not (tm[v] <= tm[u] < tm[par[v]]):
                        continue
                    g = coanc(comp, c, v) - cur
                    if g > 1e-9:
                        cands.append((g, u, c, v))
        cands.sort(key=lambda t: -t[0])
        applied = False
        for _g, u, c, a in cands:
            par2, ch2, tm2 = dict(par), {k: list(v) for k, v in ch.items()}, dict(tm)
            _apply_spr(par2, ch2, tm2, u, c, a)
            if accept is None or accept((par, ch, tm), (par2, ch2, tm2)):
                par.clear(); par.update(par2)
                ch.clear(); ch.update(ch2)
                tm.clear(); tm.update(tm2)
                moves += 1
                applied = True
                break
        if not applied:
            break
    return moves


# --- confidence interval helper ------------------------------------------------------------------

def mean_ci(xs, alpha=0.05):
    """Mean and half-width of a two-sided (1-alpha) CI, using the **t** quantile.

    These gates run at n=5-6 seeds with the SD estimated from the same handful of points, so the
    normal quantile (z=1.96) is wrong: it understates the half-width by ~42% at n=5 and ~31% at
    n=6. Every PLAN C CI published before 2026-07-17 used z and is correspondingly too narrow.
    """
    from scipy import stats
    xs = np.asarray([x for x in xs if x == x], float)
    if len(xs) == 0:
        return float("nan"), float("nan")
    m = float(xs.mean())
    if len(xs) < 2:
        return m, 0.0
    se = float(xs.std(ddof=1) / np.sqrt(len(xs)))
    return m, float(stats.t.ppf(1 - alpha / 2, len(xs) - 1) * se)
