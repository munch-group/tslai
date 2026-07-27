import json, numpy as np, msprime, tskit
from tspaint.io import singer, tsinfer as tsinfer_fe
from tspaint.io_singer import polegon

def clean_split_ts(T_split, Ne=1e4, n=10, L=2e5, r=1e-8, seed=1):
    d = msprime.Demography()
    d.add_population(name="A", initial_size=Ne)
    d.add_population(name="B", initial_size=Ne)
    d.add_population(name="ANC", initial_size=Ne)
    d.add_population_split(time=T_split, derived=["A","B"], ancestral="ANC")
    return msprime.sim_ancestry(
        samples=[msprime.SampleSet(n, population="A", ploidy=1),
                 msprime.SampleSet(n, population="B", ploidy=1)],
        demography=d, sequence_length=L, recombination_rate=r, random_seed=seed)

def cross_pop_pair_frac(ts, isA, isB, T_split):
    """span-weighted fraction of A-B sample pairs with local TMRCA < T_split (true ARG => 0).
    A pair with no common ancestor in a (forest) local tree has TMRCA=inf -> not young."""
    A=[s for s in ts.samples() if isA.get(s)]; B=[s for s in ts.samples() if isB.get(s)]
    tot=0.0; young=0.0
    for tree in ts.trees():
        sp=tree.span
        if sp<=0: continue
        for a in A:
            for b in B:
                tot+=sp
                m=tree.mrca(a,b)
                if m != tskit.NULL and tree.time(m) < T_split: young+=sp
    return young/tot if tot else float('nan')

def cross_pop_node_frac(ts, isA, isB, T_split):
    """span-weighted fraction of below-split coalescence NODES that are cross-population (true=>0)."""
    below=0.0; cross=0.0
    for tree in ts.trees():
        sp=tree.span
        if sp<=0: continue
        mask={}
        for u in tree.nodes(order="postorder"):
            if tree.is_leaf(u):
                mask[u]=1 if isA.get(u) else (2 if isB.get(u) else 0)
            else:
                m=0
                for c in tree.children(u): m|=mask[c]
                mask[u]=m
                if tree.time(u) < T_split:
                    below+=sp
                    if mask[u]==3: cross+=sp
    return cross/below if below else float('nan')

def main():
    mu=1.2e-8; Ne=1e4; n=10; L=2e5; r=1e-8
    out=[]
    for T_split in [4000.0, 10000.0, 20000.0]:
        ts=clean_split_ts(T_split, Ne=Ne, n=n, L=L, r=r, seed=1)
        isA={s:(s<n) for s in range(2*n)}; isB={s:(s>=n) for s in range(2*n)}
        tsm=msprime.sim_mutations(ts, rate=mu, random_seed=1)
        row={"T_split":T_split, "sites":int(tsm.num_sites)}
        row["true_pair"]=cross_pop_pair_frac(ts, isA, isB, T_split)
        row["true_node"]=cross_pop_node_frac(ts, isA, isB, T_split)
        ens=singer(tsm, _Ne=Ne, _m=mu, _r=r, ts=6, mcmc_step=20, mcmc_burnin=40, _seed=1, polegon=False)
        ens=ens if isinstance(ens,list) else [ens]
        row["singer_pair"]=float(np.mean([cross_pop_pair_frac(g,isA,isB,T_split) for g in ens]))
        row["singer_node"]=float(np.mean([cross_pop_node_frac(g,isA,isB,T_split) for g in ens]))
        rec=[polegon(g, mutation_rate=mu, num_samples=50, thin=5, scaling_rep=3) for g in ens]
        row["singerPOL_pair"]=float(np.mean([cross_pop_pair_frac(g,isA,isB,T_split) for g in rec]))
        ti=tsinfer_fe(tsm, date=True, mutation_rate=mu)
        row["tsinfer_pair"]=cross_pop_pair_frac(ti,isA,isB,T_split)
        row["tsinfer_node"]=cross_pop_node_frac(ti,isA,isB,T_split)
        out.append(row)
        print(f"T_split={T_split:.0f} sites={row['sites']} | cross-pop-pair<Tsplit: "
              f"true={row['true_pair']:.3f} SINGER={row['singer_pair']:.3f} SINGER+POL={row['singerPOL_pair']:.3f} tsinfer={row['tsinfer_pair']:.3f} "
              f"| node: true={row['true_node']:.3f} SINGER={row['singer_node']:.3f} tsinfer={row['tsinfer_node']:.3f}", flush=True)
    json.dump(out, open("/tmp/polg/crosspop.json","w"), indent=2)
    print("DONE")

if __name__=="__main__": main()
