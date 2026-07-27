import json, os, warnings, numpy as np, msprime, tskit
from tspaint.io import singer
from tspaint.em import fit, build_emissions
from tspaint.output import loo_posterior_table
OUT="/tmp/polg/link.jsonl"

def clean_split_ts(T_split, Ne=1e4, n=10, L=2e5, r=1e-8, seed=1):
    d=msprime.Demography()
    for p in ("A","B","ANC"): d.add_population(name=p, initial_size=Ne)
    d.add_population_split(time=T_split, derived=["A","B"], ancestral="ANC")
    return msprime.sim_ancestry(
        samples=[msprime.SampleSet(n,population="A",ploidy=1),
                 msprime.SampleSet(n,population="B",ploidy=1)],
        demography=d, sequence_length=L, recombination_rate=r, random_seed=seed)

def step_call(segs, x):
    for (l,r,c) in segs:
        if l<=x<r: return c
    return segs[-1][2]

def analyze(g, pop_of, T_split, labels):
    res=fit(g, labels, K=2, estimate_pi=False, max_iter=6, n_jobs=1)   # serial: no process pool
    em=build_emissions(g, labels, res.w, res.pi)
    loo=loo_posterior_table(g, res.Q, res.pi, em, focal=list(g.samples()))
    call={s:[(seg.left,seg.right,int(np.argmax(seg.posterior))) for seg in segs] for s,segs in loo.items()}
    samples=list(g.samples())
    tot=mis=0.0; pull=pullmis=nopull=nopullmis=0.0
    xtot=xyoung=0.0
    for tree in g.trees():
        sp=tree.span; 
        if sp<=0: continue
        mid=(tree.interval[0]+tree.interval[1])/2.0
        # per-sample nearest same/opposite-pop TMRCA
        tm={}
        for i in samples:
            for j in samples:
                if j<=i: continue
                m=tree.mrca(i,j)
                tm[(i,j)]=None if m==tskit.NULL else tree.time(m)
        for i in samples:
            pi_pop=pop_of[i]; nn_same=np.inf; nn_opp=np.inf
            for j in samples:
                if j==i: continue
                t=tm[(min(i,j),max(i,j))]
                if t is None: continue
                if pop_of[j]==pi_pop: nn_same=min(nn_same,t)
                else:
                    nn_opp=min(nn_opp,t)
                    xtot+=sp
                    if t<T_split: xyoung+=sp
            p=nn_opp<nn_same                 # topology pulls i toward the wrong population
            m=step_call(call[i],mid)!=pi_pop  # LOO mis-paints i
            tot+=sp; mis+=sp*m
            if p: pull+=sp; pullmis+=sp*m
            else: nopull+=sp; nopullmis+=sp*m
    return dict(mispaint=mis/tot if tot else np.nan,
                crosspop_pair=xyoung/xtot if xtot else np.nan,
                P_mis_given_pull=pullmis/pull if pull else np.nan,
                P_mis_given_nopull=nopullmis/nopull if nopull else np.nan,
                frac_mis_at_pull=pullmis/mis if mis else np.nan,
                pull_frac=pull/tot if tot else np.nan)

def done():
    s=set()
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.strip(): r=json.loads(l); s.add((r["T_split"],r["seed"]))
    return s

def main():
    mu=1.2e-8; Ne=1e4; n=10; L=2e5; r=1e-8
    seen=done()
    for T_split in [4000.0,10000.0,20000.0]:
        for seed in [1,2,3]:
            if (T_split,seed) in seen: print(f"skip {T_split:.0f}/{seed}",flush=True); continue
            ts=clean_split_ts(T_split,Ne=Ne,n=n,L=L,r=r,seed=seed)
            pop_of={s:(0 if s<n else 1) for s in range(2*n)}
            labels={s:pop_of[s] for s in range(2*n)}
            tsm=msprime.sim_mutations(ts,rate=mu,random_seed=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tr=analyze(ts,pop_of,T_split,labels)          # true ARG baseline
                ens=singer(tsm,_Ne=Ne,_m=mu,_r=r,ts=6,mcmc_step=20,mcmc_burnin=40,_seed=seed,polegon=False)
                ens=ens if isinstance(ens,list) else [ens]
                sg=[analyze(g,pop_of,T_split,labels) for g in ens]
            agg=lambda k: float(np.mean([x[k] for x in sg]))
            row=dict(T_split=T_split, seed=seed, sites=int(tsm.num_sites),
                     true_mispaint=tr["mispaint"], true_crosspop=tr["crosspop_pair"],
                     singer_mispaint=agg("mispaint"), singer_crosspop=agg("crosspop_pair"),
                     singer_Pmis_pull=agg("P_mis_given_pull"), singer_Pmis_nopull=agg("P_mis_given_nopull"),
                     singer_frac_mis_at_pull=agg("frac_mis_at_pull"), singer_pull_frac=agg("pull_frac"))
            with open(OUT,"a") as f: f.write(json.dumps(row)+"\n")
            print(f"T={T_split:.0f} s={seed} sites={row['sites']} | mispaint true={row['true_mispaint']:.3f} "
                  f"SINGER={row['singer_mispaint']:.3f} | crosspop SINGER={row['singer_crosspop']:.3f} | "
                  f"P(mis|pull)={row['singer_Pmis_pull']:.3f} P(mis|nopull)={row['singer_Pmis_nopull']:.3f} "
                  f"frac_mis@pull={row['singer_frac_mis_at_pull']:.3f}",flush=True)
    rows=[json.loads(l) for l in open(OUT) if l.strip()]
    m=lambda k:float(np.nanmean([r[k] for r in rows]))
    xs=np.array([r["singer_crosspop"] for r in rows]); ys=np.array([r["singer_mispaint"] for r in rows])
    corr=float(np.corrcoef(xs,ys)[0,1]) if len(rows)>2 else float('nan')
    print("\n===== LINKAGE (clean 2-pop split, no admixture; SINGER ensemble; 3 seeds x 3 depths) =====")
    print(f"true ARG: mispaint {m('true_mispaint'):.3f}  crosspop {m('true_crosspop'):.3f}")
    print(f"SINGER  : mispaint {m('singer_mispaint'):.3f}  crosspop {m('singer_crosspop'):.3f}")
    print(f"per-locus: P(mispaint | topology-pull) {m('singer_Pmis_pull'):.3f}  vs P(mispaint | no-pull) {m('singer_Pmis_nopull'):.3f}")
    print(f"fraction of mis-paint mass at pull loci: {m('singer_frac_mis_at_pull'):.3f}  (pull covers {m('singer_pull_frac'):.3f} of genome-samples)")
    print(f"corr(crosspop_rate, mispaint_rate) across {len(rows)} conditions: {corr:.3f}")

if __name__=="__main__": main()
