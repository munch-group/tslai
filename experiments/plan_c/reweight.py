import json, os, warnings, numpy as np, msprime, tskit
from tspaint.io import singer
from tspaint.em import fit, build_emissions
from tspaint.accumulate import accumulate_sufficient_statistics
from tspaint.output import loo_posterior_table
OUT="/tmp/polg/reweight.jsonl"

def clean_split_ts(T_split, Ne=1e4, n=10, L=2e5, r=1e-8, seed=1):
    d=msprime.Demography()
    for p in ("A","B","ANC"): d.add_population(name=p, initial_size=Ne)
    d.add_population_split(time=T_split, derived=["A","B"], ancestral="ANC")
    return msprime.sim_ancestry(
        samples=[msprime.SampleSet(n,population="A",ploidy=1),
                 msprime.SampleSet(n,population="B",ploidy=1)],
        demography=d, sequence_length=L, recombination_rate=r, random_seed=seed)

def step_call(segs,x):
    for (l,r,c) in segs:
        if l<=x<r: return c
    return segs[-1][2]

def pull_and_mispaint(g, pop_of, T_split, labels, Q, pi, w):
    """topology pull-rate (theta-free) and LOO mis-paint rate (with Q,pi,w), span-weighted."""
    em=build_emissions(g,labels,w,pi)
    loo=loo_posterior_table(g,Q,pi,em,focal=list(g.samples()))
    call={s:[(seg.left,seg.right,int(np.argmax(seg.posterior))) for seg in segs] for s,segs in loo.items()}
    samples=list(g.samples()); tot=pull=mis=0.0
    for tree in g.trees():
        sp=tree.span
        if sp<=0: continue
        mid=(tree.interval[0]+tree.interval[1])/2.0
        tm={}
        for i in samples:
            for j in samples:
                if j<=i: continue
                m=tree.mrca(i,j); tm[(i,j)]=None if m==tskit.NULL else tree.time(m)
        for i in samples:
            ip=pop_of[i]; ns=np.inf; no=np.inf
            for j in samples:
                if j==i: continue
                t=tm[(min(i,j),max(i,j))]
                if t is None: continue
                if pop_of[j]==ip: ns=min(ns,t)
                else: no=min(no,t)
            p=no<ns
            tot+=sp
            if p: pull+=sp
            if step_call(call[i],mid)!=ip: mis+=sp
    return pull/tot, mis/tot

def loglik(g, labels, Q, pi, w):
    ss=accumulate_sufficient_statistics(g,Q,pi,build_emissions(g,labels,w,pi),labels=labels)
    return float(ss.loglik)

def ess(wts):
    wts=np.asarray(wts); return float((wts.sum()**2)/np.sum(wts**2))

def done():
    s=set()
    if os.path.exists(OUT):
        for l in open(OUT):
            if l.strip(): r=json.loads(l); s.add((r["T_split"],r["seed"]))
    return s

def main():
    mu=1.2e-8; Ne=1e4; n=10; L=2e5; r=1e-8; seen=done()
    for T_split in [10000.0,20000.0]:
        for seed in [1,2]:
            if (T_split,seed) in seen: print(f"skip {T_split:.0f}/{seed}",flush=True); continue
            ts=clean_split_ts(T_split,Ne=Ne,n=n,L=L,r=r,seed=seed)
            pop_of={s:(0 if s<n else 1) for s in range(2*n)}; labels=dict(pop_of)
            tsm=msprime.sim_mutations(ts,rate=mu,random_seed=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ens=singer(tsm,_Ne=Ne,_m=mu,_r=r,ts=24,mcmc_step=50,mcmc_burnin=100,_seed=seed,polegon=False)
                ens=ens if isinstance(ens,list) else [ens]
                fp=fit(ens,[labels]*len(ens),K=2,estimate_pi=False,max_iter=6,n_jobs=1)   # pooled theta
                ft=fit(ts,labels,K=2,estimate_pi=False,max_iter=6,n_jobs=1)                # idealized true theta
                # true ARG floor
                tp,tm_=pull_and_mispaint(ts,pop_of,T_split,labels,fp.Q,fp.pi,fp.w)
                pulls=[]; miss=[]; llp=[]; llt=[]
                for gg in ens:
                    p,m=pull_and_mispaint(gg,pop_of,T_split,labels,fp.Q,fp.pi,fp.w)
                    pulls.append(p); miss.append(m)
                    llp.append(loglik(gg,labels,fp.Q,fp.pi,fp.w))
                    llt.append(loglik(gg,labels,ft.Q,ft.pi,ft.w))
            pulls=np.array(pulls); miss=np.array(miss); llp=np.array(llp); llt=np.array(llt)
            def rw(ll, x):
                wg=np.exp(ll-ll.max()); wg/=wg.sum(); return float(np.sum(wg*x)), ess(wg)
            rw_pull_p,essp=rw(llp,pulls); rw_mis_p,_=rw(llp,miss)
            rw_pull_t,esst=rw(llt,pulls); rw_mis_t,_=rw(llt,miss)
            corr_p=float(np.corrcoef(llp,pulls)[0,1]); corr_t=float(np.corrcoef(llt,pulls)[0,1])
            row=dict(T_split=T_split,seed=seed,sites=int(tsm.num_sites),M=len(ens),
                     q_pooled=float(fp.Q[0,1]), q_true=float(ft.Q[0,1]),
                     true_pull=tp, true_mis=tm_,
                     naive_pull=float(pulls.mean()), naive_mis=float(miss.mean()),
                     best_pull=float(pulls[llp.argmax()]), min_pull=float(pulls.min()),
                     rw_pull_pooled=rw_pull_p, rw_mis_pooled=rw_mis_p, ess_pooled=essp,
                     rw_pull_true=rw_pull_t, rw_mis_true=rw_mis_t, ess_true=esst,
                     corr_ll_pull_pooled=corr_p, corr_ll_pull_true=corr_t)
            with open(OUT,"a") as f: f.write(json.dumps(row)+"\n")
            print(f"T={T_split:.0f} s={seed} M={row['M']} sites={row['sites']} q_pool={row['q_pooled']:.1e} q_true={row['q_true']:.1e}\n"
                  f"   pull: true={tp:.3f} naive={pulls.mean():.3f} min={pulls.min():.3f} | rw(pooledθ)={rw_pull_p:.3f}(ESS{essp:.1f}) rw(trueθ)={rw_pull_t:.3f}(ESS{esst:.1f})\n"
                  f"   corr(loglik,pull): pooledθ={corr_p:+.2f} trueθ={corr_t:+.2f}",flush=True)
    rows=[json.loads(l) for l in open(OUT) if l.strip()]
    m=lambda k:float(np.nanmean([r[k] for r in rows]))
    print("\n===== REWEIGHTING GO/NO-GO (mean over conditions) =====")
    print(f"pull: true-floor {m('true_pull'):.3f} | naive {m('naive_pull'):.3f} | min-member {m('min_pull'):.3f}")
    print(f"      reweighted pooledθ {m('rw_pull_pooled'):.3f} (ESS {m('ess_pooled'):.1f}) | reweighted trueθ {m('rw_pull_true'):.3f} (ESS {m('ess_true'):.1f})")
    print(f"discrimination corr(loglik,pull): pooledθ {m('corr_ll_pull_pooled'):+.2f} | trueθ {m('corr_ll_pull_true'):+.2f}   (want strongly NEGATIVE)")
    print(f"fitted migration q: pooledθ {m('q_pooled'):.1e} | trueθ {m('q_true'):.1e}")

if __name__=="__main__": main()
