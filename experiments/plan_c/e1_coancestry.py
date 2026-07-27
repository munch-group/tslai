import json, os, warnings, numpy as np, msprime, tskit
from scipy.linalg import expm
from tspaint.io import singer
from tspaint.em import fit
OUT="/tmp/polg/e1e2.jsonl"

def clean_split_ts(T_split, Ne=1e4, n=10, L=2e5, r=1e-8, seed=1):
    d=msprime.Demography()
    for p in ("A","B","ANC"): d.add_population(name=p, initial_size=Ne)
    d.add_population_split(time=T_split, derived=["A","B"], ancestral="ANC")
    return msprime.sim_ancestry(
        samples=[msprime.SampleSet(n,population="A",ploidy=1),
                 msprime.SampleSet(n,population="B",ploidy=1)],
        demography=d, sequence_length=L, recombination_rate=r, random_seed=seed)

def analyze(g, is_pop, T_split, Q):
    """E1 (co-ancestry discrimination) + E2 (reachability) over one ARG.
    is_pop: dict sample-> 0/1 (A/B). Q: fitted 2x2 generator. Returns accumulators."""
    n=2  # demes
    node_time=g.tables.nodes.time
    Pcache={}
    def P(dt):
        k=round(dt,6)
        if k not in Pcache: Pcache[k]=expm(Q*max(dt,0.0))
        return Pcache[k]
    # accumulators
    co_imp=[]; co_ok=[]; w_imp=[]; w_ok=[]      # E1: co-ancestry at impossible vs ok below-split merges
    reach=[]; bestalt=[]                          # E2: impossible merges reachable? best-alt co-ancestry
    for tree in g.trees():
        sp=tree.span
        if sp<=0: continue
        # up-pass inside messages L[node] (P(descendants|deme at node)); + descendant deme-set mask
        L={}; demes={}
        for u in tree.nodes(order="postorder"):
            if tree.is_leaf(u):
                d0=is_pop[u]; v=np.zeros(2); v[d0]=1.0; L[u]=v; demes[u]=(1<<d0)
            else:
                vec=np.ones(2); dm=0
                for c in tree.children(u):
                    dt=node_time[u]-node_time[c]
                    vec=vec*(P(dt)@L[c]); dm|=demes[c]
                s=vec.sum(); L[u]=vec/s if s>0 else np.ones(2)/2; demes[u]=dm
        # deme-prob of a lineage v propagated up to absolute time t
        def a_at(v,t):
            x=P(t-node_time[v])@L[v]; s=x.sum(); return x/s if s>0 else np.ones(2)/2
        # extant lineages crossing time t (non-root edges spanning t)
        def extant(t):
            out=[]
            for v in tree.nodes():
                p=tree.parent(v)
                if p!=tskit.NULL and node_time[v]<=t<node_time[p]: out.append(v)
            return out
        for u in tree.nodes():
            ch=tree.children(u)
            if len(ch)!=2: continue                  # coalescent trees are binary
            c1,c2=ch; tu=node_time[u]
            a1=a_at(c1,tu); a2=a_at(c2,tu)
            co=float(a1@a2)
            cross = (demes[c1] & ~demes[c2]) and (demes[c2] & ~demes[c1])  # subtrees span different demes
            cross = bool((demes[c1]|demes[c2])==3 and demes[c1]!=demes[c2] or (demes[c1]==3 or demes[c2]==3) and cross)
            # simpler robust cross-deme: the merge unites A-carrying and B-carrying subtrees
            cross = bool((demes[c1]&1 and demes[c2]&2) or (demes[c1]&2 and demes[c2]&1))
            if tu<T_split:
                if cross: co_imp.append(co); w_imp.append(sp)
                else:     co_ok.append(co);  w_ok.append(sp)
                if cross:
                    # E2 reachability: does a same-deme alternative exist at tu for either child?
                    ext=[v for v in extant(tu) if v not in (c1,c2)]
                    best=0.0
                    for (cc,) in [(c1,),(c2,)]:
                        acc=a_at(cc,tu)
                        for e in ext:
                            best=max(best, float(acc@a_at(e,tu)))
                    bestalt.append(best); reach.append(1.0 if best>0.5 else 0.0)
    return dict(co_imp=co_imp,co_ok=co_ok,w_imp=w_imp,w_ok=w_ok,reach=reach,bestalt=bestalt)

def auc(pos, neg):
    """P(neg co-ancestry > pos co-ancestry): 'ok' should have HIGHER co-ancestry than 'impossible',
    so we score whether low co-ancestry predicts impossible -> AUC of (-co) classifying impossible."""
    pos=np.asarray(pos); neg=np.asarray(neg)
    if len(pos)==0 or len(neg)==0: return float('nan')
    # AUC that 'impossible' has LOWER co-ancestry than 'ok'
    c=0; t=0
    for p in pos:
        c+=np.sum(p<neg)+0.5*np.sum(p==neg); t+=len(neg)
    return c/t

def main():
    mu=1.2e-8; Ne=1e4; n=10; L=2e5; r=1e-8
    for T_split in [10000.0,20000.0]:
        for seed in [1,2]:
            ts=clean_split_ts(T_split,Ne=Ne,n=n,L=L,r=r,seed=seed)
            is_pop={s:(0 if s<n else 1) for s in range(2*n)}; labels=dict(is_pop)
            tsm=msprime.sim_mutations(ts,rate=mu,random_seed=seed)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ens=singer(tsm,_Ne=Ne,_m=mu,_r=r,ts=8,mcmc_step=30,mcmc_burnin=60,_seed=seed,polegon=False)
                ens=ens if isinstance(ens,list) else [ens]
                fp=fit(ens,[labels]*len(ens),K=2,estimate_pi=False,max_iter=6,n_jobs=1)
            CI=[];CO=[];WI=[];WO=[];R=[];BA=[]
            for gg in ens:
                a=analyze(gg,is_pop,T_split,fp.Q)
                CI+=a['co_imp'];CO+=a['co_ok'];WI+=a['w_imp'];WO+=a['w_ok'];R+=a['reach'];BA+=a['bestalt']
            CI=np.array(CI);CO=np.array(CO);WI=np.array(WI);WO=np.array(WO)
            mi=float(np.average(CI,weights=WI)) if len(CI) else float('nan')
            mo=float(np.average(CO,weights=WO)) if len(CO) else float('nan')
            A=auc(CI,CO)
            recall=float(np.mean(CI<0.5)) if len(CI) else float('nan')     # impossible flagged low
            falseflag=float(np.mean(CO<0.5)) if len(CO) else float('nan')  # ok wrongly flagged low
            rf=float(np.mean(R)) if R else float('nan'); mba=float(np.mean(BA)) if BA else float('nan')
            row=dict(T_split=T_split,seed=seed,n_imp=len(CI),n_ok=len(CO),
                     co_impossible=mi,co_ok=mo,auc=A,recall_lt0p5=recall,ok_flag_lt0p5=falseflag,
                     reach_frac=rf,mean_best_alt=mba)
            with open(OUT,"a") as f: f.write(json.dumps(row)+"\n")
            print(f"T={T_split:.0f} s={seed} | E1: co-ancestry impossible={mi:.3f} ok={mo:.3f} AUC={A:.3f} "
                  f"(recall<.5={recall:.2f}, ok-falseflag<.5={falseflag:.2f}) n_imp={len(CI)} | "
                  f"E2: reachable={rf:.2f} best-alt={mba:.3f}",flush=True)
    rows=[json.loads(l) for l in open(OUT) if l.strip()]
    m=lambda k:float(np.nanmean([r[k] for r in rows]))
    print("\n===== E1 + E2 (mean over conditions) =====")
    print(f"E1 co-ancestry: impossible {m('co_impossible'):.3f} vs ok {m('co_ok'):.3f} | AUC {m('auc'):.3f} "
          f"| impossible recall<0.5 {m('recall_lt0p5'):.2f} | ok false-flag<0.5 {m('ok_flag_lt0p5'):.2f}")
    print(f"E2 reachability: {m('reach_frac'):.2f} of impossible merges have a same-deme alternative "
          f"available (mean best-alt co-ancestry {m('mean_best_alt'):.3f})")

if __name__=="__main__": main()
