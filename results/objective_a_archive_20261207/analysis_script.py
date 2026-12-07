#!/usr/bin/env python
"""Reproducible Objective A domain-shift analysis for corrected NADiP corpora."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import _boot  # noqa: F401
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.data.schema import CHANNELS, DATASET_ID, OFFSETS

def psi(source, target, bins=10):
    source=np.asarray(source,float); target=np.asarray(target,float)
    source=source[np.isfinite(source)]; target=target[np.isfinite(target)]
    if len(source)<2 or len(target)<2: return float("nan")
    edges=np.unique(np.quantile(source,np.linspace(0,1,bins+1)))
    if len(edges)<3: return 0.0 if np.allclose(np.mean(source),np.mean(target)) else float("nan")
    edges[0],edges[-1]=-np.inf,np.inf
    ps,_=np.histogram(source,bins=edges); pt,_=np.histogram(target,bins=edges)
    ps=(ps+.5)/(ps.sum()+.5*len(ps)); pt=(pt+.5)/(pt.sum()+.5*len(pt))
    return float(np.sum((pt-ps)*np.log(pt/ps)))

def bh_adjust(pvalues):
    p=np.asarray(pvalues,float); out=np.full(p.shape,np.nan)
    valid=np.flatnonzero(np.isfinite(p))
    if not len(valid): return out
    order=valid[np.argsort(p[valid])]
    ranked=p[order]*len(order)/np.arange(1,len(order)+1)
    out[order]=np.minimum(np.minimum.accumulate(ranked[::-1])[::-1],1.0)
    return out

def window_features(x):
    """Per-window channel mean, SD, q10, q90 and linear trend."""
    n,t,c=x.shape
    with np.errstate(invalid="ignore",divide="ignore"):
        mean=np.nanmean(x,axis=1); sd=np.nanstd(x,axis=1)
        q10=np.nanpercentile(x,10,axis=1); q90=np.nanpercentile(x,90,axis=1)
        time=np.linspace(-1,1,t,dtype=np.float64)
        centred=x.astype(np.float64)-np.nanmean(x,axis=1,keepdims=True)
        trend=np.nanmean(centred*time[None,:,None],axis=1)/max(np.mean(time**2),1e-12)
    return np.nan_to_num(np.concatenate([mean,sd,q10,q90,trend],axis=1),
                         nan=0,posinf=0,neginf=0).astype(np.float32)

def group_means(features, groups):
    frame=pd.DataFrame(features); frame["_group"]=np.asarray(groups).astype(str)
    grouped=frame.groupby("_group",sort=True).mean(numeric_only=True)
    return grouped.index.to_numpy(),grouped.to_numpy(dtype=np.float32)

def paired_mmd(source,target,permutations,seed,max_groups=0):
    """RBF-MMD with paired group swaps; max_groups=0 uses every matched group."""
    source=np.asarray(source,dtype=np.float64)
    target=np.asarray(target,dtype=np.float64)
    if source.ndim!=2 or target.ndim!=2 or source.shape!=target.shape:
        raise ValueError("paired MMD requires equally shaped 2-D source/target group matrices")
    n_available=len(source)
    if n_available<8:
        return {"mmd2":float("nan"),"pvalue":float("nan"),"n_groups":int(n_available),
                "n_groups_available":int(n_available),"reason":"fewer than eight paired groups"}
    if permutations<1:
        raise ValueError("permutations must be positive")
    if max_groups<0 or (0<max_groups<8):
        raise ValueError("max_groups must be zero (unlimited) or at least eight")
    rng=np.random.default_rng(seed)
    if max_groups and n_available>max_groups:
        ix=np.sort(rng.choice(n_available,max_groups,replace=False))
        source,target=source[ix],target[ix]
    n=len(source)
    pooled=np.vstack([source,target])
    d=cdist(pooled,pooled,"sqeuclidean")
    positive=d[d>0]
    bandwidth=max(float(np.median(positive)) if len(positive) else 1.0,1e-12)
    k=np.exp(-d/(2*bandwidth))
    # Under paired swaps, each group's orientation receives a sign. The
    # statistic is s.T @ D @ s / n^2, D=Kss+Ktt-Kst-Kts.
    d_kernel=k[:n,:n]+k[n:,n:]-k[:n,n:]-k[n:,:n]
    observed=max(0.0,float(d_kernel.sum()/(n*n)))
    exceed=0
    batch_size=64
    for start in range(0,permutations,batch_size):
        count=min(batch_size,permutations-start)
        signs=np.where(rng.random((count,n))<.5,-1.0,1.0)
        values=np.einsum("bi,ij,bj->b",signs,d_kernel,signs,optimize=True)/(n*n)
        exceed+=int(np.count_nonzero(values>=observed-1e-12))
    return {"mmd2":observed,"pvalue":float((exceed+1)/(permutations+1)),
            "n_groups":int(n),"n_groups_available":int(n_available),
            "n_groups_sampled":int(n),"max_groups":int(max_groups),
            "permutations":int(permutations),
            "kernel":"RBF; median squared-distance bandwidth; paired group swaps"}

def grouped_auc(source,target,common,seed):
    n=len(common); x=np.vstack([source,target])
    y=np.r_[np.zeros(n,dtype=np.int8),np.ones(n,dtype=np.int8)]
    groups=np.r_[common,common].astype(str); aucs=[]
    splitter=GroupShuffleSplit(n_splits=5,test_size=.25,random_state=seed)
    for tr,te in splitter.split(x,y,groups=groups):
        model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced"))
        model.fit(x[tr],y[tr])
        aucs.append(float(roc_auc_score(y[te],model.predict_proba(x[te])[:,1])))
    return {"auc_mean":float(np.mean(aucs)),"auc_sd":float(np.std(aucs,ddof=1)) if len(aucs)>1 else float("nan"),
            "valid_group_splits":len(aucs),"n_paired_groups":n,
            "interpretation":"0.5 indicates chance-level domain discrimination; larger values indicate separability"}

def analyse(arrays,meta,dataset,permutations,seed,mmd_max_groups):
    did=DATASET_ID[dataset]; offset=OFFSETS[dataset]; names=[n for n,_ in CHANNELS[dataset]]; c=len(names)
    mask=(arrays["dataset"]==did)&(arrays["split"]==0)&np.isin(arrays["domain"],[0,1])
    rows=np.flatnonzero(mask)
    if not len(rows): return [],{"dataset":dataset,"status":"not_present_in_corpus"}
    x=arrays["X"][rows,:,offset:offset+c].astype(np.float32)
    domain=arrays["domain"][rows].astype(np.int8); groups=arrays["group"][rows].astype(str)
    sm,tm=domain==0,domain==1
    if not sm.any() or not tm.any():
        return [],{"dataset":dataset,"status":"no_source_target_pair","n_source":int(sm.sum()),"n_target":int(tm.sum())}
    wm=np.nanmean(x,axis=1); feature_rows=[]; pvals=[]
    for j,name in enumerate(names):
        s=wm[sm,j]; t=wm[tm,j]; s=s[np.isfinite(s)]; t=t[np.isfinite(t)]
        if len(s)<2 or len(t)<2: continue
        ks=ks_2samp(s,t,alternative="two-sided",method="auto")
        feature_rows.append({"dataset":dataset,"channel":name,"statistic":"window_mean",
            "n_source_windows":len(s),"n_target_windows":len(t),"ks_statistic":float(ks.statistic),
            "ks_pvalue_unadjusted":float(ks.pvalue),"wasserstein1":float(wasserstein_distance(s,t)),"psi":psi(s,t)})
        pvals.append(float(ks.pvalue))
    for row,q in zip(feature_rows,bh_adjust(pvals)): row["ks_qvalue_bh"]=float(q)
    reprs=window_features(x)
    sid,sv=group_means(reprs[sm],groups[sm]); tid,tv=group_means(reprs[tm],groups[tm])
    common=np.asarray(sorted(set(sid)&set(tid)),dtype=str)
    if len(common)<8:
        return feature_rows,{"dataset":dataset,"status":"insufficient_common_groups","n_common_groups":len(common)}
    s_map={g:v for g,v in zip(sid,sv)}; t_map={g:v for g,v in zip(tid,tv)}
    sg=np.stack([s_map[g] for g in common]); tg=np.stack([t_map[g] for g in common])
    dm=meta.get("datasets",{}).get(dataset,{})
    result={"dataset":dataset,"status":"ok","n_source_windows":int(sm.sum()),"n_target_windows":int(tm.sum()),
        "n_common_groups":len(common),"n_features_in_representation":int(sg.shape[1]),
        "mmd":paired_mmd(sg,tg,permutations,seed,max_groups=mmd_max_groups),"domain_classifier":grouped_auc(sg,tg,common,seed),
        "raw_missing_fraction_by_channel":dm.get("raw_missing_fraction_by_channel",{}),
        "target_stressor_rates":dm.get("stressor_rates_target",{}),
        "interpretation_guard":"Target rows are synthetic stressor-augmented benchmark views, not Nigerian operator telemetry."}
    return feature_rows,result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processed-dir",type=Path,required=True); ap.add_argument("--output-dir",type=Path,required=True)
    ap.add_argument("--datasets",nargs="+",default=["cmapss","w3"],choices=list(DATASET_ID))
    ap.add_argument("--permutations",type=int,default=1999); ap.add_argument("--mmd-max-groups",type=int,default=0,help="maximum matched groups for MMD; 0 uses all groups"); ap.add_argument("--seed",type=int,default=42)
    a=ap.parse_args()
    if a.permutations<199: ap.error("--permutations must be at least 199")
    if a.mmd_max_groups and a.mmd_max_groups<8: ap.error("--mmd-max-groups must be 0 or at least 8")
    cp=a.processed_dir/"corpus.npz"; mp=a.processed_dir/"corpus_meta.json"
    if not cp.exists() or not mp.exists(): raise FileNotFoundError(f"Expected corpus.npz and corpus_meta.json under {a.processed_dir}")
    meta=json.loads(mp.read_text()); z=np.load(cp,allow_pickle=True); arrays={k:z[k] for k in z.files}
    required={"X","domain","split","dataset","group"}
    if required-set(arrays): raise ValueError(f"Corpus missing arrays: {sorted(required-set(arrays))}")
    a.output_dir.mkdir(parents=True,exist_ok=True); all_features=[]; all_metrics=[]
    for dataset in a.datasets:
        features,metrics=analyse(arrays,meta,dataset,a.permutations,a.seed,a.mmd_max_groups)
        all_features.extend(features); all_metrics.append(metrics)
    pd.DataFrame(all_features).to_csv(a.output_dir/"feature_shift.csv",index=False)
    (a.output_dir/"multivariate_domain_shift.json").write_text(json.dumps(all_metrics,indent=2,allow_nan=True))
    missing=[]
    for dataset in a.datasets:
        dm=meta.get("datasets",{}).get(dataset,{})
        for channel,fraction in dm.get("raw_missing_fraction_by_channel",{}).items():
            missing.append({"dataset":dataset,"channel":channel,"raw_missing_fraction":fraction,
                "all_missing_series":dm.get("all_missing_series_count_by_channel",{}).get(channel)})
    pd.DataFrame(missing).to_csv(a.output_dir/"raw_missingness.csv",index=False)
    lines=["# Objective A: Domain-shift analysis","",f"- Corpus fingerprint: {meta.get('fingerprint','not recorded')}",
        "- Analysis population: source-training and target-training rows only (split=0)",
        f"- Permutations: {a.permutations}",
        f"- MMD group limit: {a.mmd_max_groups if a.mmd_max_groups else 'all matched groups'}",
        f"- Random seed: {a.seed}","",
        "## Outputs","","- feature_shift.csv: KS statistic, BH-adjusted q-value, Wasserstein-1 distance and PSI.",
        "- multivariate_domain_shift.json: paired group-level MMD permutation test and group-disjoint domain-classifier AUC.",
        "- raw_missingness.csv: raw loader missingness metadata before imputation.","",
        "## Interpretation safeguards","",
        "- Analyses are conducted separately within each dataset; unrelated channels are never pooled.",
        "- Target observations are synthetic stressor-augmented views of benchmark source windows, not Nigerian operator telemetry.",
        "- Multivariate inference uses group-level means; permutation swaps source/target labels within paired groups.",
        "- KS p-values are descriptive because multiple windows may share an equipment group; BH adjustment does not remove within-group dependence.",
        "- AI4I is static tabular data and ESPset is frequency-domain data; neither is misrepresented as a temporal series.",
        "- No RUL target is assigned to 3W, AI4I or ESPset.",
        "- Domain-classifier AUC measures distinguishability, not predictive performance or adaptation success.",
        "- These results do not establish field generalisability."]
    (a.output_dir/"domain_shift_report.md").write_text("\n".join(lines)+"\n")
    print(f"Objective A analysis written to: {a.output_dir}")
    print(f"Feature rows: {len(all_features)}; dataset summaries: {len(all_metrics)}")
    for item in all_metrics:
        print(json.dumps({"dataset":item.get("dataset"),"status":item.get("status"),
            "mmd":item.get("mmd"),"domain_classifier":item.get("domain_classifier")},default=str))

if __name__=="__main__": main()
