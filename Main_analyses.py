#!/usr/bin/env python3
"""Run the main tabular analyses from the study's derived input tables.

Writes the analysis tables and the private CSVs used to generate Figures 1–3.
The model definitions are those of the verified tabular reconstruction.
MRI preprocessing and the archived network-pair models are outside this script.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE_COVARIATES = ["young", "male", "psd_first"]
FC_METRICS = ["mean_fc_z", "median_fc_z", "mean_abs_fc_z", "strength_variability_z"]
PVS_METRICS = ["total_pvs_volume_mm3", "White_Matter", "Basal_Ganglia", "Centrum_Semiovale"]
REQUIRED_INPUTS = (
    "sleep.xlsx",
    "session_condition_mapping.xlsx",
    "dwi_alps_qc_table.xlsx",
    "fc_subject_session_metrics_augmented.csv",
    "run_level_motion_global_qc.csv",
    "total_pvs_volumes_detailed.csv",
    "total_pvs_volumes_detailed(1).csv",
    "regional_pvs_analysis(1).csv",
    "regional_pvs_analysis.csv",
)


def fit(d, outcome, predictors, target, cov="HC3", groups=None):
    cols = list(dict.fromkeys([outcome,*predictors] + ([groups] if groups else [])))
    d = d[cols].dropna()
    X = np.column_stack((np.ones(len(d)), d[predictors].to_numpy(float)))
    y = d[outcome].to_numpy(float)
    n,k = X.shape
    if np.linalg.matrix_rank(X) != k:
        raise ValueError(f"Rank deficient: {outcome} {predictors}")
    inv = np.linalg.pinv(X)
    b = inv @ y
    e = y-X@b
    df = n-k
    if cov=="OLS":
        V = (e@e/df)*(inv@inv.T)
    elif cov=="HC3":
        h = np.einsum("ij,ji->i",X,inv)
        vv = inv * (e/(1-h))
        V = vv @ vv.T
    elif cov=="CR1":
        gr = pd.unique(d[groups])
        scores = np.stack([inv[:,d[groups].eq(g).to_numpy()] @ e[d[groups].eq(g).to_numpy()] for g in gr])
        V = scores.T @ scores * (len(gr)/(len(gr)-1)) * ((n-1)/(n-k))
        df = len(gr)-1
    else:
        raise ValueError(cov)
    j = 1+predictors.index(target)
    se = np.sqrt(V[j,j])
    ci = stats.t.ppf(.975,df)*se
    r2=1-np.sum(e**2)/np.sum((y-y.mean())**2)
    return dict(n=n,beta=b[j],se=se,ci_low=b[j]-ci,ci_high=b[j]+ci,p=2*stats.t.sf(abs(b[j]/se),df),
                r2=r2,adj_r2=1-(1-r2)*(n-1)/(n-k))

def bh(a):
    return stats.false_discovery_control(np.asarray(a,float),method="bh")

def contrast(v):
    n=len(v); mean=v.mean(); sd=v.std(ddof=1); se=sd/np.sqrt(n); h=stats.t.ppf(.975,n-1)*se
    return dict(n=n,mean=mean,sd=sd,ci_low=mean-h,ci_high=mean+h,p=2*stats.t.sf(abs(mean/se),n-1),dz=mean/sd)

def icc_abs(s1,s2):
    x = np.column_stack((s1,s2)); n,k=x.shape
    grand=x.mean(); rows=x.mean(axis=1); cols=x.mean(axis=0)
    msr=k*np.sum((rows-grand)**2)/(n-1)
    msc=n*np.sum((cols-grand)**2)/(k-1)
    mse=np.sum((x-rows[:,None]-cols[None,:]+grand)**2)/((n-1)*(k-1))
    return (msr-mse)/(msr+(k-1)*mse+k/n*(msc-mse))

def session(d, field="session"):
    return d[field].astype(str).str.extract(r"([12])$")[0].astype(int)

def label_sessions(frame, demographics):
    x = frame.merge(demographics[["participant_id", "Sl_cond", *BASE_COVARIATES, "BMI1", "BMI2"]],
                    on="participant_id", how="left", validate="many_to_one")
    if x.Sl_cond.isna().any():
        raise ValueError("Input includes participants without a Sl_cond mapping.")
    x["ses_num"] = session(x)
    x["psd"] = x.ses_num.eq(x.Sl_cond).astype(int)
    x["ses2"] = x.ses_num.eq(2).astype(int)
    x["interaction"] = x.psd*x.young
    return x

def pair(frame, value, demographics):
    w = frame.pivot(index="participant_id", columns="psd", values=value).dropna().rename(
        columns={0: "normal", 1: "deprived"})
    w["delta"] = w.deprived-w.normal
    return w.merge(demographics, on="participant_id", validate="one_to_one")

def qc_alps(alps):
    def flag(col):
        return alps["flag_"+col].eq("Yes")
    invalid = flag("alps_missing") | flag("alps_nonpositive") | flag("alps_lr_nonpositive") | flag("alps_extreme_gt2")
    missing = flag("missing_fa_md")
    fa_md = flag("fa_outside_0_1") | flag("md_nonpositive")
    asym = flag("alps_lr_asymmetry_gt30pct")
    reasons = np.select([invalid, missing, fa_md, asym],
                        ["invalid_alps", "missing_fa_md", "invalid_fa_md", "isolated_asymmetry"], default="included")
    if not np.array_equal(reasons=="included", alps.qc_decision_primary.eq("Include primary")):
        raise ValueError("ALPS workbook QC differs from the expected flag hierarchy.")
    return reasons, asym

def read_pvs(root):
    data = []
    for sn, total_name, regional_name in [
        (1,"total_pvs_volumes_detailed.csv","regional_pvs_analysis(1).csv"),
        (2,"total_pvs_volumes_detailed(1).csv","regional_pvs_analysis.csv"),
    ]:
        t = pd.read_csv(root/total_name).rename(columns={"pvs_volume_mm3":"total_pvs_volume_mm3"})
        r = pd.read_csv(root/regional_name)
        if not (session(t).eq(sn).all() and session(r).eq(sn).all()):
            raise ValueError("PVS exports have unexpected session labels. Check the input filenames in README.md.")
        if not np.allclose(100*r.pvs_voxels/r.region_voxels,r.pvs_density_percent,atol=1e-8,rtol=0):
            raise ValueError("Exported PVS densities disagree with the voxel denominators.")
        wide = r.pivot(index=["subject","session"], columns="region", values="pvs_density_percent").reset_index()
        data.append(t[["subject","session","total_pvs_volume_mm3"]].merge(wide,validate="one_to_one"))
    pvs = pd.concat(data,ignore_index=True).rename(columns={"subject":"participant_id"})
    return pvs[pvs.groupby("participant_id").participant_id.transform("size").eq(2)].copy()

def write(frame, path):
    frame.to_csv(path,index=False)


def write_plot_inputs(directory, participants, fc, pvs, alps, paired_fc):
    """Write the same five input formats accepted by main_figures.py for Figures 1–3."""
    directory.mkdir(parents=True, exist_ok=True)
    paired_fc = paired_fc.rename(columns={
        "AgeGroup": "age_group", "normal": "normal_sleep_z",
        "deprived": "psd_z", "delta": "delta_z",
    })
    paired_fc["age_group"] = paired_fc["age_group"].replace({"Old": "Older"})
    tables = {
        "participants.csv": participants[["participant_id", "AgeGroup", "Sl_cond"]],
        "fc_metrics.csv": fc[["participant_id", "session", "atlas", "task", *FC_METRICS]],
        "pvs_paired_sessions.csv": pvs,
        "alps_qc_approved.csv": alps[["participant_id", "alps_mean"]],
        "figure3_global_fc_change_by_age.csv": paired_fc,
    }
    for name, table in tables.items():
        write(table, directory / name)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--data-dir", type=Path, default=Path("private_inputs"))
    args.add_argument("--out", type=Path, default=Path("outputs/tables"))
    a = args.parse_args()
    root, out = a.data_dir, a.out
    missing = [str(root / name) for name in REQUIRED_INPUTS if not (root / name).is_file()]
    if missing:
        args.error("Missing derived input files:\n  " + "\n  ".join(missing))
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_excel(root/"sleep.xlsx",sheet_name="demographics")
    cond = pd.read_excel(root/"session_condition_mapping.xlsx",sheet_name="Session Mapping")[["participant_id","Sl_cond"]]
    d = d.merge(cond,on="participant_id",validate="one_to_one")
    if (not d.Sl_cond.isin([1,2]).all() or not d.AgeGroup.isin(["Young","Old"]).all()
            or not d.Sex.isin(["Female","Male"]).all()):
        raise ValueError("Unexpected condition, age group or sex coding.")
    d["young"] = d.AgeGroup.eq("Young").astype(int)
    d["male"] = d.Sex.eq("Male").astype(int)
    d["psd_first"] = d.Sl_cond.eq(1).astype(int)
    base = BASE_COVARIATES
    fc = label_sessions(pd.read_csv(root/"fc_subject_session_metrics_augmented.csv"),d)
    effects, models, delta_by_group = [], [], {}
    for (task,atlas), f in fc.groupby(["task","atlas"]):
        for metric in FC_METRICS:
            w = pair(f,metric,d)
            delta_by_group[(task,atlas,metric)] = w
            core = fit(w,"delta",base,"young")
            core.update(young_mean=w.loc[w.young.eq(1),"delta"].mean(),
                        older_mean=w.loc[w.young.eq(0),"delta"].mean())
            repeat = fit(f[f.participant_id.isin(w.participant_id)],metric,
                         ["psd","young","interaction","male","ses2","psd_first"],"interaction","CR1","participant_id")
            baseline = fit(w,"delta",base+["normal"],"young")
            for kind, result in [("core",core),("repeated",repeat),("baseline",baseline)]:
                models.append(dict(task=task,atlas=atlas,metric=metric,model=kind,**result))
            effects.append(dict(task=task,atlas=atlas,metric=metric,**contrast(w.delta),
                                normal_mean=w.normal.mean(),normal_sd=w.normal.std(),
                                psd_mean=w.deprived.mean(),psd_sd=w.deprived.std()))
    eff = pd.DataFrame(effects)
    if len(eff)!=16 or not eff.n.eq(eff.task.map({"rest":70,"sleepiness":69})).all():
        raise ValueError("Global FC cohort differs from the manuscript.")
    eff["q"] = bh(eff.p)
    mod = pd.DataFrame(models)
    mod["q"] = mod.groupby("model",sort=False).p.transform(bh)
    write(eff,out/"global_condition.csv")
    write(mod,out/"global_age.csv")
    f3 = pd.concat([w[["participant_id","AgeGroup","normal","deprived","delta"]].assign(metric=metric)
                    for (task,atlas,metric),w in delta_by_group.items()
                    if task=="sleepiness" and atlas=="schaefer-1000"],ignore_index=True)

    pvs = label_sessions(read_pvs(root),d)
    if pvs.participant_id.nunique()!=81: raise ValueError("Unexpected paired PVS sample.")
    pvs_mean = pvs.groupby("participant_id")[PVS_METRICS].mean().reset_index()
    pvs_small = pvs[["participant_id","session","total_pvs_volume_mm3","White_Matter"]].rename(
        columns={"White_Matter":"wm_pvs_density_percent"})
    ps = []
    for metric in PVS_METRICS:
        s = pvs.pivot(index="participant_id",columns="ses_num",values=metric)
        w = pair(pvs,metric,d)
        c, repeat = contrast(w.delta), contrast(s[2]-s[1])
        t2 = pvs[pvs.ses_num.eq(2)].assign(bmi_fallback=lambda x:x.BMI2.fillna(x.BMI1))
        age = fit(t2,metric,["young","male","bmi_fallback"],"young","OLS")
        ps.append(dict(metric=metric,icc=icc_abs(s[1],s[2]),r=stats.pearsonr(s[1],s[2]).statistic,
                       ses1=s[1].mean(),ses2=s[2].mean(),ses_diff=repeat["mean"],ses_p=repeat["p"],
                       normal_mean=w.normal.mean(),normal_sd=w.normal.std(),psd_mean=w.deprived.mean(),psd_sd=w.deprived.std(),
                       **{f"paired_{k}":v for k,v in c.items()},**{f"age_{k}":v for k,v in age.items()}))
    ps=pd.DataFrame(ps)
    for k in ["ses","paired","age"]: ps[k+"_q"]=bh(ps[k+"_p"])
    write(ps,out/"pvs_summary.csv")

    alps=pd.read_excel(root/"dwi_alps_qc_table.xlsx",sheet_name="QC Master")
    reasons, asym = qc_alps(alps)
    included=alps.loc[reasons=="included"].merge(d,on="participant_id",validate="one_to_one")
    if len(included)!=47 or included.BMI2.notna().sum()!=46:
        raise ValueError("Unexpected ALPS sample; check the saved QC master and BMI.")
    included["psd_dwi"]=included.Sl_cond.eq(2).astype(int)
    am=[]
    for pred, name in [(["young","male","BMI2"],"age"),
                       (["young","male","BMI2","psd_dwi"],"age_and_condition")]:
        terms=["young","psd_dwi"] if "psd_dwi" in pred else ["young"]
        for focal in terms: am.append(dict(model=name,target=focal,**fit(included,"alps_mean",pred,focal)))
    write(pd.DataFrame(am),out/"alps_adjusted.csv")
    write(included.groupby(["AgeGroup","psd_dwi"]).alps_mean.agg(n="size",mean="mean",sd="std").reset_index(),
          out/"alps_descriptive.csv")
    qc=pd.DataFrame({"age_group":alps.age_group,"reason":reasons})
    write(qc.groupby(["reason","age_group"]).size().rename("n").reset_index(),out/"alps_qc_exclusion_counts.csv")

    cross=included.merge(pvs_mean,on="participant_id",validate="one_to_one")
    if len(cross)!=47: raise ValueError("Unexpected ALPS–PVS overlap.")
    corr = []
    for metric in PVS_METRICS:
        a2=cross.dropna(subset=[metric,"BMI2"])
        X=np.column_stack([np.ones(len(a2)),a2[["young","male","psd_dwi","BMI2"]].to_numpy(float)])
        y=a2[["alps_mean",metric]].to_numpy(float)
        res=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
        pr=stats.pearsonr(*res.T).statistic
        df=len(a2)-6
        pp=2*stats.t.sf(abs(pr)*np.sqrt(df/(1-pr*pr)),df)
        r=stats.pearsonr(cross.alps_mean,cross[metric]); ci=r.confidence_interval()
        corr.append(dict(metric=metric,n=len(cross),r=r.statistic,p=r.pvalue,ci_low=ci.low,ci_high=ci.high,
                         partial_n=len(a2),partial_r=pr,partial_p=pp))
    corr = pd.DataFrame(corr)
    corr["q"],corr["partial_q"]=bh(corr.p),bh(corr.partial_p)
    write(corr,out/"cross_marker.csv")

    inte=[]
    for v in FC_METRICS:
        w=delta_by_group[("sleepiness","schaefer-1000",v)].merge(
            cross[["participant_id","alps_mean",*PVS_METRICS]],on="participant_id",validate="one_to_one")
        for marker in PVS_METRICS:
            z=w.dropna(subset=["alps_mean",marker]).copy()
            if len(z)!=41: raise ValueError("Unexpected integrated-model sample.")
            for c,to in [("alps_mean","zalps"),(marker,"zpvs")]: z[to]=(z[c]-z[c].mean())/z[c].std(ddof=1)
            for focus in ["zalps","zpvs"]:
                inte.append(dict(metric=v,pvs=marker,focal=focus,**fit(z,"delta",["zalps","zpvs",*base],focus)))
    inte=pd.DataFrame(inte); inte["q"]=bh(inte.p)
    write(inte,out/"integrated_sleepiness.csv")

    qcf=pd.read_csv(root/"run_level_motion_global_qc.csv")
    x=label_sessions(qcf,d).dropna(subset=["mean_fd","percent_scrubbed","global_signal_variability_log"])
    cells=[]
    for task, f in x.groupby("task"):
        for metric in ["mean_fd","percent_scrubbed","global_signal_variability_log"]:
            cells.append(dict(task=task,metric=metric,**contrast(pair(f,metric,d).delta)))
    cells=pd.DataFrame(cells); cells["q"]=bh(cells.p)
    write(cells,out/"paired_run_qc.csv")
    sets = {
        "Full phenotype cohort":set(d.participant_id),
        "Paired PVS":set(pvs_mean.participant_id),
        "QC-approved ALPS":set(included.participant_id),
        "Paired FC, rest":set(delta_by_group[("rest","schaefer-1000","mean_fc_z")].participant_id),
        "Paired FC, sleepiness":set(delta_by_group[("sleepiness","schaefer-1000","mean_fc_z")].participant_id),
        "Integrated ALPS-PVS-FC":set(cross.participant_id)&set(delta_by_group[("sleepiness","schaefer-1000","mean_fc_z")].participant_id),
    }
    sample = []
    for name, ids in sets.items():
        g=d[d.participant_id.isin(ids)]
        sample.append(dict(sample=name,n=len(g),young=int(g.young.sum()),old=int(g.young.eq(0).sum()),
                           female=int(g.male.eq(0).sum()),male=int(g.male.sum()),psd_first=int(g.psd_first.sum()),
                           psd_second=int(g.psd_first.eq(0).sum())))
    write(pd.DataFrame(sample), out / "sample_composition.csv")
    write_plot_inputs(out / "private_plot_inputs", d, fc, pvs_small, included, f3)
    summary=dict(global_condition_fdr_pass=int(eff.q.lt(.05).sum()),global_core_min_q=float(mod.loc[mod.model.eq("core"),"q"].min()),
                 integrated_min_q=float(inte.q.min()),asymmetry_review_count=int(asym.sum()))
    (out/"run_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__ == "__main__":
    main()
