import time, warnings, hashlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, IsolationForest
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (accuracy_score,f1_score,precision_score,recall_score,roc_auc_score,classification_report,confusion_matrix,mean_absolute_error,mean_squared_error,r2_score,silhouette_score,roc_curve,precision_recall_curve)
from sklearn.inspection import permutation_importance
from .data import kind,plain,column_roles

class Normalize(BaseEstimator,TransformerMixin):
    def __init__(self,schema): self.schema=schema
    def fit(self,X,y=None): return self
    def transform(self,X):
        out=pd.DataFrame(index=X.index)
        for c,k in self.schema.items():
            s=X[c]
            if k=="numeric": out[c]=pd.to_numeric(s,errors="coerce").replace([np.inf,-np.inf],np.nan)
            elif k=="datetime":
                d=pd.to_datetime(s,errors="coerce",format="mixed",utc=True)
                for part in ["year","month","day","dayofweek"]: out[c+"__"+part]=getattr(d.dt,part).astype(float)
            elif k=="text": out[c]=s.fillna("").astype(str).map(lambda t:" ".join(t.split()))
            else: out[c]=s.map(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
        return out

def feature_plan(df,config):
    exclude=set(config.get("exclude",[]))|{config.get("target"),config.get("group"),config.get("date") if config["task"]=="forecasting" else None}
    auto_ids={r["column"] for r in column_roles(df) if r["role"] in ("identifier","constant_or_near_constant")}
    schema={c:kind(df[c]) for c in df if c not in exclude and c not in auto_ids and df[c].nunique()>1}
    if config["task"]=="forecasting": return {"schema":{},"description":"Univariate lag 1–3 of the selected target; no future target data used; chronological holdout."}
    if not schema: raise ValueError("No nonconstant features left after exclusions.")
    risks=[c for c in schema if df[c].nunique()==len(df) and schema[c]=="categorical"]
    return {"schema":schema,"potential_identifiers":risks,"description":"Numeric/date imputation and standardization, one-hot encoding (max 40 categories per feature), TF-IDF (max 1000 terms per text column). All learned transforms fit on training rows only. Review identifiers and leakage manually."}
def processor(schema,dense=False):
    num=[c for c,k in schema.items() if k=="numeric"]+[c+"__"+part for c,k in schema.items() if k=="datetime" for part in ["year","month","day","dayofweek"]]
    cat=[c for c,k in schema.items() if k=="categorical"]
    tr=[]
    if num: tr.append(("num",Pipeline([("fill",SimpleImputer(strategy="median",keep_empty_features=True)),("scale",StandardScaler())]),num))
    if cat: tr.append(("cat",Pipeline([("fill",SimpleImputer(strategy="constant",fill_value="(missing)")),("onehot",OneHotEncoder(handle_unknown="infrequent_if_exist",max_categories=40,sparse_output=not dense))]),cat))
    for i,(c,k) in enumerate(schema.items()):
        if k=="text": tr.append((f"text{i}",TfidfVectorizer(max_features=1000,token_pattern=r"(?u)\b\w+\b"),c))
    if dense and any(k=="text" for k in schema.values()): raise ValueError("Text features are supported for supervised models, not unsupervised tasks.")
    return Pipeline([("normalize",Normalize(schema)),("encode",ColumnTransformer(tr,sparse_threshold=0 if dense else .8))])
def metric_value(task,metric,y,p,prob=None,classes=None):
    if task=="classification":
        if metric=="accuracy": return accuracy_score(y,p)
        if metric=="f1": return f1_score(y,p,average="weighted",zero_division=0)
        if metric=="precision": return precision_score(y,p,average="weighted",zero_division=0)
        if metric=="recall": return recall_score(y,p,average="weighted",zero_division=0)
        if metric=="roc_auc":
            if prob is None: raise ValueError("Model lacks probability estimates.")
            return roc_auc_score(y,prob[:,1],labels=classes) if len(classes)==2 else roc_auc_score(y,prob,multi_class="ovr",average="weighted",labels=classes)
    if metric=="mae": return mean_absolute_error(y,p)
    if metric=="rmse": return mean_squared_error(y,p)**.5
    if metric=="r2": return r2_score(y,p)
    raise ValueError("Metric does not match task.")
def split(df,config):
    y=df[config["target"]]
    seed=int(config.get("random_state",42))
    if config.get("group"):
        g=df[config["group"]]
        if g.isna().any() or g.nunique()<6: raise ValueError("Group split needs six or more nonmissing groups.")
        tr,hold=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=seed).split(df,groups=g))
        va,te=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+1).split(df.iloc[hold],groups=g.iloc[hold]))
        return tr,hold[va],hold[te]
    idx=np.arange(len(df)); strat=y if config["task"]=="classification" else None
    # Keep identical records in one partition; otherwise a duplicate can make the
    # held-out score measure memorization rather than generalization.
    fingerprints=pd.util.hash_pandas_object(df, index=False).astype(str)
    if fingerprints.nunique()<len(df):
        tr,hold=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=seed).split(idx,groups=fingerprints))
        va,te=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=seed+1).split(hold,groups=fingerprints.iloc[hold]))
        return tr,hold[va],hold[te]
    tr,hold=train_test_split(idx,test_size=.4,random_state=seed,stratify=strat)
    va,te=train_test_split(hold,test_size=.5,random_state=seed+1,stratify=y.iloc[hold] if strat is not None else None)
    return tr,va,te
def supervised(df,cfg,plan,progress=None):
    task=cfg["task"]; schema=plan["schema"]; X=df[list(schema)]; y=df[cfg["target"]]
    if len(df)<30: raise ValueError("Supervised training requires at least 30 cleaned rows.")
    if task=="classification":
        y=y.astype(str)
        if y.nunique()<2 or y.value_counts().min()<5: raise ValueError("Need at least two classes and five rows per class.")
        models={"Most frequent baseline":DummyClassifier(strategy="most_frequent"),"Logistic regression":LogisticRegression(max_iter=500),"Decision tree":DecisionTreeClassifier(max_depth=7,random_state=42),"Random forest":RandomForestClassifier(n_estimators=80,max_depth=14,n_jobs=1,random_state=42),"Extra trees":ExtraTreesClassifier(n_estimators=80,max_depth=14,n_jobs=1,random_state=42),"Gradient boosting":GradientBoostingClassifier(random_state=42)}
    else:
        y=pd.to_numeric(y,errors="coerce")
        if y.isna().any() or not np.isfinite(y).all(): raise ValueError("Regression target must be finite numeric.")
        models={"Mean baseline":DummyRegressor(),"Ridge":Ridge(alpha=1),"Decision tree":DecisionTreeRegressor(max_depth=7,random_state=42),"Random forest":RandomForestRegressor(n_estimators=80,max_depth=14,n_jobs=1,random_state=42),"Extra trees":ExtraTreesRegressor(n_estimators=80,max_depth=14,n_jobs=1,random_state=42),"Gradient boosting":GradientBoostingRegressor(random_state=42)}
    mode=cfg.get("training_mode","balanced")
    if mode not in ("quick","balanced","advanced"): raise ValueError("Training mode must be quick, balanced, or advanced.")
    if mode=="quick":
        keep={"Most frequent baseline","Mean baseline","Logistic regression","Ridge","Decision tree"}
        models={k:v for k,v in models.items() if k in keep}
    elif mode=="balanced" and len(df)>100000:
        # Large balanced jobs benchmark representative linear/tree candidates;
        # avoid four costly ensemble fits on the same 100k fitting sample.
        keep={"Most frequent baseline","Mean baseline","Logistic regression","Ridge","Decision tree","Random forest"}
        models={k:v for k,v in models.items() if k in keep}
        for k,v in models.items():
            if hasattr(v,"n_estimators"): v.set_params(n_estimators=24)
    elif mode=="advanced":
        if len(df)>100000:
            keep={"Most frequent baseline","Mean baseline","Logistic regression","Ridge","Decision tree","Random forest"}
            models={k:v for k,v in models.items() if k in keep}
        for k,v in list(models.items()):
            if hasattr(v,"n_estimators"): v.set_params(n_estimators=30 if len(df)>100000 else 120)
    choice=cfg.get("model_choice","auto")
    if choice!="auto":
        if choice not in models: raise ValueError(f"Model {choice} is unavailable for {task}.")
        models={choice:models[choice]}
    # split uses raw labels; cast target to consistent string for classification
    tr,va,te=split(df.assign(**{cfg["target"]:y}),cfg)
    if task=="classification":
        labels=set(y)
        missing=[sorted(labels-set(y.iloc[i])) for i in (tr,va,te)]
        if any(missing): raise ValueError("Each train, validation and test split must contain every class; add data or adjust the split/group column.")
    metric=cfg["metric"]; lower=metric in ("mae","rmse")
    # Keep validation and test independent and full-size, while bounding only the
    # expensive fitting partition for large datasets. This is disclosed in the
    # report and makes Quick usable on production-sized files.
    fit_idx=tr
    cap=None
    if cfg.get("full_training") is True: cap=None
    elif mode=="quick": cap=min(len(tr),50000)
    elif mode=="balanced" and len(df)>100000: cap=min(len(tr),100000)
    elif mode=="advanced" and len(df)>100000: cap=max(1,int(len(tr)*.6))
    if cap and len(tr)>cap:
        rng=np.random.default_rng(int(cfg.get("random_state",42)))
        fit_idx=np.sort(rng.choice(tr,size=cap,replace=False))
    scores=[]; fitted={}
    total=len(models)
    if progress: progress(0,total,None,[])
    for name,est in models.items():
        start=time.perf_counter()
        m=Pipeline([("preprocess",processor(schema)),("estimator",est)])
        try:
            m.fit(X.iloc[fit_idx],y.iloc[fit_idx]); pred=m.predict(X.iloc[va]); prob=m.predict_proba(X.iloc[va]) if task=="classification" else None
            score=float(metric_value(task,metric,y.iloc[va],pred,prob,getattr(m,"classes_",None)))
            if not np.isfinite(score): raise ValueError("Nonfinite metric")
            scores.append({"model":name,"validation_score":score,"seconds":round(time.perf_counter()-start,3),"configuration":str(est)})
            fitted[name]=m
        except Exception as exc: scores.append({"model":name,"error":str(exc),"seconds":round(time.perf_counter()-start,3)})
        if progress: progress(len(scores),total,name,scores)
    valid=[r for r in scores if "validation_score" in r]
    if not valid: raise ValueError("All model candidates failed: "+str(scores))
    best=(min if lower else max)(valid,key=lambda r:r["validation_score"])
    model=fitted[best["model"]]; xt=X.iloc[te]; yt=y.iloc[te]; pred=model.predict(xt)
    probs=model.predict_proba(xt) if task=="classification" else None
    if task=="classification":
        metrics={m:metric_value(task,m,yt,pred,probs,model.classes_) for m in ("accuracy","f1","precision","recall")}
        try: metrics["roc_auc"]=metric_value(task,"roc_auc",yt,pred,probs,model.classes_)
        except ValueError: pass
        ev={"metrics":metrics,"labels":model.classes_.tolist(),"confusion_matrix":confusion_matrix(yt,pred,labels=model.classes_),"classification_report":classification_report(yt,pred,output_dict=True,zero_division=0)}
        if len(model.classes_)==2:
            binary=(yt==model.classes_[1]).astype(int)
            fpr,tpr,_=roc_curve(binary,probs[:,1]); precision,recall,_=precision_recall_curve(binary,probs[:,1])
            ev["roc_curve"]=[{"fpr":a,"tpr":b} for a,b in zip(fpr,tpr)]
            ev["precision_recall_curve"]=[{"recall":a,"precision":b} for a,b in zip(recall,precision)]
    else:
        ev={"metrics":{m:metric_value(task,m,yt,pred) for m in ("mae","rmse","r2")},"actual_vs_predicted":[{"actual":a,"predicted":b,"residual":a-b} for a,b in zip(yt.iloc[:500],pred[:500])],"plot_note":"First up to 500 held-out predictions; metrics cover every held-out row."}
    ev["test_rows"]=len(te)
    try:
        scoring={"accuracy":"accuracy","f1":"f1_weighted","precision":"precision_weighted","recall":"recall_weighted","roc_auc":"roc_auc_ovr" if task=="classification" and y.nunique()>2 else "roc_auc","mae":"neg_mean_absolute_error","rmse":"neg_root_mean_squared_error","r2":"r2"}[metric]
        # Explanation is post-training. Bound it separately on large test sets so
        # it cannot dominate the training/evaluation request.
        imp_rows=min(len(xt),1000)
        importance=permutation_importance(model,xt.iloc[:imp_rows],yt.iloc[:imp_rows],n_repeats=1 if len(df)>100000 else 3,random_state=42,scoring=scoring,max_samples=1.0,n_jobs=1)
        explain={"method":"Held-out permutation importance; predictive association, not causation.","importance":sorted([{"feature":c,"score":v} for c,v in zip(schema,importance.importances_mean)],key=lambda a:-a["score"])}
    except Exception as e: explain={"method":"Permutation importance unavailable","reason":str(e)}
    feature_warnings=[]
    target_name=str(cfg["target"]).lower()
    for c in schema:
        n=str(c).lower()
        if any(token in n for token in ("target","label","outcome","churn","default","status","amount")) and c!=cfg["target"]:
            feature_warnings.append({"feature":c,"reason":"name resembles a target or outcome field; inspect for leakage"})
    fp=pd.util.hash_pandas_object(df, index=False)
    overlap=int(fp.iloc[tr].isin(set(fp.iloc[va].tolist())|set(fp.iloc[te].tolist())).sum())
    report={"candidates":scores,"selected":best["model"],"metric":metric,"validation_score":best["validation_score"],"train_rows":len(tr),"fit_rows":len(fit_idx),"validation_rows":len(va),"test_rows":len(te),"training_sampled":len(fit_idx)<len(tr),"reason":"Best validation score; held-out test not used for selection.","split":"Duplicate-group-aware stratified random" if fp.nunique()<len(fp) else "Group-aware" if cfg.get("group") else "Stratified random" if task=="classification" else "Random", "leakage_checks":{"target_excluded":cfg["target"] not in schema,"duplicate_fingerprint_overlap":overlap,"warnings":feature_warnings,"perfect_score_review":task=="classification" and bool(all(abs(float(v)-1.0)<1e-12 for v in ev["metrics"].values()))}, "limitations":"Preprocessing is fit inside each candidate pipeline using training rows only. Large-data modes may sample only the fitting partition; validation and test remain independent and full-size. Target-proxy warnings require domain review; statistical correlation is not proof of leakage."}
    report.update({"fit_percentage":round(100*len(fit_idx)/len(tr),2),"full_training":bool(cfg.get("full_training") is True)})
    return {"model":model,"task":task,"schema":schema,"config":cfg,"training":plain(report),"evaluation":plain(ev),"explanation":plain(explain)}
def forecast_run(df,cfg):
    target,date=cfg["target"],cfg["date"]
    dates=pd.to_datetime(df[date],errors="coerce",format="mixed"); vals=pd.to_numeric(df[target],errors="coerce")
    frame=pd.DataFrame({"date":dates,"y":vals}).sort_values("date")
    if frame.isna().any().any() or frame.date.duplicated().any() or len(frame)<30: raise ValueError("Forecast requires 30+ finite values with unique, valid timestamps.")
    freq=pd.infer_freq(frame.date)
    if not freq or not np.isfinite(frame.y).all(): raise ValueError("Forecast requires a regular time interval and finite targets; resample first.")
    v=frame.y.to_numpy(); n=len(v); a=int(n*.6); b=int(n*.8)
    def rows(hist): return np.array([hist[i-3:i][::-1] for i in range(3,len(hist))])
    def recursive(model,history,n):
        h=list(history); p=[]
        for _ in range(n):
            if model=="naive": val=h[-1]
            elif model=="average": val=float(np.mean(h[-3:]))
            else: val=float(model.predict(np.array([h[-3:][::-1]]))[0])
            p.append(val); h.append(val)
        return np.array(p)
    models={"Naive last value":"naive","Moving average (3)":"average","Lag ridge":Ridge(),"Lag random forest":RandomForestRegressor(n_estimators=60,random_state=42,max_depth=8)}
    scores=[]
    for name,m in models.items():
        start=time.perf_counter()
        if not isinstance(m,str): m.fit(rows(v[:a]),v[3:a])
        p=recursive(m,v[:a],b-a)
        scores.append({"model":name,"validation_score":float(metric_value("regression",cfg["metric"],v[a:b],p)),"seconds":round(time.perf_counter()-start,3)})
    best=(max if cfg["metric"]=="r2" else min)(scores,key=lambda x:x["validation_score"])
    m=models[best["model"]]; p=recursive(m,v[:b],n-b)
    ev={"metrics":{k:metric_value("regression",k,v[b:],p) for k in ["mae","rmse","r2"]},"forecast_vs_actual":[{"date":str(d),"actual":x,"forecast":y} for d,x,y in zip(frame.date.iloc[b:],v[b:],p)],"test_rows":n-b}
    return {"model":m,"task":"forecasting","config":cfg,"schema":{},"history":v[-3:].tolist(),"freq":freq,"last_date":str(frame.date.iloc[-1]),"training":plain({"candidates":scores,"selected":best["model"],"metric":cfg["metric"],"validation_score":best["validation_score"],"train_rows":a,"validation_rows":b-a,"test_rows":n-b,"reason":"Best chronological validation score; recursive forecasts without future observations."}),"evaluation":plain(ev),"explanation":{"method":"Univariate autoregressive lag features or naive baseline. Forecasts depend on previous three observations; no causal or calibrated uncertainty claim."}}
def unsupervised(df,cfg,plan):
    task=cfg["task"]; schema=plan["schema"]; X=df[list(schema)]
    if len(X)<30: raise ValueError("Need at least 30 cleaned rows.")
    if len(X)*sum(40 if k=="categorical" else 4 if k=="datetime" else 1 for k in schema.values())>5_000_000: raise ValueError("Dense unsupervised feature matrix exceeds local resource limit. Exclude some features.")
    tr,hold=train_test_split(np.arange(len(X)),test_size=.4,random_state=42)
    va,te=train_test_split(hold,test_size=.5,random_state=43)
    pre=processor(schema,dense=True); z=pre.fit_transform(X.iloc[tr]); q=pre.transform(X.iloc[va]); t=pre.transform(X.iloc[te])
    if task=="clustering":
        models={f"K-means k={k}":KMeans(n_clusters=k,n_init=10,random_state=42) for k in (2,3,4,5) if k<len(q)}
        models["Gaussian mixture k=2"]=GaussianMixture(n_components=2,covariance_type="diag",random_state=42)
        scores=[]
        for name,m in models.items():
            start=time.perf_counter()
            try:
                m.fit(z); labels=m.predict(q)
                value=silhouette_score(q,labels,sample_size=min(1500,len(q)),random_state=42)
                scores.append({"model":name,"validation_score":float(value),"seconds":round(time.perf_counter()-start,3)})
            except Exception as exc: scores.append({"model":name,"error":str(exc)})
        valid=[r for r in scores if "validation_score" in r]
        if not valid: raise ValueError("No model produced meaningful validation clusters.")
        best=max(valid,key=lambda r:r["validation_score"]); m=models[best["model"]]; labels=m.predict(t)
        ev={"cluster_counts":pd.Series(labels).value_counts().to_dict(),"test_silhouette":silhouette_score(t,labels,sample_size=min(1500,len(t)),random_state=42) if 1<len(set(labels))<len(labels) else None}
        reason="Best validation silhouette, not a ground-truth segmentation accuracy."
    else:
        # stability, not classification accuracy: compare alerts when fitting alternating training subsets
        models={"Isolation forest":IsolationForest(n_estimators=80,contamination=.05,random_state=42,n_jobs=1),"Local outlier factor":LocalOutlierFactor(n_neighbors=min(20,max(2,len(z)//4)),novelty=True,contamination=.05)}
        scores=[]
        for name,m in models.items():
            start=time.perf_counter()
            try:
                one=clone(m).fit(z[::2]); two=clone(m).fit(z[1::2])
                aa=one.predict(q)==-1; bb=two.predict(q)==-1
                union=(aa|bb).sum(); stability=float((aa&bb).sum()/union) if union else 0.
                m.fit(z)
                scores.append({"model":name,"validation_score":stability,"alert_union":int(union),"seconds":round(time.perf_counter()-start,3)})
            except Exception as e: scores.append({"model":name,"error":str(e)})
        valid=[r for r in scores if "validation_score" in r]
        if not valid: raise ValueError("No anomaly candidate could fit.")
        best=max(valid,key=lambda r:r["validation_score"]); m=models[best["model"]]; labels=m.predict(t)
        ev={"heldout_alerts":int((labels==-1).sum()),"heldout_alert_rate":float((labels==-1).mean()),"score_summary":pd.Series(m.decision_function(t)).describe().to_dict()}
        reason="Selected by alert-set Jaccard stability across two training subsets; no labeled anomaly accuracy; ties and zero stability imply weak evidence."
    return {"model":Pipeline([("preprocess",pre),("estimator",m)]),"task":task,"config":cfg,"schema":schema,"training":plain({"candidates":scores,"selected":best["model"],"metric":"silhouette" if task=="clustering" else "alert_stability","validation_score":best["validation_score"],"train_rows":len(tr),"validation_rows":len(va),"test_rows":len(te),"reason":reason}),"evaluation":plain(dict(ev,test_rows=len(te))),"explanation":{"method":"Cluster labels or anomaly scores are statistical patterns, not causal conclusions; human validation needed."}}
def train(df,cfg,plan,progress=None):
    if cfg["task"]=="forecasting": return forecast_run(df,cfg)
    if cfg["task"] in ("clustering","anomaly"): return unsupervised(df,cfg,plan)
    return supervised(df,cfg,plan,progress)
def predict(bundle,records=None,horizon=5):
    m=bundle["model"]; task=bundle["task"]
    if task=="forecasting":
        if not 1<=horizon<=100: raise ValueError("Forecast horizon must be 1–100.")
        h=list(bundle["history"]); result=[]
        dates=pd.date_range(start=pd.Timestamp(bundle["last_date"]),periods=horizon+1,freq=bundle["freq"])[1:]
        for d in dates:
            val=h[-1] if m=="naive" else float(np.mean(h[-3:])) if m=="average" else float(m.predict(np.array([h[-3:][::-1]]))[0])
            h.append(val); result.append({"date":d.isoformat(),"prediction":val})
        return plain(result)
    if not records or len(records)>10000: raise ValueError("Provide 1–10,000 prediction records.")
    schema=bundle["schema"]; expected=set(schema)
    for i,r in enumerate(records):
        if not isinstance(r,dict) or set(r)!=expected: raise ValueError(f"Record {i+1} must have exactly the required features. Missing: {sorted(expected-set(r))}; unexpected: {sorted(set(r)-expected)}")
        for c,k in schema.items():
            if isinstance(r[c],(dict,list,tuple)): raise ValueError(f"Record {i+1}, {c}: nested values are not supported.")
            if k=="numeric" and r[c] is not None:
                try:
                    if not np.isfinite(float(r[c])): raise ValueError()
                except (ValueError,TypeError): raise ValueError(f"Record {i+1}, {c}: enter a finite number or null.")
            if k=="datetime" and r[c] is not None and pd.isna(pd.to_datetime(r[c],errors="coerce")): raise ValueError(f"Record {i+1}, {c}: invalid date.")
    X=pd.DataFrame(records,columns=list(schema)); p=m.predict(X)
    prob=m.predict_proba(X) if task=="classification" else None
    result=[]
    for i,v in enumerate(p):
        r={"prediction":v}
        if prob is not None: r["probabilities"]={str(k):float(s) for k,s in zip(m.classes_,prob[i])}; r["max_probability"]=float(max(prob[i]))
        result.append(r)
    return plain(result)
