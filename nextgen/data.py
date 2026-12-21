import io, csv, json, math, zipfile, os
from pathlib import Path
import numpy as np
import pandas as pd

MAX_BYTES=int(os.getenv("NEXTGEN_MAX_UPLOAD_BYTES", str(250*1024*1024)))
SUFFIXES={".csv",".xlsx",".xls",".json",".jsonl",".ndjson",".parquet"}

def plain(x):
    if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray,pd.Series)): return [plain(v) for v in x]
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.floating,float)): return float(x) if math.isfinite(x) else None
    if isinstance(x,(np.bool_,)): return bool(x)
    if x is pd.NA or x is pd.NaT: return None
    if isinstance(x,(pd.Timestamp,)): return x.isoformat()
    return x
def parse(raw,name,min_rows=5):
    if not raw: raise ValueError("The uploaded file is empty (0 bytes).")
    if len(raw)>MAX_BYTES: raise ValueError(f"File is {len(raw):,} bytes; configured upload limit is {MAX_BYTES:,} bytes.")
    suffix=Path(name).suffix.lower()
    if suffix not in SUFFIXES: raise ValueError("Supported formats: CSV, XLSX, XLS, JSON and Parquet.")
    buf=io.BytesIO(raw)
    if suffix==".csv":
        for enc in ("utf-8-sig","utf-16","cp1252"):
            try: decoded=raw.decode(enc); break
            except UnicodeError: continue
        else: raise ValueError("Could not decode CSV.")
        try: delim=csv.Sniffer().sniff(decoded[:65536],delimiters=",;\t|").delimiter
        except csv.Error: delim=","
        # Read the complete source. Row/column counts are facts, not validation limits.
        df=pd.read_csv(io.StringIO(decoded),sep=delim)
    elif suffix in (".xlsx",".xls"):
        if suffix==".xlsx":
            with zipfile.ZipFile(buf) as z:
                if sum(x.file_size for x in z.infolist())>150*1024*1024 or len(z.infolist())>3000: raise ValueError("Workbook expands beyond the local safety limit.")
            buf.seek(0)
        df=pd.read_excel(buf)
    elif suffix in (".jsonl",".ndjson"):
        df=pd.read_json(buf,lines=True)
    elif suffix==".json":
        df=pd.read_json(buf)
    else:
        import pyarrow.parquet as pq
        meta=pq.ParquetFile(buf).metadata
        if sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))>150*1024*1024: raise ValueError("Parquet expands beyond the local safety limit.")
        buf.seek(0)
        df=pd.read_parquet(buf)
    df.columns=[str(c).strip() for c in df.columns]
    if len(set(df.columns))!=len(df.columns) or any(not c for c in df.columns): raise ValueError("Column names must be unique and nonempty.")
    if len(df)<min_rows or not len(df.columns): raise ValueError(f"Dataset needs at least {min_rows} rows and one column.")
    for c in df:
        if df[c].map(lambda x:isinstance(x,(list,dict,tuple))).any(): raise ValueError(f"Nested values in {c}; flatten data first.")
    return df
def kind(s):
    if pd.api.types.is_bool_dtype(s): return "categorical"
    if pd.api.types.is_numeric_dtype(s): return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s): return "datetime"
    v=s.dropna().astype(str)
    if v.empty: return "categorical"
    dates=v.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}")
    if dates.mean()>.85 and pd.to_datetime(v,errors="coerce",format="mixed").notna().mean()>.85: return "datetime"
    if v.str.len().median()>35 and v.nunique()/len(v)>.25: return "text"
    return "categorical"

def column_roles(df):
    roles=[]
    id_words=("id","uuid","key","code","number","no")
    for c in df:
        s=df[c]; non=s.dropna(); unique=int(s.nunique(dropna=True)); n=len(s)
        k=kind(s); ratio=unique/max(1,len(non)); name=str(c).lower().replace("-","_")
        id_name=any(part in name.split("_") for part in id_words) or name.endswith("id")
        uuid_like=bool(len(non) and non.astype(str).str.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}").mean()>.8)
        sequential=False
        if k=="numeric" and unique>1:
            vals=pd.to_numeric(non,errors="coerce").sort_values().to_numpy()
            sequential=len(vals)>3 and np.allclose(np.diff(vals),1)
        if not non.size or unique<=1: role="constant_or_near_constant"
        elif id_name or uuid_like or (ratio>.98 and (sequential or k in ("numeric","categorical"))): role="identifier"
        elif k=="datetime": role="datetime"
        elif k=="text": role="text"
        elif k=="numeric" and unique<=min(20,max(5,int(n*.05))): role="discrete_numerical"
        elif k=="numeric": role="continuous_numerical"
        else: role="categorical"
        reasons=[]
        if id_name: reasons.append("name resembles an identifier")
        if ratio>.98: reasons.append(f"uniqueness ratio {ratio:.1%}")
        if sequential: reasons.append("sequential integer-like values")
        if not reasons: reasons.append(f"inferred from dtype {k} and cardinality {unique}")
        roles.append({"column":c,"role":role,"confidence":.95 if id_name or uuid_like else .75,"reason":"; ".join(reasons),"included_by_default":role not in ("identifier","constant_or_near_constant")})
    return roles
def profile(df):
    cols=[]
    for c in df:
        s=df[c]; k=kind(s); row={"column":c,"type":k,"missing":int(s.isna().sum()),"unique":int(s.nunique()),"memory_bytes":int(s.memory_usage(index=False,deep=True))}
        if k=="numeric":
            v=pd.to_numeric(s,errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
            if len(v):
                q1,q3=v.quantile([.25,.75]); iqr=q3-q1
                row|={"min":v.min(),"max":v.max(),"mean":v.mean(),"median":v.median(),"outliers_iqr":int(((v<q1-1.5*iqr)|(v>q3+1.5*iqr)).sum())}
        cols.append(row)
    return plain({"rows":len(df),"columns":len(df.columns),"rows_scanned":len(df),"rows_sampled":0,"duplicates":int(df.duplicated().sum()),"missing_cells":int(df.isna().sum().sum()),"memory_bytes":int(df.memory_usage(deep=True).sum()),"schema":cols,"column_roles":column_roles(df),"preview":df.head(10).replace({np.nan:None}).to_dict("records")})
def discovery(df):
    types={c:kind(df[c]) for c in df}
    suggestions=[]
    for c in df:
        n=df[c].nunique(); non=df[c].notna().sum()
        if non<15 or n<2 or types[c] in ("text","datetime") or n==non and types[c]!="numeric": continue
        if n<=min(30,max(2,int(non**.5))) and df[c].value_counts().min()>=5:
            labels="binary" if n==2 else "multiclass"
            suggestions.append({"task":"classification","target":c,"evidence":f"{n} distinct labels; smallest class has {df[c].value_counts().min()} rows ({labels}). Confirm it is an outcome, not an identifier."})
        elif types[c]=="numeric" and n>=10:
            suggestions.append({"task":"regression","target":c,"evidence":f"{n} distinct numeric values; plausible continuous outcome. Confirm business meaning."})
    dates=[c for c,k in types.items() if k=="datetime"]
    if dates:
        for c,k in types.items():
            if k=="numeric" and df[c].nunique()>5:
                suggestions.append({"task":"forecasting","target":c,"date":dates[0],"evidence":f"Detected timestamp {dates[0]} and numeric series {c}; requires regular unique intervals."})
    features=[c for c,k in types.items() if k in ("numeric","categorical") and 1<df[c].nunique()<len(df)*.95]
    if len(features)>=2 and len(df)>=30:
        suggestions.extend([{"task":"clustering","target":"","evidence":"Multiple nonconstant candidate features; inspect clusters for real meaning."},{"task":"anomaly","target":"","evidence":"Multiple candidate features; unusual observations can be flagged, not proven fraud."}])
    ranked=sorted(suggestions,key=lambda x: (not any(h in str(x.get("target","")).lower().replace("-","_").split("_") for h in ("target","label","outcome","class")), x["task"]=="regression", x["task"] in ("clustering","anomaly")))
    return {"recommended_candidate":ranked[0] if ranked else None,"suggestions":ranked[:30],"limitations":"Statistical hints only; actual target, grouping and feature validity require human confirmation. Ranking is not enabled without a domain-specific relevance definition."}
def clean(df,task):
    out=df.copy()
    for c in out:
        k=kind(out[c])
        if k=="numeric": out[c]=out[c].replace([np.inf,-np.inf],np.nan)
        elif k=="datetime": out[c]=pd.to_datetime(out[c],errors="coerce",format="mixed")
        elif k=="categorical": out[c]=out[c].map(lambda x: str(x).strip() if pd.notna(x) else np.nan).replace("",np.nan)
        else: out[c]=out[c].map(lambda x:" ".join(str(x).split()) if pd.notna(x) else np.nan).replace("",np.nan)
    before=len(out); out=out.drop_duplicates().reset_index(drop=True); duplicates_removed=before-len(out)
    target=task.get("target")
    if target: out=out.dropna(subset=[target]).reset_index(drop=True)
    if len(out)<15: raise ValueError("Fewer than 15 usable distinct rows remain. Supply more data.")
    return out,{"before_rows":len(df),"after_rows":len(out),"removed_rows":len(df)-len(out),"duplicates_removed":duplicates_removed,"missing_before":int(df.isna().sum().sum()),"missing_after":int(out.isna().sum().sum()),"policy":"Trim category whitespace, normalize text spacing, parse detected dates, convert infinities to missing, remove exact duplicates and missing targets. Feature imputation and scaling fit only on training data; no automatic outlier deletion."}
def eda(df,task):
    hist={}; freq={}; box={}
    numeric=[c for c in df if kind(df[c])=="numeric"]
    for c in numeric[:20]:
        v=df[c].dropna().to_numpy(dtype=float)
        if len(v):
            counts,edges=np.histogram(v,bins=10)
            hist[c]=[{"bin":f"{edges[i]:.3g}–{edges[i+1]:.3g}","count":int(n)} for i,n in enumerate(counts)]
            box[c]=dict(zip(["min","q1","median","q3","max"],np.percentile(v,[0,25,50,75,100])))
    for c in df:
        if kind(df[c])=="categorical": freq[c]=[{"value":str(k),"count":int(v)} for k,v in df[c].value_counts().head(15).items()]
    return plain({"rows":len(df),"histograms":hist,"box_summaries":box,"frequencies":freq,"correlations":df[numeric[:15]].corr().to_dict() if numeric else {},"target":task.get("target"),"target_distribution":freq.get(task.get("target"),hist.get(task.get("target"),[])),"missing":{c:int(df[c].isna().sum()) for c in df},"chart_limits":"Histograms: first 20 numeric columns, 10 bins; frequencies: top 15 categories per column; correlations: first 15 numeric columns. Statistics use all cleaned rows."})
