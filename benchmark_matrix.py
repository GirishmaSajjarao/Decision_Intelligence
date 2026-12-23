import ctypes, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from nextgen import ml

OUT=Path(sys.argv[1] if len(sys.argv)>1 else "benchmark_results.jsonl")
sizes=[1000,10000,50000,100000,170189]
modes=["quick","balanced","advanced"]
done=set()
if OUT.exists():
    for line in OUT.read_text().splitlines():
        try:
            r=json.loads(line); done.add((r["rows"],r["mode"]))
        except Exception: pass
def rss_mb():
    try:
        class C(ctypes.Structure): _fields_=[("cb",ctypes.c_ulong),("page_faults",ctypes.c_ulong),("peak_ws",ctypes.c_size_t),("ws",ctypes.c_size_t),("quota_peak_paged",ctypes.c_size_t),("quota_paged",ctypes.c_size_t),("quota_peak_nonpaged",ctypes.c_size_t),("quota_nonpaged",ctypes.c_size_t),("pagefile",ctypes.c_size_t),("peak_pagefile",ctypes.c_size_t),("private",ctypes.c_size_t)]
        c=C(); c.cb=ctypes.sizeof(C); ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(c),c.cb); return round(c.ws/1048576,1) if ok else None
    except Exception: return None
for n in sizes:
    rng=np.random.default_rng(42+n)
    df=pd.DataFrame({"age":rng.normal(40,12,n),"usage":rng.gamma(4,20,n),"tenure":rng.integers(1,60,n),"plan":rng.choice(["basic","pro","enterprise"],n),"region":rng.choice([f"r{i}" for i in range(100)],n),"churn":rng.choice(["yes","no"],n,p=[.25,.75])})
    base={"task":"classification","target":"churn","group":None,"metric":"f1","random_state":42}
    plan=ml.feature_plan(df,base)
    for mode in modes:
        if (n,mode) in done: continue
        t=time.perf_counter(); b=ml.train(df,base|{"training_mode":mode},plan); total=time.perf_counter()-t
        r={"rows":n,"mode":mode,"total_seconds":round(total,3),"peak_process_rss_mb":rss_mb(),"preprocessing_seconds":"not separately instrumented; preprocessing is inside each candidate pipeline","fit_rows":b["training"].get("fit_rows"),"train_rows":b["training"].get("train_rows"),"validation_rows":b["training"].get("validation_rows"),"test_rows":b["training"].get("test_rows"),"test_metrics":b["evaluation"].get("metrics"),"selected":b["training"].get("selected"),"candidates":[{"model":x.get("model"),"seconds":x.get("seconds"),"validation_score":x.get("validation_score")} for x in b["training"].get("candidates",[])]}
        with OUT.open("a",encoding="utf-8") as f: f.write(json.dumps(r)+"\n"); f.flush()
        print(json.dumps(r),flush=True)
