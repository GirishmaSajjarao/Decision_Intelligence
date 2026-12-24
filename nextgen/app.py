import os, json, time, threading, shutil, secrets, io, re, logging, sqlite3, zipfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime, timezone
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, Request, HTTPException, UploadFile, File, Depends
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import store as db, data, ml, modalities

BASE=Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO)
log=logging.getLogger("nextgen")
db.init()
app=FastAPI(title="NEXTGEN AI",version="4.0.0")
lock=threading.RLock()
pool=ThreadPoolExecutor(max_workers=1)
COOKIE="nextgen_session"
secure_cookie=os.getenv("NEXTGEN_SECURE_COOKIE","0")=="1"
auth_attempts=defaultdict(deque)
auth_lock=threading.Lock()
def throttle(request):
    key=request.client.host if request.client else "unknown"
    now=time.monotonic()
    with auth_lock:
        if len(auth_attempts)>2000:
            for k in list(auth_attempts):
                if not auth_attempts[k] or auth_attempts[k][-1]<now-60: auth_attempts.pop(k,None)
        q=auth_attempts[key]
        while q and q[0]<now-60: q.popleft()
        if len(q)>=20: raise HTTPException(429,"Too many authentication attempts. Retry in one minute.")
        q.append(now)

class Account(BaseModel):
    email:str=Field(min_length=5,max_length=254)
    password:str=Field(min_length=10,max_length=128)
class ProjectName(BaseModel):
    name:str=Field(min_length=1,max_length=100)
    modality:str="tabular"

@app.middleware("http")
async def security(request:Request, call_next):
    origin=request.headers.get("origin")
    if request.method not in ("GET","HEAD","OPTIONS") and origin:
        from urllib.parse import urlparse
        if urlparse(origin).netloc!=request.headers.get("host"):
            return JSONResponse({"detail":"Cross-origin mutations are not allowed."},status_code=403)
    r=await call_next(request)
    r.headers["X-Content-Type-Options"]="nosniff"
    r.headers["X-Frame-Options"]="DENY"
    r.headers["Referrer-Policy"]="no-referrer"
    r.headers["Cache-Control"]="no-store"
    return r
@app.exception_handler(ValueError)
def bad_value(request,e): return JSONResponse({"detail":str(e)},status_code=422)
@app.exception_handler(KeyError)
def not_found(request,e): return JSONResponse({"detail":str(e).strip("'")},status_code=404)
def current(r:Request):
    u=db.get_user(r.cookies.get(COOKIE))
    if not u: raise HTTPException(401,"Log in first.")
    return u["id"]
def respond_session(u,email):
    r=JSONResponse({"email":email})
    r.set_cookie(COOKIE,db.new_session(u),httponly=True,secure=secure_cookie,samesite="strict",max_age=604800)
    return r
@app.get("/api/health")
def health(): return {"status":"ok","version":"4.0.0"}
@app.get("/healthz")
def healthz(): return {"status":"ok","version":"4.0.0"}
@app.post("/api/register")
def register(body:Account,request:Request):
    throttle(request)
    email=body.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email): raise ValueError("Enter a valid email.")
    u=db.uid()
    try:
        with db.conn() as c: c.execute("INSERT INTO users VALUES(?,?,?)",(u,email,db.password_hash(body.password)))
    except sqlite3.IntegrityError: raise HTTPException(409,"Email already registered.")
    return respond_session(u,email)
@app.post("/api/login")
def login(body:Account,request:Request):
    throttle(request)
    email=body.email.strip().lower()
    with db.conn() as c: u=c.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
    if not u or not db.verify(body.password,u["password"]): raise HTTPException(401,"Invalid email or password.")
    return respond_session(u["id"],email)
@app.post("/api/logout")
def logout(r:Request):
    with db.conn() as c: c.execute("DELETE FROM sessions WHERE token=?",(db.token_hash(r.cookies.get(COOKIE,"")),))
    res=JSONResponse({"ok":True}); res.delete_cookie(COOKIE); return res
@app.get("/api/me")
def me(r:Request):
    u=db.get_user(r.cookies.get(COOKIE))
    if not u: raise HTTPException(401,"Log in first.")
    return {"email":u["email"]}
@app.get("/api/projects")
def projects(u=Depends(current)):
    with db.conn() as c: rows=c.execute("SELECT id,name,created,state FROM projects WHERE user_id=? ORDER BY created DESC",(u,)).fetchall()
    return [{"id":r["id"],"name":r["name"],"created":r["created"],"dataset":json.loads(r["state"])["dataset"],"completed":len(json.loads(r["state"])["completed"])} for r in rows]
@app.post("/api/projects")
def create(body:ProjectName,u=Depends(current)):
    name=body.name.strip()
    if not name: raise ValueError("Enter a project name.")
    if body.modality not in ("tabular","image"): raise ValueError("Choose tabular or image modality.")
    p=db.uid()
    state=db.blank(); state["modality"]=body.modality
    with db.conn() as c: c.execute("INSERT INTO projects VALUES(?,?,?,?,?)",(p,u,name,time.time(),json.dumps(state)))
    return db.project(u,p)
@app.get("/api/projects/{p}")
def read(p:str,u=Depends(current)): return db.project(u,p)
@app.patch("/api/projects/{p}")
def rename(p:str,body:ProjectName,u=Depends(current)):
    db.project(u,p)
    if not body.name.strip(): raise ValueError("Enter a project name.")
    with db.conn() as c: c.execute("UPDATE projects SET name=? WHERE id=? AND user_id=?",(body.name.strip(),p,u))
    return db.project(u,p)
def busy(s):
    if s["job"]["status"]=="running": raise HTTPException(409,"Training is running. Wait until it finishes.")
@app.delete("/api/projects/{p}")
def delete(p:str,u=Depends(current)):
    with lock:
        s=db.project(u,p)["state"]; busy(s)
        with db.conn() as c: c.execute("DELETE FROM projects WHERE id=? AND user_id=?",(p,u))
        shutil.rmtree(db.folder(u,p),ignore_errors=True)
    return {"ok":True}

def active(u,p,s): return db.folder(u,p,s["dataset"]["id"])
def original(u,p,s): return pd.read_pickle(active(u,p,s)/"source.pkl")
def cleaned(u,p,s): return pd.read_pickle(active(u,p,s)/"clean.pkl")
def bundle(u,p,s): return joblib.load(active(u,p,s)/"model.joblib")
def utc(): return datetime.now(timezone.utc).isoformat()
def ingest(u,p,name,raw):
    with lock:
        s=db.project(u,p)["state"]; busy(s)
        try: df=data.parse(raw,name)
        except Exception as e: raise ValueError("Dataset validation failed: "+str(e)) from e
        version=db.uid(); d=db.folder(u,p,version); d.mkdir(parents=True)
        try:
            (d/("source"+Path(name).suffix.lower())).write_bytes(raw)
            df.to_pickle(d/"source.pkl")
            meta={"id":version,"name":Path(name).name,"rows":len(df),"columns":list(df.columns),"size_bytes":len(raw),"uploaded_at":utc()}
            (d/"metadata.json").write_text(json.dumps(meta))
            new=db.blank(); new["dataset"]=meta; new["versions"]=s["versions"]+[meta]; new["models"]=s["models"]
            db.save(u,p,new,"dataset_validated")
        except Exception:
            shutil.rmtree(d,ignore_errors=True); raise
        return db.project(u,p)
@app.post("/api/projects/{p}/upload")
async def upload(p:str,file:UploadFile=File(...),u=Depends(current)):
    db.project(u,p)
    raw=await file.read(data.MAX_BYTES+1)
    return ingest(u,p,file.filename or "",raw)

@app.post("/api/projects/{p}/image-upload")
async def image_upload(p:str,file:UploadFile=File(...),u=Depends(current)):
    """Persist a validated image ZIP in an image-specific, non-tabular state path."""
    with lock:
        project=db.project(u,p); s=project["state"]
        raw=await file.read(250*1024*1024+1)
        name=file.filename or ""
        if not name.lower().endswith(".zip"): raise ValueError("Image datasets must be uploaded as a ZIP archive.")
        profile=modalities.profile_image_zip(raw)
        version=db.uid(); d=db.folder(u,p,version); d.mkdir(parents=True)
        (d/"image_dataset.zip").write_bytes(raw)
        meta={"id":version,"name":Path(name).name,"size_bytes":len(raw),"uploaded_at":utc(),"modality":"image","images":profile["total_images"],"classes":profile["classes"]}
        s["image_dataset"]={"id":version,"metadata":meta,"profile":profile,"status":"validated"}
        db.save(u,p,s,"image_dataset_validated")
        return db.project(u,p)

@app.get("/api/projects/{p}/image-profile")
def image_profile(p:str,u=Depends(current)):
    s=db.project(u,p)["state"]
    if not s.get("image_dataset"): raise ValueError("Upload and validate an image dataset first.")
    return s["image_dataset"]["profile"]

@app.get("/api/projects/{p}/image-preview/{version}/{entry:path}")
def image_preview(p:str,version:str,entry:str,u=Depends(current)):
    s=db.project(u,p)["state"]
    if not s.get("image_dataset") or s["image_dataset"]["id"]!=version: raise ValueError("Image dataset version not found.")
    safe=Path(entry)
    if safe.is_absolute() or ".." in safe.parts: raise ValueError("Unsafe image path.")
    archive=db.folder(u,p,version)/"image_dataset.zip"
    try:
        with zipfile.ZipFile(archive) as z: content=z.read(safe.as_posix())
    except (KeyError,zipfile.BadZipFile): raise ValueError("Image preview not found.")
    suffix=safe.suffix.lower(); media={".jpg":"image/jpeg",".jpeg":"image/jpeg",".png":"image/png",".webp":"image/webp",".bmp":"image/bmp",".tif":"image/tiff",".tiff":"image/tiff"}.get(suffix,"application/octet-stream")
    return Response(content,media_type=media)

def image_train_job(u,p,job_id,version,mode,epochs):
    started=time.monotonic()
    try:
        s=db.project(u,p)["state"]; raw=(db.folder(u,p,version)/"image_dataset.zip").read_bytes()
        from .torch_vision import train_custom_cnn
        def progress(event):
            with lock:
                state=db.project(u,p)["state"]; job=state.get("image_job",{})
                if job.get("id")!=job_id or job.get("cancel_requested"): raise RuntimeError("Image training cancelled.")
                timeout=int(os.getenv("NEXTGEN_IMAGE_TRAIN_TIMEOUT_SECONDS","1800"))
                if time.monotonic()-started>timeout: raise TimeoutError(f"Image training exceeded {timeout} seconds.")
                job.update(event); job["elapsed_seconds"]=round(time.monotonic()-started,2); job["heartbeat"]=utc(); state["image_job"]=job; db.save(u,p,state,"image_training_progress")
        result=train_custom_cnn(raw,epochs=epochs,progress=progress)
        with lock:
            state=db.project(u,p)["state"]; d=db.folder(u,p,version); import torch
            torch.save({"state_dict":result["model"].state_dict(),"labels":result["labels"],"feature_size":[32,32,3]},d/"image_model.pt")
            state["image_model"]={"id":db.uid(),"artifact":"image_model.pt","trained_at":utc(),"metrics":result["history"][-1],"test_metrics":result.get("test_metrics",{}),"confusion_matrix":result.get("confusion_matrix"),"classification_report":result.get("classification_report"),"history":result.get("history",[]),"train_rows":result["train_rows"],"validation_rows":result["validation_rows"],"test_rows":result.get("test_rows",0),"test_records":result.get("test_records",[]),"labels":result["labels"],"backend":result["backend"]}
            state["image_job"]={"id":job_id,"status":"done","epoch":epochs,"total_epochs":epochs,"elapsed_seconds":round(time.monotonic()-started,2),"history":result["history"]}; db.save(u,p,state,"image_training_completed")
    except Exception as e:
        with lock:
            state=db.project(u,p)["state"]; job=state.get("image_job",{}); job.update({"status":"cancelled" if str(e).startswith("Image training cancelled") else "timeout" if isinstance(e,TimeoutError) else "error","detail":str(e),"elapsed_seconds":round(time.monotonic()-started,2)}); state["image_job"]=job; db.save(u,p,state,"image_training_failed")

@app.post("/api/projects/{p}/image-train")
def image_train(p:str,body:dict=None,u=Depends(current)):
    with lock:
        state=db.project(u,p)["state"]
        if not state.get("image_dataset") or state["image_dataset"].get("status")!="validated": raise ValueError("Validate an image dataset first.")
        if state.get("image_job",{}).get("status") in ("running","cancelling"): raise HTTPException(409,"Image training is already running.")
        mode=(body or {}).get("mode","quick"); epochs=int((body or {}).get("epochs",2))
        if mode not in ("quick","balanced","advanced") or not 1<=epochs<=50: raise ValueError("Choose a valid mode and 1-50 epochs.")
        job_id=db.uid(); state["image_job"]={"id":job_id,"status":"running","mode":mode,"epoch":0,"total_epochs":epochs,"history":[],"started_at":utc()}; db.save(u,p,state,"image_training_started")
        pool.submit(image_train_job,u,p,job_id,state["image_dataset"]["id"],mode,epochs)
        return db.project(u,p)

@app.get("/api/projects/{p}/image-train-status")
def image_train_status(p:str,u=Depends(current)):
    return {"job":db.project(u,p)["state"].get("image_job",{"status":"idle"}),"model":db.project(u,p)["state"].get("image_model")}

@app.get("/api/projects/{p}/image-evaluation")
def image_evaluation(p:str,u=Depends(current)):
    model=db.project(u,p)["state"].get("image_model")
    if not model: raise ValueError("Complete image training before evaluation.")
    return {"metrics":model.get("test_metrics",{}),"confusion_matrix":model.get("confusion_matrix"),"classification_report":model.get("classification_report"),"history":model.get("history",[]),"partitions":{"train":model.get("train_rows"),"validation":model.get("validation_rows"),"test":model.get("test_rows")},"model":model.get("backend"),"note":"Metrics are from the independent held-out test partition; it was not used for model selection."}

@app.get("/api/projects/{p}/image-evaluation-results")
def image_evaluation_results(p:str,page:int=1,page_size:int=25,correct:bool|None=None,klass:str|None=None,min_confidence:float|None=None,search:str|None=None,u=Depends(current)):
    state=db.project(u,p)["state"]; model=state.get("image_model",{}); rows=list(model.get("test_records",[]))
    if correct is not None: rows=[x for x in rows if x.get("correct")==correct]
    if klass: rows=[x for x in rows if x.get("ground_truth")==klass or x.get("predicted")==klass]
    if min_confidence is not None: rows=[x for x in rows if float(x.get("probability",0))>=min_confidence]
    if search: rows=[x for x in rows if search.lower() in str(x.get("file","")).lower() or search.lower() in str(x.get("ground_truth","")).lower() or search.lower() in str(x.get("predicted","")).lower()]
    page=max(1,page); page_size=min(100,max(1,page_size)); total=len(rows); start=(page-1)*page_size
    return {"records":rows[start:start+page_size],"page":page,"page_size":page_size,"total":total,"pages":(total+page_size-1)//page_size if total else 0,"dataset_version":state.get("image_dataset",{}).get("id"),"model_version":model.get("id")}

@app.get("/api/projects/{p}/image-evaluation-results/{image_id}/thumbnail")
def image_evaluation_thumbnail(p:str,image_id:str,u=Depends(current)):
    state=db.project(u,p)["state"]; record=next((x for x in state.get("image_model",{}).get("test_records",[]) if x.get("image_id")==image_id),None)
    if not record: raise ValueError("Evaluation image not found.")
    archive=db.folder(u,p,state["image_dataset"]["id"])/"image_dataset.zip"
    with zipfile.ZipFile(archive) as z: content=z.read(record["file"])
    return Response(content,media_type="image/png",headers={"X-Dataset-Version":state["image_dataset"]["id"],"Cache-Control":"private, max-age=60"})

def _predict_image(raw,model_meta,artifact):
    import torch
    from PIL import Image,UnidentifiedImageError
    from .torch_vision import custom_cnn
    try:
        with Image.open(io.BytesIO(raw)) as im: im.verify()
        with Image.open(io.BytesIO(raw)) as im: arr=np.asarray(im.convert("RGB").resize((32,32)),dtype=np.float32).transpose(2,0,1)/255
    except (UnidentifiedImageError,OSError,ValueError) as e: raise ValueError("Unsupported or corrupted image.") from e
    model=custom_cnn(len(model_meta["labels"])); state=torch.load(artifact,map_location="cpu",weights_only=True); model.load_state_dict(state["state_dict"]); model.eval(); started=time.perf_counter()
    with torch.no_grad(): probs=torch.softmax(model(torch.tensor(arr[None])),dim=1)[0].numpy()
    order=np.argsort(-probs); results=[{"class":model_meta["labels"][int(i)],"probability":float(probs[i])} for i in order]
    return {"prediction":results[0]["class"],"probability":results[0]["probability"],"top_k":results,"inference_seconds":time.perf_counter()-started}

@app.post("/api/projects/{p}/image-predict")
async def image_predict(p:str,file:UploadFile=File(...),u=Depends(current)):
    state=db.project(u,p)["state"]; meta=state.get("image_model")
    if not meta: raise ValueError("Complete image training before prediction.")
    raw=await file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise ValueError("Image exceeds the 10 MB prediction limit.")
    result=_predict_image(raw,meta,db.folder(u,p,state["image_dataset"]["id"])/meta["artifact"]); result.update({"file":file.filename,"timestamp":utc()})
    state.setdefault("image_predictions",[]).append(result); db.save(u,p,state,"image_prediction"); return result

@app.post("/api/projects/{p}/image-predict-batch")
async def image_predict_batch(p:str,files:list[UploadFile]=File(...),u=Depends(current)):
    state=db.project(u,p)["state"]; meta=state.get("image_model")
    if not meta: raise ValueError("Complete image training before prediction.")
    if len(files)>100: raise ValueError("Batch prediction is limited to 100 images.")
    artifact=db.folder(u,p,state["image_dataset"]["id"])/meta["artifact"]; results=[]
    for file in files:
        raw=await file.read(10*1024*1024+1)
        candidates=[(file.filename,raw)]
        if (file.filename or "").lower().endswith(".zip"):
            if len(raw)>250*1024*1024: raise ValueError("Prediction archive exceeds 250 MB.")
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    members=[x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in modalities.IMAGE_EXTENSIONS]
                    if len(members)>100: raise ValueError("Prediction archive exceeds 100 images.")
                    if sum(x.file_size for x in members)>500*1024*1024: raise ValueError("Prediction archive expands beyond 500 MB.")
                    candidates=[(x.filename,z.read(x)) for x in members]
            except zipfile.BadZipFile: candidates=[(file.filename,raw)]
        for name,content in candidates:
            try: results.append({"file":name,**_predict_image(content,meta,artifact)})
            except ValueError as e: results.append({"file":name,"error":str(e)})
    batch={"id":db.uid(),"timestamp":utc(),"rows":len(results),"results":results}; state.setdefault("image_prediction_history",[]).append(batch); db.save(u,p,state,"image_batch_prediction"); return batch

def image_batch_job(u,p,job_id,items):
    try:
        state=db.project(u,p)["state"]; meta=state["image_model"]; artifact=db.folder(u,p,state["image_dataset"]["id"])/meta["artifact"]
        results=[]; total=len(items); started=time.monotonic()
        for index,(name,raw) in enumerate(items):
            delay=float(os.getenv("NEXTGEN_IMAGE_BATCH_DELAY_SECONDS","0")) if os.getenv("NEXTGEN_ENV")=="test" else 0
            if delay>0: time.sleep(delay)
            state=db.project(u,p)["state"]; job=state.get("image_batch_jobs",{}).get(job_id,{})
            if job.get("cancel_requested"): job.update({"status":"cancelled","finished_at":utc()}); state["image_batch_jobs"][job_id]=job; db.save(u,p,state,"image_batch_cancelled"); return
            timeout=float(job.get("timeout_seconds", float(os.getenv("NEXTGEN_IMAGE_BATCH_TIMEOUT_SECONDS","300")) if os.getenv("NEXTGEN_ENV")=="test" else 300))
            if time.monotonic()-started>timeout:
                job.update({"status":"timeout","finished_at":utc()}); state["image_batch_jobs"][job_id]=job; db.save(u,p,state,"image_batch_timeout"); return
            try: results.append({"file":name,**_predict_image(raw,meta,artifact)})
            except Exception as exc: results.append({"file":name,"error":str(exc)})
            job.update({"status":"running","processed":index+1,"successful":sum("error" not in x for x in results),"failed":sum("error" in x for x in results),"total":total,"results":results,"heartbeat":utc()}); state["image_batch_jobs"][job_id]=job; db.save(u,p,state,"image_batch_progress")
        batch={"id":job_id,"timestamp":utc(),"rows":len(results),"results":results}; state.setdefault("image_prediction_history",[]).append(batch)
        state["image_batch_jobs"][job_id].update({"status":"completed","finished_at":utc(),"batch_id":job_id,"results":results}); db.save(u,p,state,"image_batch_completed")
    except Exception as exc:
        state=db.project(u,p)["state"]; state.setdefault("image_batch_jobs",{}).setdefault(job_id,{}).update({"status":"failed","error":str(exc),"finished_at":utc()}); db.save(u,p,state,"image_batch_failed")

@app.post("/api/projects/{p}/image-batch-jobs")
async def image_batch_job_start(p:str,files:list[UploadFile]=File(...),u=Depends(current)):
    state=db.project(u,p)["state"]
    if not state.get("image_model"): raise ValueError("Complete image training before batch inference.")
    jobs=state.setdefault("image_batch_jobs",{}); active_job=next((x for x in jobs.values() if x.get("status") in ("queued","running")),None)
    if active_job: raise HTTPException(409,"An image batch job is already running.")
    items=[]
    for file in files:
        raw=await file.read(10*1024*1024+1)
        if (file.filename or "").lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as z: items.extend((m.filename,z.read(m)) for m in z.infolist() if not m.is_dir() and Path(m.filename).suffix.lower() in modalities.IMAGE_EXTENSIONS)
        else: items.append((file.filename or "image",raw))
    if not items or len(items)>100: raise ValueError("Batch must contain 1 to 100 images.")
    job_id=db.uid(); store=db.folder(u,p,state["image_dataset"]["id"])/"batch_jobs"/job_id; store.mkdir(parents=True)
    for i,(name,content) in enumerate(items): (store/f"{i}.bin").write_bytes(content)
    jobs[job_id]={"id":job_id,"status":"queued","processed":0,"successful":0,"failed":0,"total":len(items),"created_at":utc(),"storage":str(store),"names":[x[0] for x in items]}; db.save(u,p,state,"image_batch_queued"); pool.submit(image_batch_job,u,p,job_id,items); return jobs[job_id]

@app.get("/api/projects/{p}/image-batch-jobs/{job_id}")
def image_batch_job_status(p:str,job_id:str,u=Depends(current)):
    return db.project(u,p)["state"].get("image_batch_jobs",{}).get(job_id) or (_ for _ in ()).throw(ValueError("Batch job not found."))

@app.post("/api/projects/{p}/image-batch-jobs/{job_id}/cancel")
def image_batch_job_cancel(p:str,job_id:str,u=Depends(current)):
    state=db.project(u,p)["state"]; job=state.get("image_batch_jobs",{}).get(job_id)
    if not job: raise ValueError("Batch job not found.")
    if job.get("status") in ("completed","failed","cancelled","timeout"): return job
    job["cancel_requested"]=True; job["status"]="cancelling"; db.save(u,p,state,"image_batch_cancel_requested"); return job

@app.post("/api/projects/{p}/image-batch-jobs/{job_id}/retry")
def image_batch_job_retry(p:str,job_id:str,u=Depends(current)):
    state=db.project(u,p)["state"]; old=state.get("image_batch_jobs",{}).get(job_id)
    if not old: raise ValueError("Batch job not found.")
    if old.get("status") not in ("cancelled","timeout","failed"): raise ValueError("Only cancelled, timed-out or failed jobs can be retried.")
    active_job=next((x for x in state.get("image_batch_jobs",{}).values() if x.get("status") in ("queued","running","cancelling")),None)
    if active_job: raise HTTPException(409,"An image batch job is already running.")
    store=Path(old.get("storage","")); items=[(name,(store/f"{i}.bin").read_bytes()) for i,name in enumerate(old.get("names",[])) if (store/f"{i}.bin").exists()]
    if not items: raise ValueError("Retry input files are unavailable.")
    new_id=db.uid(); state.setdefault("image_batch_jobs",{})[new_id]={"id":new_id,"status":"queued","processed":0,"successful":0,"failed":0,"total":len(items),"created_at":utc(),"storage":str(store),"names":[x[0] for x in items],"retry_of":job_id,"timeout_seconds":300}; db.save(u,p,state,"image_batch_retry_queued"); pool.submit(image_batch_job,u,p,new_id,items); return state["image_batch_jobs"][new_id]

@app.get("/api/projects/{p}/image-prediction-history")
def image_prediction_history(p:str,u=Depends(current)): return db.project(u,p)["state"].get("image_prediction_history",[])

@app.get("/api/projects/{p}/image-predictions/{batch}/json")
def image_predictions_json(p:str,batch:str,u=Depends(current)):
    rows=next((x for x in db.project(u,p)["state"].get("image_prediction_history",[]) if x["id"]==batch),None)
    if not rows: raise ValueError("Prediction batch not found.")
    return JSONResponse(rows,headers={"Content-Disposition":f"attachment; filename=image_predictions_{batch}.json"})

@app.get("/api/projects/{p}/image-predictions/{batch}/csv")
def image_predictions_csv(p:str,batch:str,u=Depends(current)):
    rows=next((x for x in db.project(u,p)["state"].get("image_prediction_history",[]) if x["id"]==batch),None)
    if not rows: raise ValueError("Prediction batch not found.")
    out=io.StringIO(); out.write("file,prediction,probability,inference_seconds,error\n")
    for x in rows["results"]: out.write(",".join(str(x.get(k,"")) for k in ("file","prediction","probability","inference_seconds","error"))+"\n")
    return Response(out.getvalue(),media_type="text/csv",headers={"Content-Disposition":f"attachment; filename=image_predictions_{batch}.csv"})

@app.get("/api/projects/{p}/image-predictions/{batch}/xlsx")
def image_predictions_xlsx(p:str,batch:str,u=Depends(current)):
    rows=next((x for x in db.project(u,p)["state"].get("image_prediction_history",[]) if x["id"]==batch),None)
    if not rows: raise ValueError("Prediction batch not found.")
    import openpyxl
    out=io.BytesIO(); wb=openpyxl.Workbook(); ws=wb.active; ws.title="Predictions"; ws.append(["file","prediction","probability","inference_seconds","error"])
    for x in rows["results"]: ws.append([x.get(k) for k in ("file","prediction","probability","inference_seconds","error")])
    wb.save(out); return Response(out.getvalue(),media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",headers={"Content-Disposition":f"attachment; filename=image_predictions_{batch}.xlsx"})

@app.post("/api/projects/{p}/image-rules")
def image_rules_save(p:str,body:dict,u=Depends(current)):
    rules=body.get("rules",[]); fallback=str(body.get("fallback_action","Review prediction manually"))[:500]
    if not isinstance(rules,list) or len(rules)>100: raise ValueError("Rules must be a list of at most 100 items.")
    clean=[]
    for r in rules:
        if not isinstance(r,dict) or not str(r.get("predicted_class","")).strip() or not str(r.get("action","")).strip(): raise ValueError("Each rule needs a predicted class and action.")
        threshold=float(r.get("min_probability",0));
        if not 0<=threshold<=1: raise ValueError("Rule probability must be between 0 and 1.")
        clean.append({"predicted_class":str(r["predicted_class"]),"min_probability":threshold,"action":str(r["action"])[:500],"priority":int(r.get("priority",0)),"human_review":bool(r.get("human_review",False)),"description":str(r.get("description",""))[:1000]})
    s=db.project(u,p)["state"]; s["image_rules"]={"version":db.uid(),"rules":sorted(clean,key=lambda x:-x["priority"]),"fallback_action":fallback,"updated_at":utc()}; db.save(u,p,s,"image_rules_saved"); return s["image_rules"]

@app.get("/api/projects/{p}/image-decisions")
def image_decisions(p:str,u=Depends(current)):
    s=db.project(u,p)["state"]; rules=s.get("image_rules",{}); decisions=[]
    for batch in s.get("image_prediction_history",[]):
        for i,pred in enumerate(batch.get("results",[])):
            if pred.get("error"): continue
            match=next((r for r in rules.get("rules",[]) if r["predicted_class"]==pred.get("prediction") and pred.get("probability",0)>=r["min_probability"]),None)
            decisions.append({"id":f"{batch['id']}:{i}","prediction_id":f"{batch['id']}:{i}","model_version":s.get("image_model",{}).get("id"),"timestamp":batch["timestamp"],"prediction":pred["prediction"],"probability":pred["probability"],"action":match["action"] if match else rules.get("fallback_action","Review prediction manually"),"priority":match["priority"] if match else 0,"human_review":match["human_review"] if match else True,"rule_version":rules.get("version"),"status":"pending"})
    s["image_decisions"]=decisions; db.save(u,p,s,"image_decisions_generated"); return {"decisions":decisions}

@app.post("/api/projects/{p}/image-review")
def image_review(p:str,body:dict,u=Depends(current)):
    s=db.project(u,p)["state"]; did=str(body.get("decision_id","")); item=next((x for x in s.get("image_decisions",[]) if x["id"]==did),None)
    if not item: raise ValueError("Decision not found.")
    status=body.get("status");
    if status not in ("approved","rejected","needs_review"): raise ValueError("Invalid review status.")
    entry={"decision_id":did,"status":status,"corrected_class":body.get("corrected_class"),"comment":str(body.get("comment",""))[:2000],"timestamp":utc(),"original_prediction":item["prediction"],"original_action":item["action"]}
    s.setdefault("image_review_history",[]).append(entry); item["status"]=status; db.save(u,p,s,"image_review_recorded"); return entry

@app.get("/api/projects/{p}/image-monitor")
def image_monitor(p:str,u=Depends(current)):
    """Return persisted image-prediction monitoring facts, without inferring accuracy."""
    s=db.project(u,p)["state"]
    history=s.get("image_prediction_history",[])
    rows=[r for b in history for r in b.get("results",[]) if not r.get("error")]
    counts={}
    probabilities=[]; latencies=[]
    for r in rows:
        label=str(r.get("prediction")); counts[label]=counts.get(label,0)+1
        if isinstance(r.get("probability"),(int,float)): probabilities.append(float(r["probability"]))
        if isinstance(r.get("inference_seconds"),(int,float)): latencies.append(float(r["inference_seconds"]))
    reviews=s.get("image_review_history",[])
    return {"model_version":s.get("image_model",{}).get("id"),"total_predictions":len(rows),
            "predicted_class_distribution":counts,"probability_summary":{
                "count":len(probabilities),"mean":round(sum(probabilities)/len(probabilities),6) if probabilities else None,
                "low_confidence_count":sum(x<.7 for x in probabilities)},
            "inference_latency":{"count":len(latencies),"mean_seconds":round(sum(latencies)/len(latencies),6) if latencies else None,
                "p95_seconds":round(sorted(latencies)[max(0,int(len(latencies)*.95)-1)],6) if latencies else None},
            "reviews":{"total":len(reviews),"approved":sum(x.get("status")=="approved" for x in reviews),
                "rejected":sum(x.get("status")=="rejected" for x in reviews),"corrected":sum(bool(x.get("corrected_class")) for x in reviews)},
            "batches":[{"timestamp":b.get("timestamp"),"rows":b.get("rows",0),"model_version":b.get("model_version")} for b in history],
            "limitations":["Prediction confidence is not accuracy.","Performance metrics require verified ground-truth labels."]}

@app.post("/api/projects/{p}/image-gradcam")
async def image_gradcam(p:str,file:UploadFile=File(...),u=Depends(current)):
    state=db.project(u,p)["state"]; meta=state.get("image_model")
    if not meta: raise ValueError("Complete image training before Grad-CAM.")
    raw=await file.read(10*1024*1024+1); from .torch_vision import gradcam
    result=gradcam(raw,meta["labels"],db.folder(u,p,state["image_dataset"]["id"])/meta["artifact"])
    return Response(result["heatmap_png"],media_type="image/png",headers={"X-Grad-CAM-Class":result["class"],"X-Grad-CAM-Method":result["method"]})

@app.post("/api/projects/{p}/image-cancel")
def image_cancel(p:str,u=Depends(current)):
    with lock:
        state=db.project(u,p)["state"]
        if state.get("image_job",{}).get("status")!="running": raise ValueError("No image training job is running.")
        state["image_job"]["cancel_requested"]=True; state["image_job"]["status"]="cancelling"; db.save(u,p,state,"image_training_cancel_requested"); return db.project(u,p)
@app.get("/api/samples")
def samples(u=Depends(current)):
    return sorted(x.name for x in (BASE/"sample_data").glob("*.csv"))
@app.post("/api/projects/{p}/sample/{name}")
def sample(p:str,name:str,u=Depends(current)):
    if name not in samples(u): raise KeyError("Sample not found.")
    return ingest(u,p,name,(BASE/"sample_data"/name).read_bytes())
@app.get("/api/projects/{p}/datasets/{version}")
def source_download(p:str,version:str,u=Depends(current)):
    s=db.project(u,p)["state"]; meta=next((m for m in s["versions"] if m["id"]==version),None)
    if not meta: raise KeyError("Dataset not found.")
    return FileResponse(db.folder(u,p,version)/("source"+Path(meta["name"]).suffix.lower()),filename=meta["name"])
@app.get("/api/projects/{p}/stages/{stage}")
def result(p:str,stage:str,u=Depends(current)):
    s=db.project(u,p)["state"]; db.check_stage(s,stage)
    return {"stage":stage,"completed":stage in s["completed"],"result":s["results"].get(stage)}
def config(df,body):
    task=body.get("task"); target=body.get("target") or None; group=body.get("group") or None; date=body.get("date") or None
    if task not in ["classification","regression","forecasting","clustering","anomaly"]: raise ValueError("Choose a supported task.")
    if task in ("classification","regression","forecasting") and target not in df: raise ValueError("Choose a valid target column.")
    if task in ("clustering","anomaly"): target=None
    if group and (group not in df or group==target or task not in ("classification","regression")): raise ValueError("Invalid grouping column.")
    if task=="forecasting" and (date not in df or date==target): raise ValueError("Choose a valid timestamp column.")
    metrics={"classification":["f1","accuracy","precision","recall","roc_auc"],"regression":["rmse","mae","r2"],"forecasting":["rmse","mae","r2"],"clustering":["silhouette"],"anomaly":["alert_stability"]}
    m=body.get("metric") or metrics[task][0]
    if m not in metrics[task]: raise ValueError("Choose a metric for this task.")
    excl=body.get("exclude",[])
    if not isinstance(excl,list) or any(c not in df.columns for c in excl): raise ValueError("Invalid excluded columns.")
    return {"task":task,"target":target,"date":date,"group":group,"metric":m,"exclude":excl}
def train_job(u,p,version,job_id):
    try:
        started=time.monotonic()
        def progress(done,total,current,scores):
            with lock:
                s=db.project(u,p)["state"]
                if s.get("job",{}).get("id")!=job_id: return
                if s["job"].get("cancel_requested"): raise RuntimeError("Training cancelled by user.")
                timeout=int(os.getenv("NEXTGEN_TRAIN_TIMEOUT_SECONDS","1800"))
                if time.monotonic()-started>timeout: raise TimeoutError(f"Training exceeded the {timeout}-second safety timeout.")
                s["job"].update({"status":"running","current_model":current,"completed_models":done,"total_models":total,"elapsed_seconds":round(time.monotonic()-started,1),"leaderboard":scores,"heartbeat":utc()})
                db.save(u,p,s,"training_progress")
        s=db.project(u,p)["state"]; b=ml.train(cleaned(u,p,s),s["results"]["task"]["selection"],s["results"]["features"],progress)
        with lock:
            s=db.project(u,p)["state"]
            if s["dataset"]["id"]!=version: return
            d=active(u,p,s); tmp=d/"model.tmp"; joblib.dump(b,tmp); tmp.replace(d/"model.joblib")
            model={"id":db.uid(),"dataset_id":version,"trained_at":utc(),"selected":b["training"]["selected"],"metric":b["training"]["metric"],"validation_score":b["training"]["validation_score"]}
            s["models"].append(model); s["active_model"]=model; db.finish(s,"train",b["training"]|{"model_version":model["id"]})
            s["job"]={"status":"done","id":job_id,"completed_models":len(b["training"].get("candidates",[])),"total_models":len(b["training"].get("candidates",[])),"elapsed_seconds":round(time.monotonic()-started,1)}; db.save(u,p,s,"model_trained")
    except Exception as e:
        log.exception("Training failed")
        with lock:
            s=db.project(u,p)["state"]; s["job"]={"status":"cancelled" if isinstance(e,RuntimeError) and str(e).startswith("Training cancelled") else "timeout" if isinstance(e,TimeoutError) else "error","detail":str(e),"id":job_id}; db.save(u,p,s,"training_failed")

@app.post("/api/projects/{p}/cancel-training")
def cancel_training(p:str,u=Depends(current)):
    with lock:
        s=db.project(u,p)["state"]
        if s.get("job",{}).get("status")!="running": raise ValueError("No training job is currently running.")
        s["job"]["cancel_requested"]=True; s["job"]["status"]="cancelling"; db.save(u,p,s,"training_cancel_requested")
        return db.project(u,p)
def records_to_json(X): return data.plain(X.replace({np.nan:None}).to_dict("records"))
def predict_and_save(u,p,s,body):
    b=bundle(u,p,s); records=body.get("records"); horizon=int(body.get("horizon",5))
    result=ml.predict(b,records,horizon)
    actual=body.get("actual")
    outcome=None
    if actual is not None:
        if b["task"] not in ("classification","regression") or not isinstance(actual,list) or len(actual)!=len(result): raise ValueError("Actual outcomes must match prediction rows for supervised tasks.")
        if any(v is None for v in actual): raise ValueError("Actual outcome column contains missing values. Remove it or supply every actual outcome.")
        if b["task"]=="classification":
            yy=[str(v) for v in actual]; pp=[str(r["prediction"]) for r in result]
            outcome={"accuracy":ml.metric_value("classification","accuracy",yy,pp),"f1":ml.metric_value("classification","f1",yy,pp)}
        else:
            yy=np.asarray(actual,dtype=float); pp=np.asarray([r["prediction"] for r in result],dtype=float)
            if not np.isfinite(yy).all(): raise ValueError("Actual outcomes must be finite.")
            outcome={m:ml.metric_value("regression",m,yy,pp) for m in ("mae","rmse")}
    batch={"id":db.uid(),"timestamp":utc(),"model_version":s["active_model"]["id"],"rows":len(result),"outcomes":data.plain(outcome)}
    d=active(u,p,s)/"predictions"; d.mkdir(exist_ok=True)
    (d/(batch["id"]+".json")).write_text(json.dumps(data.plain({"batch":batch,"inputs":records,"predictions":result,"actual":actual}),allow_nan=False))
    history=s.get("prediction_history",[]); history.append(batch); s["prediction_history"]=history
    for x in ["decisions","review","monitor","reports"]:
        if x in s["completed"]: s["completed"].remove(x)
        s["results"].pop(x,None)
    return batch|{"preview":result[:25],"preview_note":"Preview at most 25; export contains every prediction.","history":history}
def latest(u,p,s):
    batch=s["prediction_history"][-1]
    return json.loads((active(u,p,s)/"predictions"/(batch["id"]+".json")).read_text())
def decisions(u,p,s):
    batch=latest(u,p,s); task=s["results"]["task"]["selection"]["task"]
    recommendations=[]
    for i,r in enumerate(batch["predictions"][:25]):
        if task=="classification":
            confidence=r.get("max_probability"); action="Prioritize human review" if confidence is not None and confidence<.7 else "Review predicted class against business policy"
            evidence=f"Predicted class: {r['prediction']}; max model probability: {confidence:.3f}." if confidence is not None else f"Predicted class: {r['prediction']}."
        elif task=="anomaly": action="Investigate unusual record" if r["prediction"]==-1 else "Retain for routine monitoring"; evidence=f"Model anomaly label: {r['prediction']}."
        elif task=="clustering": action="Inspect segment characteristics before defining actions"; evidence=f"Assigned cluster: {r['prediction']}."
        else: action="Compare predicted value with operational thresholds and capacity"; evidence=f"Model estimate: {r['prediction']:.6g}."
        recommendations.append({"id":f"{batch['batch']['id']}:{i}","record":i+1,"action":action,"evidence":evidence,"expected_impact":None,"limitation":"No causal impact model or domain policy supplied; human approval required.","status":"pending"})
    return {"batch":batch["batch"]["id"],"engine":"Deterministic evidence-based rules (not LLM-generated)","recommendations":recommendations,"note":"Up to 25 review items per batch; numerical outputs come from the actual model."}
def monitor(u,p,s):
    batch=latest(u,p,s); rec=batch["inputs"]; baseline=cleaned(u,p,s); schema=bundle(u,p,s)["schema"]; drift=[]
    if rec:
        incoming=pd.DataFrame(rec)
        for c,k in schema.items():
            if k=="numeric":
                a=pd.to_numeric(baseline[c],errors="coerce").dropna(); b=pd.to_numeric(incoming[c],errors="coerce").dropna()
                sd=a.std(); value=float(abs(b.mean()-a.mean())/sd) if len(b) and sd>0 else None
                drift.append({"feature":c,"method":"Absolute standardized mean difference","score":value,"flag":bool(value is not None and value>=.5 and len(b)>=20)})
            elif k=="categorical":
                a=baseline[c].fillna("(missing)").astype(str).value_counts(normalize=True); b=incoming[c].fillna("(missing)").astype(str).value_counts(normalize=True)
                value=float(a.subtract(b,fill_value=0).abs().sum()/2)
                drift.append({"feature":c,"method":"Total variation distance","score":value,"flag":bool(value>=.2 and len(incoming)>=20)})
    return data.plain({"reference_rows":len(baseline),"incoming_rows":batch["batch"]["rows"],"drift":drift,"performance_on_user_supplied_outcomes":batch["batch"]["outcomes"],"recommendation":"No comparable incoming feature rows; drift not measured." if not drift else "Investigate flagged features and validate on labeled outcomes before retraining." if any(r["flag"] for r in drift) else "No flag under these heuristic thresholds; not proof of no drift.","limitations":"Exploratory drift vs cleaned dataset, not a formal significance test. Flags suppressed under 20 input rows. No degradation claim without outcomes."})
@app.post("/api/projects/{p}/stages/{stage}")
def run_stage(p:str,stage:str,body:dict,u=Depends(current)):
    with lock:
        s=db.project(u,p)["state"]; db.check_stage(s,stage); busy(s)
        if stage in s["completed"] and stage not in ("predict","decisions","review","monitor","reports"): return db.project(u,p)
        d=active(u,p,s)
        if stage=="profile":
            df=original(u,p,s); r=data.profile(df)|{"discovery":data.discovery(df)}
        elif stage=="task":
            df=original(u,p,s); r={"selection":config(df,body),"discovery":data.discovery(df)}
        elif stage=="clean":
            df,r=data.clean(original(u,p,s),s["results"]["task"]["selection"]); df.to_pickle(d/"clean.pkl"); df.to_csv(d/"clean.csv",index=False)
        elif stage=="eda": r=data.eda(cleaned(u,p,s),s["results"]["task"]["selection"])
        elif stage=="features": r=ml.feature_plan(cleaned(u,p,s),s["results"]["task"]["selection"])
        elif stage=="train":
            job_id=db.uid(); mode=(body or {}).get("training_mode","balanced")
            if mode not in ("quick","balanced","advanced"): raise ValueError("Training mode must be quick, balanced, or advanced.")
            s["results"].setdefault("task",{}).setdefault("selection",{})["training_mode"]=mode
            s["job"]={"status":"running","id":job_id,"started_at":utc(),"completed_models":0,"total_models":0,"current_model":None,"leaderboard":[]}; db.save(u,p,s,"training_queued")
            pool.submit(train_job,u,p,s["dataset"]["id"],job_id); return db.project(u,p)
        elif stage=="evaluate": r=bundle(u,p,s)["evaluation"]
        elif stage=="explain": r=bundle(u,p,s)["explanation"]
        elif stage=="predict": r=predict_and_save(u,p,s,body)
        elif stage=="decisions": r=decisions(u,p,s)
        elif stage=="review":
            items=s["results"]["decisions"]["recommendations"]; i=int(body.get("index",0)); status=body.get("status"); comment=str(body.get("comment",""))[:2000]
            if not 0<=i<len(items) or status not in ("approved","rejected","needs_review"): raise ValueError("Choose a valid recommendation and review decision.")
            item=items[i]; item["status"]=status; entry={"id":item["id"],"status":status,"comment":comment,"timestamp":utc()}
            s.setdefault("review_history",[]).append(entry); r={"current":items,"history":s["review_history"]}
            if "reports" in s["completed"]: s["completed"].remove("reports"); s["results"].pop("reports",None)
        elif stage=="monitor": r=image_monitor(p,u) if s.get("modality")=="image" else monitor(u,p,s)
        elif stage=="reports": r={"generated_at":utc(),"completed_stages":s["completed"]+["reports"],"formats":["JSON","PDF","XLSX","CSV prediction records"]}
        else: raise ValueError("Unknown stage.")
        db.finish(s,stage,data.plain(r)); db.save(u,p,s,stage+"_completed")
        return db.project(u,p)

@app.post("/api/projects/{p}/rerun-evaluation")
def rerun_evaluation(p:str,body:dict=None,u=Depends(current)):
    """Reset model-dependent stages so training/evaluation can be rerun cleanly."""
    with lock:
        project=db.project(u,p); s=project["state"]; busy(s)
        if not s.get("dataset") or "task" not in s.get("completed",[]):
            raise ValueError("Complete dataset profiling and task selection before rerunning evaluation.")
        choice=(body or {}).get("model","auto")
        allowed={"auto","Logistic regression","Decision tree","Random forest","Extra trees","Gradient boosting"}
        if choice not in allowed: raise ValueError("Unsupported model selection.")
        mode=(body or {}).get("training_mode","balanced")
        if mode not in ("quick","balanced","advanced"): raise ValueError("Training mode must be quick, balanced, or advanced.")
        keep=[x for x in s["completed"] if x in ("profile","task")]
        s["completed"]=keep
        for key in ("clean","eda","features","train","evaluate","explain","predict","decisions","review","monitor","reports"):
            s["results"].pop(key,None)
        s["results"]["task"]["selection"]["random_state"]=secrets.randbelow(2_000_000_000)+1
        s["results"]["task"]["selection"]["model_choice"]=choice
        s["results"]["task"]["selection"]["training_mode"]=mode
        s["job"]={"status":"idle"}
        db.save(u,p,s,"evaluation_rerun_requested")
        return db.project(u,p)
@app.post("/api/projects/{p}/predict-file")
async def predict_file(p:str,file:UploadFile=File(...),u=Depends(current)):
    state=db.project(u,p)["state"]; db.check_stage(state,"predict"); busy(state)
    raw=await file.read(data.MAX_BYTES+1)
    # Prediction files may have a single row; same file and schema limits, without the ingestion minimum.
    if not raw or len(raw)>data.MAX_BYTES: raise ValueError("File empty or too large.")
    ext=Path(file.filename or "").suffix.lower()
    try:
        if ext not in (".csv",".xlsx",".xls"): raise ValueError("Prediction files must be CSV or Excel.")
        frame=data.parse(raw,file.filename,min_rows=1)
        if len(frame)>10000: raise ValueError("Prediction batch exceeds 10,000 rows.")
    except Exception as e: raise ValueError("Prediction file parsing failed: "+str(e)) from e
    with lock:
        s=db.project(u,p)["state"]; db.check_stage(s,"predict"); busy(s)
        target=s["results"]["task"]["selection"].get("target")
        actual=data.plain(frame.pop(target).tolist()) if target in frame else None
        r=predict_and_save(u,p,s,{"records":records_to_json(frame),"actual":actual}); db.finish(s,"predict",r); db.save(u,p,s,"batch_prediction")
        return db.project(u,p)
@app.get("/api/projects/{p}/predictions/{batch}/csv")
def download_prediction(p:str,batch:str,u=Depends(current)):
    s=db.project(u,p)["state"]; db.check_stage(s,"predict")
    if not any(x["id"]==batch for x in s.get("prediction_history",[])): raise KeyError("Prediction batch not found.")
    record=json.loads((active(u,p,s)/"predictions"/(batch+".json")).read_text())
    frame=pd.json_normalize(record["predictions"]).add_prefix("output.");
    if record["inputs"]: frame=pd.concat([pd.DataFrame(record["inputs"]).add_prefix("input."),frame],axis=1)
    if record.get("actual") is not None: frame["actual"]=record["actual"]
    frame["model_version"]=record["batch"]["model_version"]; frame["timestamp"]=record["batch"]["timestamp"]
    return Response(safe_frame(frame).to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=predictions.csv"})
def safe_frame(frame):
    # protect CSV/XLSX consumers against formula injection
    return frame.map(lambda x:"'"+x if isinstance(x,str) and x.startswith(("=","+","-","@","\t","\r")) else x)
@app.get("/api/projects/{p}/cleaned")
def download_clean(p:str,u=Depends(current)):
    s=db.project(u,p)["state"]; db.check_stage(s,"clean")
    if "clean" not in s["completed"]: raise HTTPException(409,"Complete cleaning first.")
    return Response(safe_frame(cleaned(u,p,s)).to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=cleaned.csv"})
@app.get("/api/projects/{p}/reports/{fmt}")
def reports(p:str,fmt:str,u=Depends(current)):
    project=db.project(u,p); s=project["state"]
    if s.get("modality")!="image": db.check_stage(s,"reports")
    # Image reports are generated directly from their validated persisted workflow
    # state; they do not use the tabular stage runner.
    if "reports" not in s["completed"] and not (s.get("modality")=="image" and s.get("image_model")):
        raise HTTPException(409,"Generate reports first.")
    evaluation=s["results"].get("evaluate",{}); training=s["results"].get("train",{})
    if s.get("modality")=="image":
        image_meta=s.get("image_dataset",{}).get("metadata",{})
        if not isinstance(s.get("dataset"),dict): s["dataset"]={"name":image_meta.get("name","image_dataset.zip"),"rows":image_meta.get("images",0),"columns":image_meta.get("classes",[])}
        model=s.get("image_model",{})
        evaluation={"metrics":model.get("test_metrics",{}),"test_rows":model.get("test_rows",0),"confusion_matrix":model.get("confusion_matrix"),"classification_report":model.get("classification_report"),"history":model.get("history",[])}
        training={"selected":model.get("backend","Custom CNN"),"test_rows":model.get("test_rows",0),"history":model.get("history",[]),"config":{"device":model.get("device","cpu"),"labels":model.get("labels",[])}}
    report_time=utc()
    payload={"report_metadata":{"title":"NEXTGEN AI 4.0 Decision Intelligence Report","project":project["name"],"generated_at":report_time,"completed_stages":s["completed"]},"executive_summary":{"dataset_name":s["dataset"].get("name"),"rows":s["dataset"].get("rows"),"columns":len(s["dataset"].get("columns",[])),"task":s.get("results",{}).get("task",{}).get("selection",{}).get("task"),"selected_model":training.get("selected"),"evaluation_metrics":evaluation.get("metrics",{})},"dataset":s["dataset"],"results":s["results"],"model_registry":s["models"],"dataset_versions":s["versions"],"prediction_history":s.get("prediction_history",[]),"review_history":s.get("review_history",[]),"limitations":["Only completed workflow outputs are included.","Statistical associations and model scores do not establish causality."]}
    if s.get("modality")=="image":
        payload["report_metadata"].update({"title":"DecisionFlow AI | Image Classification Report","version":"5.0 development","modality":"image"})
        payload["image_analysis"]={"model":s.get("image_model"),"rules":s.get("image_rules",{}),"decisions":s.get("image_decisions",[]),"reviews":s.get("image_review_history",[]),"monitoring":image_monitor(p,u),"note":"All image outputs are persisted workflow results; unavailable measurements are not inferred."}
    if fmt=="json": content=json.dumps(payload,indent=2).encode(); media="application/json"
    elif fmt=="xlsx":
        buf=io.BytesIO()
        with pd.ExcelWriter(buf,engine="openpyxl") as writer:
            summary_rows=[{"Measure":"Dataset","Value":s["dataset"].get("name")},{"Measure":"Rows","Value":s["dataset"].get("rows")},{"Measure":"Columns","Value":len(s["dataset"].get("columns",[]))},{"Measure":"Task","Value":s.get("results",{}).get("task",{}).get("selection",{}).get("task")},{"Measure":"Selected model","Value":training.get("selected")},{"Measure":"Test rows","Value":evaluation.get("test_rows")}]
            summary_rows.extend({"Measure":k.replace("_"," ").title(),"Value":v} for k,v in evaluation.get("metrics",{}).items())
            pd.DataFrame(summary_rows).to_excel(writer,sheet_name="Executive summary",index=False)
            for stage,result in s["results"].items():
                rows=[]
                for k,v in result.items():
                    if isinstance(v,dict) and k in ("metrics","selection"):
                        rows.extend({"field":f"{k}.{a}","value":b} for a,b in v.items() if not isinstance(b,(dict,list)))
                    elif isinstance(v,list) and v and isinstance(v[0],dict): rows.extend(v[:10000])
                    elif not isinstance(v,(dict,list)): rows.append({"field":k,"value":v})
                if not rows: rows=[{"field":"technical_details","value":"See JSON export for complete nested results"}]
                safe_frame(pd.DataFrame(rows)).to_excel(writer,sheet_name=stage[:31],index=False)
            if s.get("modality")=="image":
                pd.DataFrame([{"field":"model","value":s.get("image_model",{}).get("backend","Unavailable")},{"field":"device","value":s.get("image_model",{}).get("device","Unavailable")},{"field":"train_rows","value":s.get("image_model",{}).get("train_rows")},{"field":"validation_rows","value":s.get("image_model",{}).get("validation_rows")},{"field":"test_rows","value":s.get("image_model",{}).get("test_rows")}]).to_excel(writer,sheet_name="image_model",index=False)
                safe_frame(pd.DataFrame(s.get("image_decisions",[]) or [{"message":"No decisions persisted"}])).to_excel(writer,sheet_name="image_decisions",index=False)
                safe_frame(pd.DataFrame(s.get("image_review_history",[]) or [{"message":"No reviews persisted"}])).to_excel(writer,sheet_name="image_reviews",index=False)
            safe_frame(pd.DataFrame(s["models"] or [{"message":"No model registry entries"}])).to_excel(writer,sheet_name="model_registry",index=False)
            from openpyxl.styles import Font, PatternFill, Alignment
            for ws in writer.book.worksheets:
                ws.freeze_panes="A2"; ws.auto_filter.ref=ws.dimensions
                for cell in ws[1]:
                    cell.font=Font(bold=True,color="FFFFFF"); cell.fill=PatternFill(patternType="solid",fgColor="1F4E78"); cell.alignment=Alignment(horizontal="center")
                for col in ws.columns:
                    letter=col[0].column_letter; ws.column_dimensions[letter].width=min(42,max(12,max(len(str(x.value or "")) for x in col)+2))
        content=buf.getvalue(); media="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    elif fmt=="pdf":
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
        from reportlab.graphics.shapes import Drawing
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        buf=io.BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=16*mm,leftMargin=16*mm,topMargin=15*mm,bottomMargin=15*mm)
        styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name="Section",parent=styles["Heading2"],textColor=colors.HexColor("#1F4E78"),spaceBefore=12,spaceAfter=6)); styles.add(ParagraphStyle(name="Small",parent=styles["BodyText"],fontSize=8,leading=10))
        def styled(rows):
            wrapped=[[Paragraph(str(cell).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"),styles["Small"]) for cell in row] for row in rows]
            return Table(wrapped,repeatRows=1,hAlign="LEFT",style=TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1F4E78")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.3,colors.HexColor("#D0D7DE")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F5F8FA")]),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6)]))
        def footer(canvas,doc):
            canvas.saveState(); canvas.setStrokeColor(colors.HexColor("#D0D7DE")); canvas.line(16*mm,12*mm,194*mm,12*mm); canvas.setFont("Helvetica",8); canvas.setFillColor(colors.HexColor("#667085")); canvas.drawString(16*mm,8*mm,"NEXTGEN AI 4.0 | Confidential analytical report"); canvas.drawRightString(194*mm,8*mm,f"Page {doc.page}"); canvas.restoreState()
        story=[Paragraph("NEXTGEN AI",styles["Title"]),Paragraph("Decision Intelligence | Final Workflow Report",styles["Heading2"]),Spacer(1,20),Paragraph(f"<b>Project:</b> {project['name']}<br/><b>Dataset:</b> {s['dataset']['name']}<br/><b>Generated:</b> {report_time}<br/><b>Workflow status:</b> {len(s['completed'])} completed stages",styles["BodyText"]),Spacer(1,30),Paragraph("Prepared from persisted workflow outputs only. Unavailable analyses are explicitly identified.",styles["Small"]),PageBreak(),Paragraph("Contents",styles["Heading1"]),Paragraph("Executive summary<br/>Dataset and quality<br/>Exploratory analysis<br/>Feature engineering and task<br/>Model benchmarking and evaluation<br/>Explainability and actions<br/>Technical appendix",styles["BodyText"]),PageBreak()]
        story.append(Paragraph("Executive summary",styles["Heading2"])); story.append(styled([["Measure","Value"],["Rows",f"{s['dataset'].get('rows',0):,}"],["Columns",str(len(s['dataset'].get('columns',[])))],["Completed stages",str(len(s['completed']))],["Task",str(s.get('results',{}).get('task',{}).get('selection',{}).get('task','—'))]]))
        prof=s["results"].get("profile",{}); rows_total=max(1,int(s["dataset"].get("rows",0) or 1)); missing=int(prof.get("missing_cells",0) or 0); duplicates=int(prof.get("duplicates",0) or 0); task_cfg=s.get("results",{}).get("task",{}).get("selection",{}); metrics=evaluation.get("metrics",{})
        def pct(value,denom): return f"{100*value/denom:.2f}%"
        kpis=[["KPI","Actual value"],["Dataset size",f"{rows_total:,} rows x {len(s['dataset'].get('columns',[])):,} columns"],["Missing values",f"{missing:,} cells ({pct(missing,rows_total*max(1,len(s['dataset'].get('columns',[]))) )})"],["Duplicate records",f"{duplicates:,} ({pct(duplicates,rows_total)})"],["Target variable",str(task_cfg.get("target") or "Not applicable")],["Selected model",str(training.get("selected") or "Not available")],["Held-out test rows",f"{training.get('test_rows'):,}" if isinstance(training.get('test_rows'),int) else "Unavailable"]]
        for key,value in metrics.items():
            if isinstance(value,(int,float)): kpis.append([key.replace("_"," ").title(),f"{value:.4f} ({value*100:.2f}%)" if 0<=value<=1 else f"{value:,.4f}"])
        story.append(Paragraph("Executive KPI dashboard",styles["Heading3"])); story.append(styled(kpis))
        leakage=training.get("leakage_checks",{}); warnings=leakage.get("warnings",[]) if isinstance(leakage,dict) else []
        reliability="Review required" if warnings or leakage.get("perfect_score_review") else "No automated warning recorded"
        story.append(Paragraph(f"<b>Reliability status:</b> {reliability}. This automated screen is not a production-readiness certification. " + ("Potential target-proxy fields require domain review." if warnings else "No target-proxy warning was persisted."),styles["BodyText"]))
        for section_index,(stage,result) in enumerate(s["results"].items()):
            if section_index and stage in ("eda","train","evaluate","explain","predict","reports"): story.append(Spacer(1,14))
            story.append(Paragraph(stage.replace("_"," ").title(),styles["Section"]))
            if stage=="eda" and result.get("box_summaries"):
                rows=[["Feature","Min","Q1","Median","Q3","Max"]]+[[c]+[f"{float(v.get(k,0)):,.3f}" for k in ("min","q1","median","q3","max")] for c,v in list(result["box_summaries"].items())[:20]]; story.append(styled(rows))
                if result.get("histograms"):
                    chart=Drawing(470,190); bar=VerticalBarChart(); first=next(iter(result["histograms"].values())); bar.data=[tuple(float(x.get("count",0)) for x in first)]; bar.categoryAxis.categoryNames=[str(x.get("label",""))[:12] for x in first]; bar.x=35; bar.y=35; bar.height=125; bar.width=410; bar.valueAxis.valueMin=0; bar.valueAxis.labels.fontSize=7; bar.categoryAxis.labels.fontSize=6; bar.bars[0].fillColor=colors.HexColor("#5B9BD5"); chart.add(bar); story.append(Paragraph("Actual distribution counts (first plotted numeric feature; bin labels are source-derived).",styles["Small"])); story.append(chart)
            elif stage in ("train","evaluate"):
                obj=result.get("metrics",result); rows=[["Metric","Value"]]+[[k.replace("_"," ").title(),f"{float(v):.4f}"] for k,v in obj.items() if isinstance(v,(int,float))];
                if len(rows)>1: story.append(styled(rows))
                if stage=="train" and result.get("candidates"):
                    chart=Drawing(470,190); bar=VerticalBarChart(); valid=[x for x in result["candidates"] if isinstance(x.get("validation_score"),(int,float))]; bar.data=[tuple(float(x["validation_score"]) for x in valid)]; bar.categoryAxis.categoryNames=[str(x["model"])[:14] for x in valid]; bar.x=35; bar.y=35; bar.height=125; bar.width=410; bar.valueAxis.labels.fontSize=7; bar.categoryAxis.labels.fontSize=6; bar.bars[0].fillColor=colors.HexColor("#70AD47"); chart.add(bar); story.append(Paragraph("Validation performance by candidate model. Held-out test data is not used for selection.",styles["Small"])); story.append(chart)
            elif stage=="predict":
                history=s.get("prediction_history",[]); actual=[]
                if history:
                    artifact=active(u,p,s)/"predictions"/(history[-1]["id"]+".json")
                    if artifact.exists(): actual=json.loads(artifact.read_text()).get("predictions",[])
                if actual:
                    cols=list(dict.fromkeys(k for row in actual[:25] for k in row)); story.append(Paragraph("Prediction preview (first 25 records; complete records remain available in CSV/JSON exports).",styles["Small"])); story.append(styled([cols]+[[str(row.get(col,""))[:120] for col in cols] for row in actual[:25]]))
                else: story.append(Paragraph("No prediction records were persisted for this workflow.",styles["Small"]))
            else:
                structured=[]
                for k,v in result.items():
                    if k in ("preview","histograms","frequencies","correlations"): continue
                    if isinstance(v,list) and v and isinstance(v[0],dict):
                        cols=list(dict.fromkeys(key for row in v[:25] for key in row)); structured.append(Paragraph(k.replace("_"," ").title(),styles["Heading3"])); structured.append(styled([cols]+[[str(row.get(col,""))[:120] for col in cols] for row in v[:25]]))
                    elif isinstance(v,dict):
                        pairs=[["Field","Value"]]+[[f"{k}.{a}",str(b)[:200]] for a,b in v.items() if not isinstance(b,(dict,list))]
                        if len(pairs)>1: structured.append(styled(pairs))
                    else: structured.append(styled([["Field","Value"],[k,str(v)[:300]]]))
                story.extend(structured[:10] or [Paragraph("No persisted result is available for this stage.",styles["Small"])])
        if s.get("modality")=="image":
            story.append(PageBreak()); story.append(Paragraph("DecisionFlow AI image analysis",styles["Section"]))
            story.append(Paragraph("Next Best Action recommendations and human-review outcomes are derived from the persisted prediction and review records. Monitoring confidence is descriptive and must not be interpreted as accuracy without verified ground truth.",styles["BodyText"]))
            story.append(Paragraph("Limitations and conclusion",styles["Section"]))
            story.append(Paragraph("Transfer-learning architectures are unavailable in this CPU custom-CNN release. Results are limited to the uploaded dataset, held-out test partition, configured rules and recorded reviews. Validate model behavior with representative labeled data before operational use.",styles["BodyText"]))
        try:
            doc.build(story,onFirstPage=footer,onLaterPages=footer)
        except Exception as exc:
            log.exception("PDF report generation failed")
            raise HTTPException(500, f"PDF report generation failed: {type(exc).__name__}: {exc}") from exc
        content=buf.getvalue(); media="application/pdf"
    elif fmt=="csv":
        if not s.get("prediction_history"): raise ValueError("No completed prediction results are available for CSV export.")
        batch=s["prediction_history"][-1]; record=json.loads((active(u,p,s)/"predictions"/(batch["id"]+".json")).read_text())
        frame=pd.json_normalize(record["predictions"])
        if record.get("inputs"): frame=pd.concat([pd.DataFrame(record["inputs"]).add_prefix("input."),frame],axis=1)
        content=safe_frame(frame).to_csv(index=False).encode(); media="text/csv"
    else: raise KeyError("Unsupported report format.")
    with lock:
        current=db.project(u,p)["state"]; current.setdefault("report_history",[]).append({"format":fmt,"generated_at":report_time,"completed_stages":current.get("completed",[])})
        db.save(u,p,current,"report_generated_"+fmt)
    return Response(content,media_type=media,headers={"Content-Disposition":f"attachment; filename=nextgen_report.{fmt}"})
@app.get("/api/projects/{p}/audit")
def audit(p:str,u=Depends(current)):
    db.project(u,p)
    with db.conn() as c: return [dict(r) for r in c.execute("SELECT event,time FROM audit WHERE user_id=? AND project_id=? ORDER BY id",(u,p))]
app.mount("/static",StaticFiles(directory=BASE/"static"),name="static")
@app.get("/")
def home(): return FileResponse(BASE/"static"/"index.html")
