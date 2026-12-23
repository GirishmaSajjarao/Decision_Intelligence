"""CPU-safe image classification primitives for the V5 feature branch.

The fallback intentionally uses a scikit-learn pixel classifier so image
classification can be tested without downloading GPU frameworks. PyTorch
transfer learning is optional and is not silently substituted or advertised.
"""
import io, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from .modalities import IMAGE_EXTENSIONS

def load_class_folder_zip(raw, size=(64,64), seed=42):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        rows=[]
        for info in z.infolist():
            p=Path(info.filename)
            if info.is_dir() or p.suffix.lower() not in IMAGE_EXTENSIONS or len(p.parts)<2: continue
            with Image.open(io.BytesIO(z.read(info))) as im:
                im=im.convert("RGB").resize(size)
                rows.append((np.asarray(im,dtype=np.float32).reshape(-1)/255.0,p.parts[0],info.filename))
    if len(rows)<10: raise ValueError("Image classification requires at least 10 class-folder images.")
    labels=sorted({r[1] for r in rows})
    if len(labels)<2: raise ValueError("Image classification requires at least two class folders.")
    X=np.stack([r[0] for r in rows]); y=np.asarray([labels.index(r[1]) for r in rows]); names=[r[2] for r in rows]
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed,stratify=y)
    return X,y,names,labels,tr,te

def train_cpu_classifier(raw, mode="quick", progress=None, seed=42):
    if mode not in {"quick","balanced","advanced"}: raise ValueError("Choose quick, balanced, or advanced image training.")
    X,y,names,labels,tr,te=load_class_folder_zip(raw,seed=seed)
    started=time.perf_counter(); steps=1
    if progress: progress({"status":"running","epoch":1,"total_epochs":steps,"current_model":"CPU pixel classifier","train_rows":len(tr),"test_rows":len(te)})
    model=LogisticRegression(max_iter=300,random_state=seed)
    model.fit(X[tr],y[tr]); pred=model.predict(X[te]); elapsed=time.perf_counter()-started
    metrics={"accuracy":accuracy_score(y[te],pred),"precision":precision_score(y[te],pred,average="weighted",zero_division=0),"recall":recall_score(y[te],pred,average="weighted",zero_division=0),"f1":f1_score(y[te],pred,average="weighted",zero_division=0)}
    result={"model":model,"labels":labels,"classes":labels,"feature_size":[64,64,3],"test_files":[names[i] for i in te],"metrics":metrics,"confusion_matrix":confusion_matrix(y[te],pred).tolist(),"classification_report":classification_report(y[te],pred,target_names=labels,output_dict=True,zero_division=0),"training_seconds":elapsed,"training_rows":len(tr),"test_rows":len(te),"mode":mode,"backend":"scikit-learn CPU fallback; PyTorch transfer learning is optional and not installed"}
    if progress: progress({"status":"done","epoch":steps,"total_epochs":steps,"elapsed_seconds":elapsed,"metrics":metrics})
    return result
