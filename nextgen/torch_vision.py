"""Optional core-PyTorch custom CNN training for the V5 branch."""
import io, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from .modalities import IMAGE_EXTENSIONS

def train_custom_cnn(raw, epochs=2, size=32, progress=None, seed=42):
    try:
        import torch
        from torch import nn
    except ImportError as e: raise RuntimeError("Core PyTorch is required for CNN training.") from e
    torch.manual_seed(seed); np.random.seed(seed)
    X=[]; y=[]; labels=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in IMAGE_EXTENSIONS and len(Path(x.filename).parts)>1]
        labels=sorted({Path(x.filename).parts[0] for x in names}); lookup={v:i for i,v in enumerate(labels)}
        for item in names:
            with Image.open(io.BytesIO(z.read(item))) as im:
                a=np.asarray(im.convert("RGB").resize((size,size)),dtype=np.float32).transpose(2,0,1)/255
            X.append(a); y.append(lookup[Path(item.filename).parts[0]])
    if len(labels)<2 or len(X)<10: raise ValueError("CNN training requires at least 10 images in two class folders.")
    x=torch.tensor(np.stack(X)); target=torch.tensor(y,dtype=torch.long); perm=torch.randperm(len(target)); a=max(2,int(len(target)*.7)); b=max(a+1,int(len(target)*.85)); tr,va,te=perm[:a],perm[a:b],perm[b:]
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1))); self.head=nn.Linear(32,len(labels))
        def forward(self,z): return self.head(self.net(z).flatten(1))
    model=Net(); opt=torch.optim.Adam(model.parameters(),lr=.001); loss_fn=nn.CrossEntropyLoss(); started=time.perf_counter(); history=[]
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad(); out=model(x[tr]); loss=loss_fn(out,target[tr]); loss.backward(); opt.step()
        model.eval();
        with torch.no_grad():
            val=model(x[va]); val_loss=float(loss_fn(val,target[va])); val_acc=float((val.argmax(1)==target[va]).float().mean())
        rec={"epoch":epoch,"epochs":epochs,"train_loss":float(loss.detach()),"validation_loss":val_loss,"validation_accuracy":val_acc,"elapsed_seconds":time.perf_counter()-started}; history.append(rec)
        if progress: progress(rec)
    with torch.no_grad(): test_pred=model(x[te]).argmax(1).numpy(); truth=target[te].numpy()
    metrics={"accuracy":accuracy_score(truth,test_pred),"precision_weighted":precision_score(truth,test_pred,average="weighted",zero_division=0),"recall_weighted":recall_score(truth,test_pred,average="weighted",zero_division=0),"f1_weighted":f1_score(truth,test_pred,average="weighted",zero_division=0),"precision_macro":precision_score(truth,test_pred,average="macro",zero_division=0),"recall_macro":recall_score(truth,test_pred,average="macro",zero_division=0),"f1_macro":f1_score(truth,test_pred,average="macro",zero_division=0)}
    return {"model":model,"labels":labels,"history":history,"train_rows":len(tr),"validation_rows":len(va),"test_rows":len(te),"test_metrics":metrics,"confusion_matrix":confusion_matrix(truth,test_pred).tolist(),"classification_report":classification_report(truth,test_pred,target_names=labels,output_dict=True,zero_division=0),"backend":"PyTorch CPU custom CNN","pretrained":False,"device":"cuda" if torch.cuda.is_available() else "cpu"}
