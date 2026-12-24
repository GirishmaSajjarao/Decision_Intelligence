"""Optional core-PyTorch custom CNN training for the V5 branch."""
import io, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from .modalities import IMAGE_EXTENSIONS

def custom_cnn(num_classes):
    import torch.nn as nn
    return nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(32,num_classes))

def gradcam(raw, labels, artifact, class_index=None):
    import torch
    from PIL import Image, ImageEnhance
    model=custom_cnn(len(labels)); state=torch.load(artifact,map_location="cpu",weights_only=True); model.load_state_dict(state["state_dict"]); model.eval()
    with Image.open(io.BytesIO(raw)) as im: original=im.convert("RGB").resize((32,32)); arr=np.asarray(original,dtype=np.float32).transpose(2,0,1)/255
    x=torch.tensor(arr[None],requires_grad=True); activations=[]; gradients=[]
    layer=model[3]
    layer.register_forward_hook(lambda _,__,out: activations.append(out))
    layer.register_full_backward_hook(lambda _,gin,gout: gradients.append(gout[0]))
    logits=model(x); idx=int(logits.argmax(1).item()) if class_index is None else int(class_index); model.zero_grad(); logits[0,idx].backward()
    weights=gradients[0][0].mean(dim=(1,2)); cam=torch.relu((weights[:,None,None]*activations[0][0]).sum(0)); cam=(cam-cam.min())/(cam.max()-cam.min()+1e-8); heat=(cam.detach().numpy()*255).astype(np.uint8)
    heat_img=Image.fromarray(heat).resize(original.size); overlay=Image.blend(original,Image.merge("RGB",(heat_img,Image.new("L",heat_img.size,0),Image.new("L",heat_img.size,0))),.45)
    out=io.BytesIO(); overlay.save(out,format="PNG")
    return {"class":labels[idx],"class_index":idx,"heatmap_png":out.getvalue(),"width":original.width,"height":original.height,"method":"Grad-CAM from the final convolutional layer; association is not proof of causality."}

def train_custom_cnn(raw, epochs=2, size=32, progress=None, seed=42):
    try:
        import torch
        from torch import nn
    except ImportError as e: raise RuntimeError("Core PyTorch is required for CNN training.") from e
    torch.manual_seed(seed); np.random.seed(seed)
    X=[]; y=[]; names=[]; labels=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[x for x in z.infolist() if not x.is_dir() and Path(x.filename).suffix.lower() in IMAGE_EXTENSIONS and len(Path(x.filename).parts)>1]
        labels=sorted({Path(x.filename).parts[0] for x in names}); lookup={v:i for i,v in enumerate(labels)}
        for item in names:
            with Image.open(io.BytesIO(z.read(item))) as im:
                a=np.asarray(im.convert("RGB").resize((size,size)),dtype=np.float32).transpose(2,0,1)/255
            item_name=item.filename if hasattr(item,"filename") else str(item)
            X.append(a); y.append(lookup[Path(item_name).parts[0]])
            names.append(item.filename if hasattr(item,"filename") else str(item))
    if len(labels)<2 or len(X)<10: raise ValueError("CNN training requires at least 10 images in two class folders.")
    x=torch.tensor(np.stack(X)); target=torch.tensor(y,dtype=torch.long); perm=torch.randperm(len(target)); a=max(2,int(len(target)*.7)); b=max(a+1,int(len(target)*.85)); tr,va,te=perm[:a],perm[a:b],perm[b:]
    model=custom_cnn(len(labels)); opt=torch.optim.Adam(model.parameters(),lr=.001); loss_fn=nn.CrossEntropyLoss(); started=time.perf_counter(); history=[]
    for epoch in range(1,epochs+1):
        model.train(); opt.zero_grad(); out=model(x[tr]); loss=loss_fn(out,target[tr]); loss.backward(); opt.step()
        model.eval();
        with torch.no_grad():
            val=model(x[va]); val_loss=float(loss_fn(val,target[va])); val_acc=float((val.argmax(1)==target[va]).float().mean())
        rec={"epoch":epoch,"epochs":epochs,"train_loss":float(loss.detach()),"validation_loss":val_loss,"validation_accuracy":val_acc,"elapsed_seconds":time.perf_counter()-started}; history.append(rec)
        if progress: progress(rec)
    with torch.no_grad():
        test_logits=model(x[te]); test_probs=torch.softmax(test_logits,dim=1).numpy(); test_pred=test_logits.argmax(1).numpy(); truth=target[te].numpy()
    metrics={"accuracy":accuracy_score(truth,test_pred),"precision_weighted":precision_score(truth,test_pred,average="weighted",zero_division=0),"recall_weighted":recall_score(truth,test_pred,average="weighted",zero_division=0),"f1_weighted":f1_score(truth,test_pred,average="weighted",zero_division=0),"precision_macro":precision_score(truth,test_pred,average="macro",zero_division=0),"recall_macro":recall_score(truth,test_pred,average="macro",zero_division=0),"f1_macro":f1_score(truth,test_pred,average="macro",zero_division=0)}
    records=[{"image_id":f"test-{i}","file":names[int(idx)],"ground_truth":labels[int(truth[i])],"predicted":labels[int(test_pred[i])],"probability":float(test_probs[i].max()),"class_probabilities":{labels[j]:float(test_probs[i,j]) for j in range(len(labels))},"correct":bool(int(truth[i])==int(test_pred[i]))} for i,idx in enumerate(te.tolist())]
    return {"model":model,"labels":labels,"history":history,"train_rows":len(tr),"validation_rows":len(va),"test_rows":len(te),"test_records":records,"test_metrics":metrics,"confusion_matrix":confusion_matrix(truth,test_pred).tolist(),"classification_report":classification_report(truth,test_pred,target_names=labels,output_dict=True,zero_division=0),"backend":"PyTorch CPU custom CNN","pretrained":False,"device":"cuda" if torch.cuda.is_available() else "cpu"}
