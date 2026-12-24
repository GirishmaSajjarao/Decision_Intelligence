import io, zipfile, uuid, json
from PIL import Image
from fastapi.testclient import TestClient
from nextgen.app import app

def test_image_upload_persists_profile_and_is_owned():
    c=TestClient(app); email=f"image-api-{uuid.uuid4().hex[:8]}@example.test"; c.post("/api/register",json={"email":email,"password":"image-api-password"})
    p=c.post("/api/projects",json={"name":"Image project"}).json()["id"]
    raw=io.BytesIO();
    with zipfile.ZipFile(raw,"w") as z:
        for label,color in (("cats",(255,0,0)),("dogs",(0,0,255))):
            for i in range(5):
                b=io.BytesIO(); Image.new("RGB",(16,16),color).save(b,format="PNG"); z.writestr(f"{label}/{i}.png",b.getvalue())
    r=c.post(f"/api/projects/{p}/image-upload",files={"file":("images.zip",raw.getvalue(),"application/zip")})
    assert r.status_code==200 and r.json()["state"]["image_dataset"]["status"]=="validated"
    profile=c.get(f"/api/projects/{p}/image-profile"); assert profile.status_code==200 and profile.json()["total_images"]==10
    started=c.post(f"/api/projects/{p}/image-train",json={"mode":"quick","epochs":1}); assert started.status_code==200
    import time
    for _ in range(300):
        status=c.get(f"/api/projects/{p}/image-train-status").json()["job"]
        if status["status"] in ("done","error","timeout","cancelled"): break
        time.sleep(.5)
    assert status["status"]=="done" and c.get(f"/api/projects/{p}/image-train-status").json()["model"], json.dumps(status)
    sample=io.BytesIO(); Image.new("RGB",(16,16),(255,0,0)).save(sample,format="PNG")
    predicted=c.post(f"/api/projects/{p}/image-predict",files={"file":("query.png",sample.getvalue(),"image/png")})
    assert predicted.status_code==200 and predicted.json()["prediction"] in ("cats","dogs") and predicted.json()["inference_seconds"]>=0
    a=io.BytesIO(); Image.new("RGB",(16,16),(0,0,255)).save(a,format="PNG")
    batch=c.post(f"/api/projects/{p}/image-predict-batch",files=[("files",("a.png",sample.getvalue(),"image/png")),("files",("b.png",a.getvalue(),"image/png"))])
    assert batch.status_code==200 and batch.json()["rows"]==2
    bid=batch.json()["id"]; assert c.get(f"/api/projects/{p}/image-predictions/{bid}/csv").status_code==200
    assert c.get(f"/api/projects/{p}/image-predictions/{bid}/xlsx").status_code==200
    z=io.BytesIO()
    with zipfile.ZipFile(z,"w") as archive: archive.writestr("query.png",sample.getvalue()); archive.writestr("bad.png",b"corrupt")
    zipped=c.post(f"/api/projects/{p}/image-predict-batch",files={"files":("batch.zip",z.getvalue(),"application/zip")})
    assert zipped.status_code==200 and zipped.json()["rows"]==2
    cam=c.post(f"/api/projects/{p}/image-gradcam",files={"file":("query.png",sample.getvalue(),"image/png")})
    assert cam.status_code==200 and cam.headers["content-type"]=="image/png" and len(cam.content)>100
    rules=c.post(f"/api/projects/{p}/image-rules",json={"fallback_action":"Manual review","rules":[{"predicted_class":"cats","min_probability":0,"action":"Inspect cat","priority":5,"human_review":True}]})
    assert rules.status_code==200
    decisions=c.get(f"/api/projects/{p}/image-decisions"); assert decisions.status_code==200 and decisions.json()["decisions"]
    review=c.post(f"/api/projects/{p}/image-review",json={"decision_id":decisions.json()["decisions"][0]["id"],"status":"approved","comment":"Reviewed image"})
    assert review.status_code==200 and review.json()["original_prediction"]
    monitoring=c.get(f"/api/projects/{p}/image-monitor")
    assert monitoring.status_code==200 and monitoring.json()["total_predictions"] >= 1
    assert "ground-truth" in " ".join(monitoring.json()["limitations"])
    ev=c.get(f"/api/projects/{p}/image-evaluation-results?page=1&page_size=2")
    assert ev.status_code==200 and ev.json()["total"]==2 and len(ev.json()["records"])==2
    rec=ev.json()["records"][0]; thumb=c.get(f"/api/projects/{p}/image-evaluation-results/{rec['image_id']}/thumbnail")
    assert thumb.status_code==200 and thumb.headers["content-type"].startswith("image/")
    assert c.get(f"/api/projects/{p}/image-evaluation-results?correct=true").json()["total"] >= 0
    other=TestClient(app); other.post("/api/register",json={"email":f"isolated-{uuid.uuid4().hex[:8]}@example.test","password":"image-api-password"})
    assert other.get(f"/api/projects/{p}/image-evaluation-results").status_code==404
