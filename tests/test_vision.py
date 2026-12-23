from io import BytesIO
from zipfile import ZipFile
from PIL import Image
from nextgen.vision import train_cpu_classifier

def image(color):
    b=BytesIO(); Image.new("RGB",(20,20),color).save(b,format="PNG"); return b.getvalue()

def test_cpu_image_classification_has_real_metrics_and_progress():
    z=BytesIO()
    with ZipFile(z,"w") as f:
        for i in range(6): f.writestr(f"cats/c{i}.png",image((255,20,20)))
        for i in range(6): f.writestr(f"dogs/d{i}.png",image((20,20,255)))
    events=[]; result=train_cpu_classifier(z.getvalue(),progress=events.append)
    assert result["test_rows"]==3 and set(result["metrics"])=={"accuracy","precision","recall","f1"}
    assert events[0]["status"]=="running" and events[-1]["status"]=="done"
