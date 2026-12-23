from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import pytest

def test_custom_cnn_cpu_training():
    torch=pytest.importorskip("torch")
    from nextgen.torch_vision import train_custom_cnn
    def img(c):
        b=BytesIO(); Image.new("RGB",(12,12),c).save(b,format="PNG"); return b.getvalue()
    z=BytesIO()
    with ZipFile(z,"w") as f:
        for i in range(5): f.writestr(f"a/{i}.png",img((255,0,0)))
        for i in range(5): f.writestr(f"b/{i}.png",img((0,0,255)))
    events=[]; result=train_custom_cnn(z.getvalue(),epochs=1,progress=events.append)
    assert result["backend"]=="PyTorch CPU custom CNN" and len(result["history"])==1 and events[0]["epoch"]==1
