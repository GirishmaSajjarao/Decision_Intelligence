import zipfile
from io import BytesIO
from nextgen.modalities import inspect

def test_tabular_remains_supported():
    assert inspect("records.csv",b"a,b\n1,2\n")["workflow_status"]=="available"

def test_image_zip_is_detected_but_not_unlocked():
    b=BytesIO()
    with zipfile.ZipFile(b,"w") as z: z.writestr("cats/cat01.jpg",b"not decoded here")
    result=inspect("images.zip",b.getvalue())
    assert result["modality"]=="image"
    assert result["supported"] is False
    assert result["workflow_status"]=="unavailable_in_v5_foundation"
