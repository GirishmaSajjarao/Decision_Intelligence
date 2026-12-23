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

def test_image_zip_profile_detects_classes_duplicates_and_dimensions():
    b=BytesIO()
    from PIL import Image
    image=BytesIO(); Image.new("RGB",(12,8),(10,20,30)).save(image,format="PNG")
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("cats/a.png",image.getvalue()); z.writestr("cats/copy.png",image.getvalue())
    result=__import__("nextgen.modalities",fromlist=["profile_image_zip"]).profile_image_zip(b.getvalue())
    assert result["total_images"]==2 and result["classes"]==["cats"]
    assert len(result["duplicates"])==1 and result["valid"] is False

def test_image_zip_rejects_path_traversal():
    b=BytesIO()
    with zipfile.ZipFile(b,"w") as z: z.writestr("../escape.png",b"bad")
    try: __import__("nextgen.modalities",fromlist=["profile_image_zip"]).profile_image_zip(b.getvalue())
    except ValueError as e: assert "Unsafe archive path" in str(e)
    else: raise AssertionError("unsafe archive path was accepted")
