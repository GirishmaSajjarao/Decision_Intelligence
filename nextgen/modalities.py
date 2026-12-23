"""Non-invasive modality inspection for the DecisionFlow AI 5.0 foundation.

This module only inspects names and file signatures. It does not unlock or alter
the verified tabular workflow; unsupported modalities remain unavailable until
their end-to-end workflows are validated.
"""
from pathlib import Path
import csv, hashlib, io, zipfile
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS={".jpg",".jpeg",".png",".bmp",".gif",".tif",".tiff",".webp"}
AUDIO_EXTENSIONS={".wav",".mp3",".flac",".ogg",".m4a"}
VIDEO_EXTENSIONS={".mp4",".mov",".avi",".mkv",".webm"}
TABULAR_EXTENSIONS={".csv",".xlsx",".xls",".json",".jsonl",".ndjson",".parquet"}

def _members(raw:bytes):
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z: return [x.filename.lower() for x in z.infolist() if not x.is_dir()]
    except zipfile.BadZipFile: return []

def inspect(name:str, raw:bytes)->dict:
    suffix=Path(name).suffix.lower()
    members=_members(raw) if suffix==".zip" else []
    image=sum(Path(x).suffix in IMAGE_EXTENSIONS for x in members)
    audio=sum(Path(x).suffix in AUDIO_EXTENSIONS for x in members)
    video=sum(Path(x).suffix in VIDEO_EXTENSIONS for x in members)
    if suffix in TABULAR_EXTENSIONS: modality="tabular"
    elif suffix in IMAGE_EXTENSIONS: modality="image"
    elif suffix in AUDIO_EXTENSIONS: modality="audio"
    elif suffix in VIDEO_EXTENSIONS: modality="video"
    elif suffix==".zip" and image: modality="image"
    elif suffix==".zip" and audio: modality="audio"
    elif suffix==".zip" and video: modality="video"
    else: modality="unknown"
    return {"modality":modality,"supported":modality=="tabular","workflow_status":"available" if modality=="tabular" else "unavailable_in_v5_foundation","archive_members":len(members),"image_files":image,"audio_files":audio,"video_files":video}

def profile_image_zip(raw:bytes,max_files=10000,max_dimension=8192):
    """Validate and profile a class-folder image ZIP without extracting to disk."""
    if len(raw)>250*1024*1024: raise ValueError("Image archive exceeds the 250 MB safety limit.")
    try: archive=zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e: raise ValueError("The uploaded image archive is not a valid ZIP file.") from e
    entries=[x for x in archive.infolist() if not x.is_dir()]
    images=[x for x in entries if Path(x.filename).suffix.lower() in IMAGE_EXTENSIONS]
    if not images: raise ValueError("ZIP contains no supported JPG, PNG, BMP, TIFF or WebP images.")
    if len(images)>max_files: raise ValueError(f"Image archive contains more than {max_files:,} images.")
    records=[]; hashes={}; corrupt=[]; duplicates=[]
    for item in images:
        clean=Path(item.filename)
        if clean.is_absolute() or ".." in clean.parts: raise ValueError(f"Unsafe archive path: {item.filename}")
        data=archive.read(item)
        digest=hashlib.sha256(data).hexdigest()
        if digest in hashes: duplicates.append({"file":item.filename,"duplicate_of":hashes[digest]})
        else: hashes[digest]=item.filename
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                width,height=im.size
                if max(width,height)>max_dimension: raise ValueError(f"Image exceeds {max_dimension}px limit.")
                label=clean.parts[0] if len(clean.parts)>1 else None
                records.append({"file":item.filename,"label":label,"width":width,"height":height,"format":im.format,"channels":len(im.getbands()),"sha256":digest})
        except (UnidentifiedImageError,OSError,ValueError) as e:
            corrupt.append({"file":item.filename,"reason":str(e)})
    classes=sorted({r["label"] for r in records if r["label"]})
    return {"modality":"image","workflow_status":"available_for_profiling","images":records,"total_images":len(records),"classes":classes,"class_counts":{c:sum(r["label"]==c for r in records) for c in classes},"corrupted":corrupt,"duplicates":duplicates,"valid":not corrupt and not duplicates,"note":"Image training and prediction stages remain disabled until the validated V5 image workflow is integrated."}
