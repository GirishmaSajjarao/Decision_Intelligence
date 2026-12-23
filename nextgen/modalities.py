"""Non-invasive modality inspection for the DecisionFlow AI 5.0 foundation.

This module only inspects names and file signatures. It does not unlock or alter
the verified tabular workflow; unsupported modalities remain unavailable until
their end-to-end workflows are validated.
"""
from pathlib import Path
import io, zipfile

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
