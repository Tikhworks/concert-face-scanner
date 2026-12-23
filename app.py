import base64
import io
import os
import platform
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from database import CROPS_DIR, REFS_DIR, Database
from downloader import QUALITY_FORMATS, YouTubeDownloader
from face_engine import FaceEngine, make_face_crop
from scanner import SCAN_PRESETS, VideoScanner, extract_frame_bgr, probe_video

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_VIDEO_PATH = os.getenv("CONCERT_VIDEO_PATH", "").strip()
DEFAULT_YOUTUBE_URL = os.getenv("CONCERT_YOUTUBE_URL", "").strip()

app = FastAPI(title="Concert Face Scanner")


@app.middleware("http")
async def no_cache_static(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


db = Database()
engine = FaceEngine(use_coreml=True)
scanner = VideoScanner(db, engine)


def _register_downloaded_video(file_path: str, youtube_url: str) -> Dict[str, Any]:
    info = probe_video(file_path)
    return db.upsert_video(
        path=file_path,
        title=Path(file_path).stem,
        duration=info["duration"],
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        youtube_url=youtube_url,
    )


yt_downloader = YouTubeDownloader(on_complete=_register_downloaded_video)

# Short-lived cache for faces detected in interactive frame-picker
_temp_frame_faces: Dict[str, Dict[str, Any]] = {}


def _bootstrap_default_video():
    if os.path.isfile(DEFAULT_VIDEO_PATH):
        try:
            info = probe_video(DEFAULT_VIDEO_PATH)
            db.upsert_video(
                path=DEFAULT_VIDEO_PATH,
                title=Path(DEFAULT_VIDEO_PATH).stem,
                duration=info["duration"],
                width=info["width"],
                height=info["height"],
                fps=info["fps"],
                youtube_url=DEFAULT_YOUTUBE_URL,
            )
        except Exception:
            pass


_bootstrap_default_video()


# ---------- Pydantic Models ----------


class VideoSelectReq(BaseModel):
    path: str
    youtube_url: str = ""


class YouTubeDownloadReq(BaseModel):
    url: str
    quality: str = "1080p"


class PersonCreateReq(BaseModel):
    name: str
    color: Optional[str] = None


class ScanStartReq(BaseModel):
    video_id: int
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    interval_sec: float = 1.0
    preset: str = "balanced"
    det_thresh: float = 0.50
    live_match_thresh: float = 0.38


class FrameFacesReq(BaseModel):
    video_id: int
    timestamp_sec: float
    tiled: bool = True
    det_thresh: float = 0.40


class RefFromTempReq(BaseModel):
    temp_face_id: str


class RefFromFaceReq(BaseModel):
    face_id: int


class SearchReq(BaseModel):
    video_id: int
    person_id: Optional[int] = None
    face_id: Optional[int] = None
    temp_face_id: Optional[str] = None
    threshold: float = 0.38
    min_det_score: float = 0.45
    group_episodes: bool = True
    group_gap_sec: float = 6.0
    sort_by: str = "similarity"  # "similarity" or "time"
    limit: int = 400


# ---------- Helpers ----------


def _group_matches_into_episodes(
    matches: List[Dict[str, Any]], gap_sec: float = 6.0, sort_by: str = "similarity"
) -> List[Dict[str, Any]]:
    if not matches:
        return []
    by_time = sorted(matches, key=lambda m: m["timestamp_sec"])
    episodes: List[Dict[str, Any]] = []
    cur_group: List[Dict[str, Any]] = [by_time[0]]

    for item in by_time[1:]:
        if item["timestamp_sec"] - cur_group[-1]["timestamp_sec"] <= gap_sec:
            cur_group.append(item)
        else:
            episodes.append(_build_episode(cur_group))
            cur_group = [item]
    episodes.append(_build_episode(cur_group))

    if sort_by == "time":
        episodes.sort(key=lambda e: e["start_sec"])
    else:
        episodes.sort(key=lambda e: -e["best_similarity"])
    return episodes


def _build_episode(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    best = max(items, key=lambda x: x["similarity"])
    return {
        "is_episode": True,
        "start_sec": round(items[0]["timestamp_sec"], 1),
        "end_sec": round(items[-1]["timestamp_sec"], 1),
        "count": len(items),
        "best_similarity": best["similarity"],
        "best_face": best,
        "frames": items,
    }


def _cleanup_temp_faces():
    now = time.time()
    expired = [k for k, v in _temp_frame_faces.items() if now - v["ts_created"] > 1800]
    for k in expired:
        _temp_frame_faces.pop(k, None)


# ---------- API Routes ----------


@app.get("/api/bootstrap")
def get_bootstrap():
    return {
        "videos": db.list_videos(),
        "persons": db.list_persons(),
        "presets": SCAN_PRESETS,
        "scan": scanner.get_status(),
    }


@app.get("/api/videos/local-files")
def list_local_video_files():
    exts = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
    search_dirs = [
        Path.home() / "Downloads",
        Path.home() / "Movies",
        Path.home() / "Videos",
        Path.home() / "Desktop",
    ]
    found = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in exts:
                    st = p.stat()
                    found.append(
                        {
                            "name": p.name,
                            "path": str(p),
                            "folder": d.name,
                            "size_mb": round(st.st_size / (1024 * 1024), 1),
                            "mtime": st.st_mtime,
                        }
                    )
        except OSError:
            continue
    found.sort(key=lambda x: -x["mtime"])
    return {"files": found[:30], "can_browse": platform.system() in ("Darwin", "Windows")}


@app.post("/api/videos/browse")
def browse_video_file():
    sys_name = platform.system()
    if sys_name == "Darwin":
        script = (
            'POSIX path of (choose file with prompt "Выберите видеофайл концерта" '
            'of type {"public.movie", "public.mpeg-4", "mp4", "mkv", "mov", "webm"})'
        )
        try:
            out = subprocess.check_output(
                ["osascript", "-e", script], stderr=subprocess.STDOUT, timeout=120
            )
            return {"path": out.decode("utf-8").strip()}
        except subprocess.CalledProcessError:
            return {"path": ""}

    if sys_name == "Windows":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$f = New-Object System.Windows.Forms.OpenFileDialog; "
            "$f.Filter = 'Video Files|*.mp4;*.mkv;*.mov;*.webm;*.avi;*.m4v|All Files|*.*'; "
            "$f.Title = 'Выберите видеофайл концерта'; "
            "if ($f.ShowDialog() -eq 'OK') { [Console]::Out.Write($f.FileName) }"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                stderr=subprocess.STDOUT,
                timeout=120,
            )
            return {"path": out.decode("utf-8", errors="ignore").strip()}
        except Exception:
            return {"path": ""}

    raise HTTPException(
        status_code=400,
        detail="Системный диалог выбора файла поддерживается на macOS и Windows. Укажите путь вручную или выберите из списка ниже.",
    )


@app.post("/api/videos/select")
def select_video(req: VideoSelectReq):
    path = os.path.expanduser(req.path.strip())
    if not os.path.isfile(path):
        raise HTTPException(status_code=400, detail=f"Файл не найден: {path}")
    try:
        info = probe_video(path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Не удалось прочитать видео: {e}")
    video = db.upsert_video(
        path=path,
        title=Path(path).stem,
        duration=info["duration"],
        width=info["width"],
        height=info["height"],
        fps=info["fps"],
        youtube_url=req.youtube_url.strip(),
    )
    return video


@app.post("/api/youtube/download")
def youtube_download_start(req: YouTubeDownloadReq):
    res = yt_downloader.start(url=req.url, quality=req.quality)
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return {"ok": True, "download": yt_downloader.get_status()}


@app.get("/api/youtube/status")
def youtube_download_status():
    return {"download": yt_downloader.get_status()}


@app.post("/api/youtube/cancel")
def youtube_download_cancel():
    yt_downloader.cancel()
    return {"ok": True, "download": yt_downloader.get_status()}


@app.delete("/api/videos/{video_id}/faces")
def clear_video_faces(video_id: int):
    if scanner.get_status()["running"]:
        raise HTTPException(status_code=409, detail="Сначала остановите сканирование")
    db.clear_video_faces(video_id)
    return {"ok": True, "video": db.get_video(video_id)}


# ---------- Persons ----------


@app.get("/api/persons")
def list_persons():
    return db.list_persons()


@app.post("/api/persons")
def create_person(req: PersonCreateReq):
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="Введите имя")
    return db.create_person(req.name, req.color)


@app.delete("/api/persons/{person_id}")
def delete_person(person_id: int):
    db.delete_person(person_id)
    return {"ok": True}


@app.delete("/api/persons/refs/{ref_id}")
def delete_person_ref(ref_id: int):
    db.delete_person_ref(ref_id)
    return {"ok": True}


@app.post("/api/persons/{person_id}/ref-upload")
async def upload_person_ref(person_id: int, file: UploadFile = File(...)):
    person = db.get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Профиль не найден")

    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Не удалось декодировать изображение")

    # Resize very large photos for speed
    h, w = img.shape[:2]
    if max(h, w) > 2000:
        scale = 2000.0 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    faces = engine.detect_and_embed(img, input_size=640, score_thresh=0.35, tiled=False, min_face_px=16)
    if not faces:
        raise HTTPException(
            status_code=400,
            detail="На фото не найдено лицо. Попробуйте более чёткий снимок.",
        )

    # Pick the largest face on the uploaded reference photo
    best = faces[0]
    crop = make_face_crop(img, best.bbox, pad=0.35, out_size=220)
    fname = f"ref_p{person_id}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(REFS_DIR / fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    ref = db.add_person_ref(
        person_id=person_id,
        image_filename=fname,
        embedding=best.embedding,
        source_info=f"Фото ({file.filename})",
    )
    return {"ref": ref, "faces_detected": len(faces), "person": db.get_person(person_id)}


@app.post("/api/persons/{person_id}/ref-from-temp")
def add_ref_from_temp(person_id: int, req: RefFromTempReq):
    person = db.get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Профиль не найден")
    item = _temp_frame_faces.get(req.temp_face_id)
    if not item:
        raise HTTPException(status_code=404, detail="Временное лицо истекло — откройте кадр заново")

    fname = f"ref_p{person_id}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(REFS_DIR / fname), item["crop_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    ref = db.add_person_ref(
        person_id=person_id,
        image_filename=fname,
        embedding=item["embedding"],
        source_info=item["source_info"],
    )
    return {"ref": ref, "person": db.get_person(person_id)}


@app.post("/api/persons/{person_id}/ref-from-face")
def add_ref_from_face(person_id: int, req: RefFromFaceReq):
    person = db.get_person(person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Профиль не найден")
    face = db.get_face(req.face_id)
    if not face:
        raise HTTPException(status_code=404, detail="Лицо не найдено в базе")

    src_crop = CROPS_DIR / face["crop_filename"]
    fname = f"ref_p{person_id}_{uuid.uuid4().hex[:8]}.jpg"
    if src_crop.exists():
        shutil.copyfile(src_crop, REFS_DIR / fname)
    ref = db.add_person_ref(
        person_id=person_id,
        image_filename=fname,
        embedding=face["embedding"],
        source_info=f"Кадр {int(face['timestamp_sec'])}с",
    )
    return {"ref": ref, "person": db.get_person(person_id)}


# ---------- Interactive Frame Picker ----------


@app.post("/api/video/frame-faces")
def detect_frame_faces(req: FrameFacesReq):
    _cleanup_temp_faces()
    video = db.get_video(req.video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Видео не найдено")

    frame = extract_frame_bgr(video["path"], req.timestamp_sec, max_width=2560)
    if frame is None:
        raise HTTPException(status_code=400, detail="Не удалось извлечь кадр на этом времени")

    fh, fw = frame.shape[:2]
    faces = engine.detect_and_embed(
        frame,
        input_size=640,
        score_thresh=req.det_thresh,
        tiled=req.tiled,
        min_face_px=18,
    )

    # Encode preview frame (scaled to max 1400px for snappy UI)
    prev_scale = min(1.0, 1400.0 / float(fw))
    preview = (
        cv2.resize(frame, (int(fw * prev_scale), int(fh * prev_scale)), interpolation=cv2.INTER_AREA)
        if prev_scale < 1.0
        else frame
    )
    _, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    frame_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    ts_int = int(req.timestamp_sec)
    mm, ss = divmod(ts_int, 60)
    hh, mm = divmod(mm, 60)
    ts_label = f"{hh:02d}:{mm:02d}:{ss:02d}" if hh else f"{mm:02d}:{ss:02d}"

    face_items = []
    for idx, f in enumerate(faces):
        crop = make_face_crop(frame, f.bbox, pad=0.35, out_size=180)
        _, cbuf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        crop_b64 = base64.b64encode(cbuf.tobytes()).decode("ascii")

        tid = uuid.uuid4().hex[:12]
        _temp_frame_faces[tid] = {
            "embedding": f.embedding,
            "crop_bgr": crop,
            "source_info": f"Кадр {ts_label}",
            "ts_created": time.time(),
        }
        face_items.append(
            {
                "temp_face_id": tid,
                "index": idx + 1,
                "score": round(float(f.score), 3),
                # Normalized coordinates (0..1) for responsive SVG/overlay boxes
                "norm_bbox": [
                    round(f.bbox[0] / fw, 5),
                    round(f.bbox[1] / fh, 5),
                    round(f.bbox[2] / fw, 5),
                    round(f.bbox[3] / fh, 5),
                ],
                "crop_b64": f"data:image/jpeg;base64,{crop_b64}",
            }
        )

    return {
        "timestamp_sec": req.timestamp_sec,
        "width": preview.shape[1],
        "height": preview.shape[0],
        "frame_b64": f"data:image/jpeg;base64,{frame_b64}",
        "faces": face_items,
    }


# ---------- Scanner Control ----------


@app.post("/api/scan/start")
def scan_start(req: ScanStartReq):
    res = scanner.start(
        video_id=req.video_id,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
        interval_sec=req.interval_sec,
        preset=req.preset,
        det_thresh=req.det_thresh,
        live_match_thresh=req.live_match_thresh,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])
    return {"ok": True, "scan": scanner.get_status()}


@app.post("/api/scan/stop")
def scan_stop():
    scanner.stop()
    return {"ok": True, "scan": scanner.get_status()}


@app.get("/api/scan/status")
def scan_status():
    st = scanner.get_status()
    vid = st.get("video_id")
    video = db.get_video(vid) if vid else None
    return {"scan": st, "video": video}


# ---------- Search & Browse ----------


@app.post("/api/search")
def search_faces(req: SearchReq):
    query_embs: List[np.ndarray] = []
    label = ""

    if req.person_id is not None:
        person = db.get_person(req.person_id)
        if not person:
            raise HTTPException(status_code=404, detail="Профиль не найден")
        query_embs = db.get_person_embeddings(req.person_id)
        label = person["name"]
    elif req.face_id is not None:
        face = db.get_face(req.face_id)
        if not face:
            raise HTTPException(status_code=404, detail="Лицо не найдено")
        query_embs = [face["embedding"]]
        label = f"Похожие на лицо #{req.face_id}"
    elif req.temp_face_id is not None:
        item = _temp_frame_faces.get(req.temp_face_id)
        if not item:
            raise HTTPException(status_code=404, detail="Временное лицо истекло")
        query_embs = [item["embedding"]]
        label = item["source_info"]
    else:
        raise HTTPException(status_code=400, detail="Укажите профиль или лицо для поиска")

    if not query_embs:
        return {"label": label, "total_raw": 0, "results": []}

    raw_matches = db.search_embeddings(
        video_id=req.video_id,
        query_embeddings=query_embs,
        threshold=req.threshold,
        min_det_score=req.min_det_score,
        limit=req.limit,
    )

    if req.group_episodes:
        results = _group_matches_into_episodes(
            raw_matches, gap_sec=req.group_gap_sec, sort_by=req.sort_by
        )
    else:
        results = (
            sorted(raw_matches, key=lambda x: x["timestamp_sec"])
            if req.sort_by == "time"
            else raw_matches
        )

    return {
        "label": label,
        "total_raw": len(raw_matches),
        "grouped": req.group_episodes,
        "results": results,
    }


@app.get("/api/faces")
def list_faces(
    video_id: int,
    offset: int = 0,
    limit: int = 60,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    min_det_score: float = 0.0,
):
    items, total = db.list_faces(
        video_id=video_id,
        offset=offset,
        limit=min(limit, 200),
        start_sec=start_sec,
        end_sec=end_sec,
        min_det_score=min_det_score,
    )
    return {"items": items, "total": total, "offset": offset, "limit": limit}


# ---------- Media & Video Streaming ----------


@app.get("/api/video/frame")
def get_video_frame(
    video_id: int,
    t: float = Query(..., ge=0),
    bbox: Optional[str] = None,
):
    video = db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Видео не найдено")
    frame = extract_frame_bgr(video["path"], t, max_width=1600)
    if frame is None:
        raise HTTPException(status_code=404, detail="Кадр не найден")

    if bbox:
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox.split(",")]
            sx = frame.shape[1] / float(video["width"])
            sy = frame.shape[0] / float(video["height"])
            p1 = (int(x1 * sx), int(y1 * sy))
            p2 = (int(x2 * sx), int(y2 * sy))
            cv2.rectangle(frame, p1, p2, (99, 102, 241), 4)
        except Exception:
            pass

    _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/video/stream/{video_id}")
def stream_video(video_id: int, request: Request):
    video = db.get_video(video_id)
    if not video or not os.path.isfile(video["path"]):
        raise HTTPException(status_code=404, detail="Видео не найдено")

    file_path = video["path"]
    file_size = os.path.getsize(file_path)
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(file_path, media_type="video/mp4")

    bytes_range = range_header.replace("bytes=", "").split("-")
    start = int(bytes_range[0]) if bytes_range[0] else 0
    end = int(bytes_range[1]) if len(bytes_range) > 1 and bytes_range[1] else min(start + 4 * 1024 * 1024 - 1, file_size - 1)
    end = min(end, file_size - 1)
    chunk_size = end - start + 1

    def iterfile():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(256 * 1024, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_size),
    }
    return StreamingResponse(iterfile(), status_code=206, headers=headers, media_type="video/mp4")


@app.get("/api/media/crops/{filename}")
def serve_crop(filename: str):
    p = CROPS_DIR / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404)
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/media/refs/{filename}")
def serve_ref(filename: str):
    p = REFS_DIR / Path(filename).name
    if not p.exists():
        raise HTTPException(status_code=404)
    return FileResponse(p, media_type="image/jpeg")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
