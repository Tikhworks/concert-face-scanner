import base64
import io
import os
import shutil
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
from face_engine import FaceEngine, make_face_crop
from scanner import SCAN_PRESETS, VideoScanner, extract_frame_bgr, probe_video

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_VIDEO_PATH = os.getenv("CONCERT_VIDEO_PATH", "").strip()
DEFAULT_YOUTUBE_URL = os.getenv("CONCERT_YOUTUBE_URL", "").strip()

app = FastAPI(title="Concert Face Scanner")
db = Database()
engine = FaceEngine(use_coreml=True)
scanner = VideoScanner(db, engine)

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


# ---------- Public Read-Only Finder API (Privacy-First, In-Memory Only) ----------

_public_query_cache: Dict[str, Dict[str, Any]] = {}


def _cleanup_public_cache():
    now = time.time()
    expired = [k for k, v in _public_query_cache.items() if now - v["ts"] > 900]
    for k in expired:
        _public_query_cache.pop(k, None)
    if len(_public_query_cache) > 200:
        oldest = sorted(_public_query_cache.items(), key=lambda kv: kv[1]["ts"])[:50]
        for k, _ in oldest:
            _public_query_cache.pop(k, None)


def _get_public_video() -> Dict[str, Any]:
    videos = db.list_videos()
    if not videos:
        raise HTTPException(status_code=404, detail="Концерт ещё не загружен")
    return videos[0]


class PublicTokenSearchReq(BaseModel):
    token: Optional[str] = None
    tokens: Optional[List[str]] = None
    threshold: float = 0.38
    group_episodes: bool = True
    group_gap_sec: float = 6.0
    sort_by: str = "similarity"


def _run_public_embedding_search(
    video: Dict[str, Any],
    embeddings: List[np.ndarray],
    threshold: float = 0.38,
    group_episodes: bool = True,
    group_gap_sec: float = 6.0,
    sort_by: str = "similarity",
) -> Dict[str, Any]:
    threshold = max(0.25, min(0.80, float(threshold)))
    raw_matches = db.search_embeddings(
        video_id=video["id"],
        query_embeddings=embeddings,
        threshold=threshold,
        min_det_score=0.45,
        limit=250,
    )
    if group_episodes:
        results = _group_matches_into_episodes(
            raw_matches, gap_sec=group_gap_sec, sort_by=sort_by
        )
    else:
        results = (
            sorted(raw_matches, key=lambda x: x["timestamp_sec"])
            if sort_by == "time"
            else raw_matches
        )
    return {
        "total_raw": len(raw_matches),
        "grouped": group_episodes,
        "results": results,
    }


def _register_public_routes(target_app: FastAPI, is_root_public: bool = False):
    @target_app.get("/api/public/info")
    def public_info():
        video = _get_public_video()
        return {
            "title": video["title"],
            "youtube_url": video.get("youtube_url", ""),
            "duration": video["duration"],
            "width": video["width"],
            "height": video["height"],
            "total_faces": video["total_faces"],
            "last_scanned_sec": video["last_scanned_sec"],
        }

    @target_app.post("/api/public/extract-faces")
    async def public_extract_faces(files: List[UploadFile] = File(...)):
        _cleanup_public_cache()
        if not files:
            raise HTTPException(status_code=400, detail="Выберите хотя бы одно фото")
        if len(files) > 3:
            raise HTTPException(status_code=400, detail="Можно загрузить максимум 3 фото")

        now = time.time()
        slots = []
        errors = []

        for f_upload in files:
            raw = await f_upload.read()
            if len(raw) > 15 * 1024 * 1024:
                errors.append(f"{f_upload.filename}: файл больше 15 МБ")
                continue

            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                errors.append(f"{f_upload.filename}: не удалось прочитать изображение")
                continue

            h, w = img.shape[:2]
            if max(h, w) > 2000:
                scale = 2000.0 / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

            faces = engine.detect_and_embed(
                img, input_size=640, score_thresh=0.35, tiled=False, min_face_px=16
            )
            if not faces:
                errors.append(f"{f_upload.filename}: лицо не найдено")
                continue

            detected_faces = []
            for idx, f in enumerate(faces[:8]):
                token = uuid.uuid4().hex
                _public_query_cache[token] = {"embedding": f.embedding, "ts": now}
                crop = make_face_crop(img, f.bbox, pad=0.35, out_size=160)
                _, cbuf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                crop_b64 = base64.b64encode(cbuf.tobytes()).decode("ascii")
                detected_faces.append(
                    {
                        "token": token,
                        "index": idx + 1,
                        "crop_b64": f"data:image/jpeg;base64,{crop_b64}",
                    }
                )
            slots.append(
                {
                    "id": uuid.uuid4().hex[:10],
                    "filename": f_upload.filename or "photo.jpg",
                    "active_token": detected_faces[0]["token"],
                    "faces": detected_faces,
                }
            )

        if not slots:
            detail = "; ".join(errors) if errors else "На загруженных фото не удалось найти лица."
            raise HTTPException(status_code=400, detail=detail)

        return {"slots": slots, "warnings": errors}

    @target_app.post("/api/public/search")
    async def public_search_upload(
        file: UploadFile = File(...),
        threshold: float = Form(0.38),
        group_episodes: bool = Form(True),
        sort_by: str = Form("similarity"),
    ):
        _cleanup_public_cache()
        video = _get_public_video()

        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Фото слишком большое (максимум 15 МБ)")

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(
                status_code=400,
                detail="Не удалось прочитать изображение. Попробуйте JPG или PNG.",
            )

        h, w = img.shape[:2]
        if max(h, w) > 2000:
            scale = 2000.0 / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        faces = engine.detect_and_embed(
            img, input_size=640, score_thresh=0.35, tiled=False, min_face_px=16
        )
        if not faces:
            raise HTTPException(
                status_code=400,
                detail="На фото не удалось найти лицо. Попробуйте более чёткое селфи без сильных перекрытий.",
            )

        detected_faces = []
        now = time.time()
        for idx, f in enumerate(faces[:8]):
            token = uuid.uuid4().hex
            _public_query_cache[token] = {"embedding": f.embedding, "ts": now}
            crop = make_face_crop(img, f.bbox, pad=0.35, out_size=160)
            _, cbuf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            crop_b64 = base64.b64encode(cbuf.tobytes()).decode("ascii")
            detected_faces.append(
                {
                    "token": token,
                    "index": idx + 1,
                    "crop_b64": f"data:image/jpeg;base64,{crop_b64}",
                }
            )

        active_token = detected_faces[0]["token"]
        search_res = _run_public_embedding_search(
            video=video,
            embeddings=[faces[0].embedding],
            threshold=threshold,
            group_episodes=group_episodes,
            sort_by=sort_by,
        )
        return {
            "detected_faces": detected_faces,
            "active_token": active_token,
            **search_res,
        }

    @target_app.post("/api/public/search-token")
    def public_search_by_token(req: PublicTokenSearchReq):
        _cleanup_public_cache()
        token_list = list(req.tokens or [])
        if req.token and req.token not in token_list:
            token_list.insert(0, req.token)
        token_list = token_list[:3]
        if not token_list:
            raise HTTPException(status_code=400, detail="Добавьте хотя бы одно фото для поиска")

        now = time.time()
        embs = []
        for tok in token_list:
            item = _public_query_cache.get(tok)
            if item:
                item["ts"] = now
                embs.append(item["embedding"])

        if not embs:
            raise HTTPException(
                status_code=404,
                detail="Сессия поиска истекла — пожалуйста, загрузите фото ещё раз.",
            )

        video = _get_public_video()
        search_res = _run_public_embedding_search(
            video=video,
            embeddings=embs,
            threshold=req.threshold,
            group_episodes=req.group_episodes,
            group_gap_sec=req.group_gap_sec,
            sort_by=req.sort_by,
        )
        return {"active_tokens": token_list, "photos_used": len(embs), **search_res}

    @target_app.get("/api/public/frame")
    def public_frame(
        t: float = Query(..., ge=0),
        bbox: Optional[str] = None,
        download: bool = False,
    ):
        video = _get_public_video()
        frame = extract_frame_bgr(video["path"], t, max_width=1920 if download else 1600)
        if frame is None:
            raise HTTPException(status_code=404, detail="Кадр не найден")

        if bbox:
            try:
                x1, y1, x2, y2 = [int(v) for v in bbox.split(",")]
                sx = frame.shape[1] / float(video["width"])
                sy = frame.shape[0] / float(video["height"])
                p1 = (int(x1 * sx), int(y1 * sy))
                p2 = (int(x2 * sx), int(y2 * sy))
                cv2.rectangle(frame, p1, p2, (236, 72, 153), 4)
            except Exception:
                pass

        _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90 if download else 85])
        headers = {}
        if download:
            ts_int = int(t)
            hh, rem = divmod(ts_int, 3600)
            mm, ss = divmod(rem, 60)
            headers["Content-Disposition"] = f'attachment; filename="concert_{hh:02d}-{mm:02d}-{ss:02d}.jpg"'
        return Response(content=buf.tobytes(), media_type="image/jpeg", headers=headers)

    @target_app.get("/api/public/video")
    def public_video_stream(request: Request):
        video = _get_public_video()
        return stream_video(video["id"], request)

    if is_root_public:
        @target_app.get("/api/media/crops/{filename}")
        def public_serve_crop(filename: str):
            return serve_crop(filename)

        target_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @target_app.get("/")
        def public_root():
            return FileResponse(STATIC_DIR / "find.html")
    else:
        @target_app.get("/find")
        def admin_find_page():
            return FileResponse(STATIC_DIR / "find.html")


_register_public_routes(app, is_root_public=False)

# Strictly read-only public FastAPI app (for Cloudflare Tunnel on port 8766)
public_app = FastAPI(title="Найди себя на концерте")
_register_public_routes(public_app, is_root_public=True)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
