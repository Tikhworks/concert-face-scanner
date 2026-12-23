import json
import os
import platform
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from database import CROPS_DIR, Database
from face_engine import FaceEngine, make_face_crop


def _find_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    hb = Path("/opt/homebrew/bin") / name
    if hb.exists():
        return str(hb)
    return name


def _hwaccel_args() -> List[str]:
    if platform.system() == "Darwin":
        return ["-hwaccel", "videotoolbox"]
    return ["-hwaccel", "auto"]


FFMPEG_BIN = _find_bin("ffmpeg")
FFPROBE_BIN = _find_bin("ffprobe")

SCAN_PRESETS = {
    "fast": {
        "label": "Быстрый (1080p)",
        "decode_width": 1920,
        "det_size": 640,
        "tiled": False,
        "min_face_px": 22,
    },
    "balanced": {
        "label": "Сбалансированный (1440p + 2x2 тайлы)",
        "decode_width": 2560,
        "det_size": 640,
        "tiled": True,
        "min_face_px": 22,
    },
    "crowd_4k": {
        "label": "Толпа 4K (3840p + 2x2 тайлы)",
        "decode_width": 3840,
        "det_size": 640,
        "tiled": True,
        "min_face_px": 24,
    },
}


def probe_video(video_path: str) -> Dict[str, Any]:
    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,codec_name:format=duration",
        "-of",
        "json",
        video_path,
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode("utf-8")
    info = json.loads(out)
    stream = info["streams"][0]
    fmt = info.get("format", {})
    fps_str = stream.get("r_frame_rate", "25/1")
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(fps_str)
    duration = float(fmt.get("duration") or stream.get("duration") or 0)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 3),
        "codec": stream.get("codec_name", ""),
        "duration": round(duration, 2),
    }


def extract_frame_bgr(video_path: str, timestamp_sec: float, max_width: Optional[int] = None) -> Optional[np.ndarray]:
    vf = []
    if max_width:
        vf.append(f"scale='min({max_width},iw)':-2")
    hw = _hwaccel_args()
    cmd = [
        FFMPEG_BIN,
        "-hide_banner",
        "-loglevel",
        "error",
        *hw,
        "-ss",
        f"{max(0.0, timestamp_sec):.3f}",
        "-i",
        video_path,
        "-frames:v",
        "1",
    ]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-f", "image2pipe", "-vcodec", "png", "-"]
    try:
        data = subprocess.check_output(cmd, timeout=20)
    except Exception:
        # Retry with software decoding if hardware acceleration fails
        cmd_sw = [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            video_path,
            "-frames:v",
            "1",
        ]
        if vf:
            cmd_sw += ["-vf", ",".join(vf)]
        cmd_sw += ["-f", "image2pipe", "-vcodec", "png", "-"]
        data = subprocess.check_output(cmd_sw, timeout=20)
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


class VideoScanner:
    def __init__(self, db: Database, engine: FaceEngine):
        self.db = db
        self.engine = engine
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None

        self.state: Dict[str, Any] = {
            "running": False,
            "video_id": None,
            "start_sec": 0.0,
            "end_sec": 0.0,
            "current_sec": 0.0,
            "interval_sec": 1.0,
            "preset": "balanced",
            "frames_processed": 0,
            "faces_found": 0,
            "fps_processing": 0.0,
            "eta_sec": None,
            "live_matches": [],
            "error": None,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def stop(self):
        self._stop_event.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def start(
        self,
        video_id: int,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        interval_sec: float = 1.0,
        preset: str = "balanced",
        det_thresh: float = 0.50,
        live_match_thresh: float = 0.38,
    ) -> Dict[str, Any]:
        with self._lock:
            if self.state["running"]:
                return {"ok": False, "error": "Сканирование уже запущено"}

            video = self.db.get_video(video_id)
            if not video:
                return {"ok": False, "error": "Видео не найдено"}

            duration = float(video["duration"] or 0)
            actual_end = min(end_sec, duration) if end_sec and end_sec > 0 else duration
            actual_start = max(0.0, min(start_sec, actual_end))
            interval_sec = max(0.2, float(interval_sec))
            if preset not in SCAN_PRESETS:
                preset = "balanced"

            self._stop_event.clear()
            self.state.update(
                {
                    "running": True,
                    "video_id": video_id,
                    "start_sec": actual_start,
                    "end_sec": actual_end,
                    "current_sec": actual_start,
                    "interval_sec": interval_sec,
                    "preset": preset,
                    "frames_processed": 0,
                    "faces_found": 0,
                    "fps_processing": 0.0,
                    "eta_sec": None,
                    "live_matches": [],
                    "error": None,
                }
            )

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(
                    video,
                    actual_start,
                    actual_end,
                    interval_sec,
                    preset,
                    det_thresh,
                    live_match_thresh,
                ),
                daemon=True,
            )
            self._thread.start()
            return {"ok": True}

    def _run_loop(
        self,
        video: Dict[str, Any],
        start_sec: float,
        end_sec: float,
        interval_sec: float,
        preset_key: str,
        det_thresh: float,
        live_match_thresh: float,
    ):
        video_id = video["id"]
        video_path = video["path"]
        orig_w = int(video["width"])
        orig_h = int(video["height"])
        preset = SCAN_PRESETS[preset_key]

        decode_w = min(preset["decode_width"], orig_w)
        decode_h = int(round(orig_h * (decode_w / float(orig_w))))
        decode_h -= decode_h % 2  # keep even for ffmpeg

        scale_x = orig_w / float(decode_w)
        scale_y = orig_h / float(decode_h)
        sample_fps = 1.0 / interval_sec
        span_sec = max(0.1, end_sec - start_sec)

        cmd = [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            *_hwaccel_args(),
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            video_path,
            "-t",
            f"{span_sec:.3f}",
            "-vf",
            f"fps={sample_fps:.6f},scale={decode_w}:{decode_h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]

        frame_bytes = decode_w * decode_h * 3
        t_begin = time.time()
        last_db_commit = time.time()
        pending_batch: List[Dict[str, Any]] = []
        persons_cache = self.db.get_all_persons_embeddings()
        last_persons_refresh = time.time()

        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=frame_bytes * 2
            )
            self._proc = proc
            frame_idx = 0

            while not self._stop_event.is_set():
                raw = proc.stdout.read(frame_bytes)
                if not raw or len(raw) < frame_bytes:
                    break

                frame = np.frombuffer(raw, dtype=np.uint8).reshape((decode_h, decode_w, 3))
                ts = start_sec + frame_idx * interval_sec
                frame_idx += 1

                # Refresh person profiles every 10s so newly added people match live
                if time.time() - last_persons_refresh > 10.0:
                    persons_cache = self.db.get_all_persons_embeddings()
                    last_persons_refresh = time.time()

                detected = self.engine.detect_and_embed(
                    frame,
                    input_size=preset["det_size"],
                    score_thresh=det_thresh,
                    tiled=preset["tiled"],
                    min_face_px=preset["min_face_px"],
                )

                new_live_matches = []
                for det in detected:
                    crop = make_face_crop(frame, det.bbox, pad=0.35, out_size=180)
                    fname = f"v{video_id}_{int(ts*10)}_{uuid.uuid4().hex[:8]}.jpg"
                    cv2.imwrite(
                        str(CROPS_DIR / fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 86]
                    )
                    orig_bbox = [
                        int(round(det.bbox[0] * scale_x)),
                        int(round(det.bbox[1] * scale_y)),
                        int(round(det.bbox[2] * scale_x)),
                        int(round(det.bbox[3] * scale_y)),
                    ]
                    pending_batch.append(
                        {
                            "timestamp_sec": ts,
                            "bbox": orig_bbox,
                            "det_score": det.score,
                            "crop_filename": fname,
                            "embedding": det.embedding,
                        }
                    )

                    # Live check against registered persons
                    for p in persons_cache:
                        sim = float((p["embeddings"] @ det.embedding).max())
                        if sim >= live_match_thresh:
                            new_live_matches.append(
                                {
                                    "person_id": p["id"],
                                    "person_name": p["name"],
                                    "person_color": p["color"],
                                    "timestamp_sec": round(ts, 1),
                                    "similarity": round(sim, 4),
                                    "crop_url": f"/api/media/crops/{fname}",
                                    "bbox": orig_bbox,
                                }
                            )

                if len(pending_batch) >= 25 or (time.time() - last_db_commit) >= 3.0:
                    if pending_batch:
                        self.db.insert_faces_batch(video_id, pending_batch)
                        pending_batch.clear()
                    self.db.update_video_progress(video_id, ts)
                    last_db_commit = time.time()

                elapsed = max(0.001, time.time() - t_begin)
                fps_proc = frame_idx / elapsed
                total_frames = max(1, int(span_sec / interval_sec))
                rem_frames = max(0, total_frames - frame_idx)
                eta = rem_frames / fps_proc if fps_proc > 0 else None

                with self._lock:
                    self.state["current_sec"] = round(ts, 2)
                    self.state["frames_processed"] = frame_idx
                    self.state["faces_found"] += len(detected)
                    self.state["fps_processing"] = round(fps_proc, 2)
                    self.state["eta_sec"] = round(eta, 1) if eta is not None else None
                    if new_live_matches:
                        self.state["live_matches"] = (
                            new_live_matches + self.state["live_matches"]
                        )[:60]

            if pending_batch:
                self.db.insert_faces_batch(video_id, pending_batch)
                pending_batch.clear()

            if not self._stop_event.is_set():
                self.db.update_video_progress(video_id, end_sec)
                with self._lock:
                    self.state["current_sec"] = round(end_sec, 2)
                    self.state["eta_sec"] = 0.0

            proc.wait(timeout=5)
        except Exception as e:
            with self._lock:
                self.state["error"] = str(e)
        finally:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            with self._lock:
                self.state["running"] = False
