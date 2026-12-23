import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from scanner import FFMPEG_BIN

QUALITY_FORMATS = {
    "720p": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[height<=720]",
    "1080p": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]",
    "1440p": "bestvideo[height<=1440]+bestaudio/best[height<=1440]",
    "2160p": "bestvideo[height<=2160]+bestaudio/best[height<=2160]",
}

_PROGRESS_RE = re.compile(
    r"\[download\]\s+(?P<pct>\d+(?:\.\d+)?)%\s+of\s+~?(?P<total>\S+)"
    r"(?:\s+at\s+(?P<speed>\S+))?"
    r"(?:\s+ETA\s+(?P<eta>\S+))?"
)


def _ytdlp_cmd_prefix() -> List[str]:
    # Prefer yt-dlp binary in PATH / Homebrew, else python -m yt_dlp
    for candidate in (shutil.which("yt-dlp"), "/opt/homebrew/bin/yt-dlp", "/usr/local/bin/yt-dlp"):
        if candidate and os.path.isfile(candidate):
            return [candidate]
    return [sys.executable, "-m", "yt_dlp"]


def _default_download_dir() -> Path:
    dl = Path.home() / "Downloads"
    if dl.is_dir():
        return dl
    fallback = Path(__file__).resolve().parent / "data" / "videos"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


class YouTubeDownloader:
    def __init__(self, on_complete: Optional[Callable[[str, str], Dict[str, Any]]] = None):
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None

        self.state: Dict[str, Any] = {
            "running": False,
            "url": "",
            "quality": "1080p",
            "percent": 0.0,
            "total": "",
            "speed": "",
            "eta": "",
            "status_text": "Готов к загрузке",
            "output_path": "",
            "video": None,
            "error": None,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state)

    def cancel(self):
        self._stop_event.set()
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def start(self, url: str, quality: str = "1080p") -> Dict[str, Any]:
        url = url.strip()
        if not url or not re.match(r"^https?://", url, re.IGNORECASE):
            return {"ok": False, "error": "Введите корректную ссылку (https://www.youtube.com/...)"}
        if quality not in QUALITY_FORMATS:
            quality = "1080p"

        with self._lock:
            if self.state["running"]:
                return {"ok": False, "error": "Загрузка уже идёт"}

            self._stop_event.clear()
            self.state.update(
                {
                    "running": True,
                    "url": url,
                    "quality": quality,
                    "percent": 0.0,
                    "total": "",
                    "speed": "",
                    "eta": "",
                    "status_text": "Получаю информацию о видео...",
                    "output_path": "",
                    "video": None,
                    "error": None,
                }
            )
            self._thread = threading.Thread(
                target=self._run, args=(url, quality), daemon=True
            )
            self._thread.start()
            return {"ok": True}

    def _run(self, url: str, quality: str):
        out_dir = _default_download_dir()
        out_template = str(out_dir / "%(title)s.%(ext)s")
        fmt = QUALITY_FORMATS[quality]
        ffmpeg_dir = str(Path(FFMPEG_BIN).parent) if os.path.sep in FFMPEG_BIN else None

        cmd = [
            *_ytdlp_cmd_prefix(),
            "--no-playlist",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "--newline",
            "--progress-delta",
            "1",
            "--print",
            "after_move:FINAL_PATH:%(filepath)s",
            "-o",
            out_template,
            url,
        ]
        if ffmpeg_dir:
            cmd.insert(-2, "--ffmpeg-location")
            cmd.insert(-2, ffmpeg_dir)

        env = os.environ.copy()
        extra_path = "/opt/homebrew/bin:/usr/local/bin"
        if extra_path not in env.get("PATH", ""):
            env["PATH"] = f"{extra_path}{os.pathsep}{env.get('PATH', '')}"

        final_path = ""
        last_error_line = ""

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            self._proc = proc

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if self._stop_event.is_set():
                    break
                line = raw_line.strip()
                if not line:
                    continue

                if line.startswith("FINAL_PATH:"):
                    final_path = line[len("FINAL_PATH:") :].strip()
                    continue

                if line.startswith("ERROR:"):
                    last_error_line = line

                m = _PROGRESS_RE.search(line)
                if m:
                    with self._lock:
                        self.state["percent"] = float(m.group("pct"))
                        self.state["total"] = m.group("total") or ""
                        self.state["speed"] = m.group("speed") or ""
                        self.state["eta"] = m.group("eta") or ""
                        self.state["status_text"] = "Скачивание видео..."
                elif "[Merger]" in line or "Merging formats" in line:
                    with self._lock:
                        self.state["percent"] = 99.0
                        self.state["status_text"] = "Сборка видео и аудио (ffmpeg)..."
                elif "has already been downloaded" in line:
                    match_dest = re.search(r"\[download\]\s+(.+?)\s+has already been downloaded", line)
                    if match_dest and not final_path:
                        final_path = match_dest.group(1).strip()

            ret = proc.wait(timeout=10)
            if self._stop_event.is_set():
                with self._lock:
                    self.state["status_text"] = "Загрузка отменена"
                return

            if ret != 0:
                raise RuntimeError(last_error_line or f"yt-dlp завершился с кодом {ret}")

            if not final_path or not os.path.isfile(final_path):
                raise RuntimeError("Не удалось определить путь к скачанному файлу")

            video_obj = None
            if self._on_complete:
                video_obj = self._on_complete(final_path, url)

            with self._lock:
                self.state["percent"] = 100.0
                self.state["output_path"] = final_path
                self.state["video"] = video_obj
                self.state["status_text"] = "Готово! Видео подключено."
        except FileNotFoundError:
            with self._lock:
                self.state["error"] = "Не найден yt-dlp. Установите его: pip install yt-dlp"
                self.state["status_text"] = "Ошибка загрузки"
        except Exception as e:
            with self._lock:
                self.state["error"] = str(e)
                self.state["status_text"] = "Ошибка загрузки"
        finally:
            if self._proc and self._proc.poll() is None:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            with self._lock:
                self.state["running"] = False
