import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CROPS_DIR = DATA_DIR / "crops"
REFS_DIR = DATA_DIR / "refs"
DB_PATH = DATA_DIR / "scanner.db"

PERSON_COLORS = [
    "#6366f1",  # indigo
    "#ec4899",  # pink
    "#10b981",  # emerald
    "#f59e0b",  # amber
    "#06b6d4",  # cyan
    "#ef4444",  # red
    "#8b5cf6",  # violet
    "#84cc16",  # lime
]


def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    REFS_DIR.mkdir(parents=True, exist_ok=True)


class Database:
    def __init__(self, db_path: Path = DB_PATH):
        ensure_dirs()
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

        # In-memory embedding cache per video_id for instant search
        # video_id -> (ids_array, embeddings_matrix_Nx512, timestamps_array, scores_array)
        self._cache: Dict[int, Dict[str, Any]] = {}

    def _init_schema(self):
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    path TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    youtube_url TEXT DEFAULT '',
                    duration REAL DEFAULT 0,
                    width INTEGER DEFAULT 0,
                    height INTEGER DEFAULT 0,
                    fps REAL DEFAULT 25,
                    last_scanned_sec REAL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS faces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    bbox_x1 INTEGER NOT NULL,
                    bbox_y1 INTEGER NOT NULL,
                    bbox_x2 INTEGER NOT NULL,
                    bbox_y2 INTEGER NOT NULL,
                    det_score REAL NOT NULL,
                    crop_filename TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_faces_video_time
                    ON faces(video_id, timestamp_sec);

                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    color TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS person_refs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER NOT NULL,
                    image_filename TEXT NOT NULL,
                    source_info TEXT DEFAULT '',
                    embedding BLOB NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE
                );
                """
            )
            self._conn.commit()

    def _invalidate_cache(self, video_id: int):
        self._cache.pop(video_id, None)

    # ---------- Videos ----------

    def upsert_video(
        self,
        path: str,
        title: str,
        duration: float,
        width: int,
        height: int,
        fps: float,
        youtube_url: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM videos WHERE path = ?", (path,)
            ).fetchone()
            if row:
                if youtube_url and not row["youtube_url"]:
                    self._conn.execute(
                        "UPDATE videos SET youtube_url = ? WHERE id = ?",
                        (youtube_url, row["id"]),
                    )
                    self._conn.commit()
                return self.get_video(row["id"])
            cur = self._conn.execute(
                """
                INSERT INTO videos (path, title, youtube_url, duration, width, height, fps, last_scanned_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (path, title, youtube_url, duration, width, height, fps, time.time()),
            )
            self._conn.commit()
            return self.get_video(cur.lastrowid)

    def get_video(self, video_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM videos WHERE id = ?", (video_id,)
            ).fetchone()
            if not row:
                return None
            count = self._conn.execute(
                "SELECT COUNT(*) FROM faces WHERE video_id = ?", (video_id,)
            ).fetchone()[0]
            d = dict(row)
            d["total_faces"] = count
            return d

    def list_videos(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM videos ORDER BY created_at DESC"
            ).fetchall()
            return [self.get_video(r["id"]) for r in rows]

    def update_video_progress(self, video_id: int, last_scanned_sec: float):
        with self._lock:
            self._conn.execute(
                "UPDATE videos SET last_scanned_sec = MAX(last_scanned_sec, ?) WHERE id = ?",
                (last_scanned_sec, video_id),
            )
            self._conn.commit()

    def update_video_youtube(self, video_id: int, youtube_url: str):
        with self._lock:
            self._conn.execute(
                "UPDATE videos SET youtube_url = ? WHERE id = ?",
                (youtube_url, video_id),
            )
            self._conn.commit()

    def clear_video_faces(self, video_id: int):
        with self._lock:
            rows = self._conn.execute(
                "SELECT crop_filename FROM faces WHERE video_id = ?", (video_id,)
            ).fetchall()
            for r in rows:
                p = CROPS_DIR / r["crop_filename"]
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            self._conn.execute("DELETE FROM faces WHERE video_id = ?", (video_id,))
            self._conn.execute(
                "UPDATE videos SET last_scanned_sec = 0 WHERE id = ?", (video_id,)
            )
            self._conn.commit()
            self._invalidate_cache(video_id)

    # ---------- Faces ----------

    def insert_faces_batch(self, video_id: int, faces: List[Dict[str, Any]]) -> List[int]:
        if not faces:
            return []
        ids = []
        with self._lock:
            cur = self._conn.cursor()
            for f in faces:
                emb: np.ndarray = f["embedding"].astype(np.float32)
                cur.execute(
                    """
                    INSERT INTO faces (
                        video_id, timestamp_sec, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        det_score, crop_filename, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        video_id,
                        float(f["timestamp_sec"]),
                        int(f["bbox"][0]),
                        int(f["bbox"][1]),
                        int(f["bbox"][2]),
                        int(f["bbox"][3]),
                        float(f["det_score"]),
                        f["crop_filename"],
                        emb.tobytes(),
                    ),
                )
                ids.append(cur.lastrowid)
            self._conn.commit()
            self._invalidate_cache(video_id)
        return ids

    def get_face(self, face_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM faces WHERE id = ?", (face_id,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_face(row, include_embedding=True)

    def get_faces_by_ids(self, face_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        if not face_ids:
            return {}
        with self._lock:
            placeholders = ",".join("?" for _ in face_ids)
            rows = self._conn.execute(
                f"SELECT id, video_id, timestamp_sec, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, crop_filename FROM faces WHERE id IN ({placeholders})",
                face_ids,
            ).fetchall()
            return {r["id"]: self._row_to_face(r, include_embedding=False) for r in rows}

    def list_faces(
        self,
        video_id: int,
        offset: int = 0,
        limit: int = 60,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        min_det_score: float = 0.0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        with self._lock:
            clauses = ["video_id = ?", "det_score >= ?"]
            params: List[Any] = [video_id, min_det_score]
            if start_sec is not None:
                clauses.append("timestamp_sec >= ?")
                params.append(start_sec)
            if end_sec is not None:
                clauses.append("timestamp_sec <= ?")
                params.append(end_sec)
            where = " AND ".join(clauses)
            total = self._conn.execute(
                f"SELECT COUNT(*) FROM faces WHERE {where}", params
            ).fetchone()[0]
            rows = self._conn.execute(
                f"""
                SELECT id, video_id, timestamp_sec, bbox_x1, bbox_y1, bbox_x2, bbox_y2, det_score, crop_filename
                FROM faces WHERE {where}
                ORDER BY timestamp_sec ASC, id ASC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()
            return [self._row_to_face(r, include_embedding=False) for r in rows], total

    def _row_to_face(self, row: sqlite3.Row, include_embedding: bool = False) -> Dict[str, Any]:
        d = {
            "id": row["id"],
            "video_id": row["video_id"],
            "timestamp_sec": row["timestamp_sec"],
            "bbox": [row["bbox_x1"], row["bbox_y1"], row["bbox_x2"], row["bbox_y2"]],
            "det_score": round(float(row["det_score"]), 4),
            "crop_filename": row["crop_filename"],
            "crop_url": f"/api/media/crops/{row['crop_filename']}",
        }
        if include_embedding:
            d["embedding"] = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        return d

    def get_video_embedding_index(self, video_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            if video_id in self._cache:
                return self._cache[video_id]
            rows = self._conn.execute(
                "SELECT id, timestamp_sec, det_score, embedding FROM faces WHERE video_id = ?",
                (video_id,),
            ).fetchall()
            if not rows:
                return None
            ids = np.array([r["id"] for r in rows], dtype=np.int64)
            timestamps = np.array([r["timestamp_sec"] for r in rows], dtype=np.float64)
            det_scores = np.array([r["det_score"] for r in rows], dtype=np.float32)
            embeddings = np.vstack(
                [np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]
            )
            # Ensure L2 normalized
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            embeddings = embeddings / norms
            entry = {
                "ids": ids,
                "timestamps": timestamps,
                "det_scores": det_scores,
                "embeddings": embeddings,
            }
            self._cache[video_id] = entry
            return entry

    def search_embeddings(
        self,
        video_id: int,
        query_embeddings: List[np.ndarray],
        threshold: float = 0.38,
        min_det_score: float = 0.45,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        if not query_embeddings:
            return []
        index = self.get_video_embedding_index(video_id)
        if not index:
            return []

        q = np.vstack([e.astype(np.float32).reshape(1, -1) for e in query_embeddings])
        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(q_norms, 1e-8)

        # (N, 512) @ (512, K) -> (N, K), take max similarity across person's reference photos
        sims_matrix = index["embeddings"] @ q.T
        best_sims = sims_matrix.max(axis=1)

        mask = (best_sims >= threshold) & (index["det_scores"] >= min_det_score)
        matched_indices = np.where(mask)[0]
        if len(matched_indices) == 0:
            return []

        matched_sims = best_sims[matched_indices]
        order = np.argsort(-matched_sims)[:limit]
        top_indices = matched_indices[order]
        top_ids = index["ids"][top_indices].tolist()
        top_sims = best_sims[top_indices].tolist()

        faces_map = self.get_faces_by_ids(top_ids)
        results = []
        for fid, sim in zip(top_ids, top_sims):
            face = faces_map.get(fid)
            if face:
                face["similarity"] = round(float(sim), 4)
                results.append(face)
        return results

    # ---------- Persons & References ----------

    def create_person(self, name: str, color: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if not color:
                count = self._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
                color = PERSON_COLORS[count % len(PERSON_COLORS)]
            cur = self._conn.execute(
                "INSERT INTO persons (name, color, created_at) VALUES (?, ?, ?)",
                (name.strip(), color, time.time()),
            )
            self._conn.commit()
            return self.get_person(cur.lastrowid)

    def get_person(self, person_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM persons WHERE id = ?", (person_id,)
            ).fetchone()
            if not row:
                return None
            refs = self._conn.execute(
                "SELECT id, person_id, image_filename, source_info, created_at FROM person_refs WHERE person_id = ? ORDER BY created_at DESC",
                (person_id,),
            ).fetchall()
            d = dict(row)
            d["refs"] = [
                {
                    "id": r["id"],
                    "person_id": r["person_id"],
                    "image_filename": r["image_filename"],
                    "image_url": f"/api/media/refs/{r['image_filename']}",
                    "source_info": r["source_info"],
                }
                for r in refs
            ]
            return d

    def list_persons(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM persons ORDER BY created_at ASC"
            ).fetchall()
            return [self.get_person(r["id"]) for r in rows]

    def delete_person(self, person_id: int):
        with self._lock:
            refs = self._conn.execute(
                "SELECT image_filename FROM person_refs WHERE person_id = ?",
                (person_id,),
            ).fetchall()
            for r in refs:
                p = REFS_DIR / r["image_filename"]
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            self._conn.execute("DELETE FROM person_refs WHERE person_id = ?", (person_id,))
            self._conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
            self._conn.commit()

    def add_person_ref(
        self,
        person_id: int,
        image_filename: str,
        embedding: np.ndarray,
        source_info: str = "",
    ) -> Dict[str, Any]:
        emb = embedding.astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO person_refs (person_id, image_filename, source_info, embedding, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (person_id, image_filename, source_info, emb.tobytes(), time.time()),
            )
            self._conn.commit()
            return {
                "id": cur.lastrowid,
                "person_id": person_id,
                "image_filename": image_filename,
                "image_url": f"/api/media/refs/{image_filename}",
                "source_info": source_info,
            }

    def delete_person_ref(self, ref_id: int):
        with self._lock:
            row = self._conn.execute(
                "SELECT image_filename FROM person_refs WHERE id = ?", (ref_id,)
            ).fetchone()
            if row:
                p = REFS_DIR / row["image_filename"]
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
                self._conn.execute("DELETE FROM person_refs WHERE id = ?", (ref_id,))
                self._conn.commit()

    def get_person_embeddings(self, person_id: int) -> List[np.ndarray]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT embedding FROM person_refs WHERE person_id = ?", (person_id,)
            ).fetchall()
            return [np.frombuffer(r["embedding"], dtype=np.float32).copy() for r in rows]

    def get_all_persons_embeddings(self) -> List[Dict[str, Any]]:
        persons = self.list_persons()
        result = []
        for p in persons:
            embs = self.get_person_embeddings(p["id"])
            if embs:
                mat = np.vstack([e.reshape(1, -1) for e in embs])
                result.append(
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "color": p["color"],
                        "embeddings": mat,
                    }
                )
        return result
