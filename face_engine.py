from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(__file__).resolve().parent / "models"

# Target 5-point facial landmarks for 112x112 ArcFace alignment
TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]
    score: float
    landmarks: np.ndarray  # shape (5, 2)
    embedding: np.ndarray  # shape (512,), L2-normalized


def _build_session(model_path: Path, use_coreml: bool = True) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    available = ort.get_available_providers()
    providers = []
    if use_coreml and "CoreMLExecutionProvider" in available:
        providers.append(
            (
                "CoreMLExecutionProvider",
                {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"},
            )
        )
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    try:
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=providers)
    except Exception:
        return ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )


class FaceEngine:
    """ONNX-based face detection (SCRFD det_10g) and recognition (ArcFace w600k_r50)."""

    def __init__(self, models_dir: Path = MODELS_DIR, use_coreml: bool = True):
        det_path = models_dir / "det_10g.onnx"
        rec_path = models_dir / "w600k_r50.onnx"
        if not det_path.exists() or not rec_path.exists():
            raise FileNotFoundError(
                f"Missing ONNX models in {models_dir}. Expected det_10g.onnx and w600k_r50.onnx."
            )
        self.det_sess = _build_session(det_path, use_coreml=use_coreml)
        self.rec_sess = _build_session(rec_path, use_coreml=use_coreml)
        self.det_input = self.det_sess.get_inputs()[0].name
        self.rec_input = self.rec_sess.get_inputs()[0].name
        self._grid_cache = {}
        self.strides = (8, 16, 32)
        self.anchors_per_cell = 2

    def _anchor_grid(self, input_size: int, stride: int) -> np.ndarray:
        key = (input_size, stride)
        if key not in self._grid_cache:
            feat_size = input_size // stride
            ys, xs = np.mgrid[:feat_size, :feat_size]
            centers = np.stack([xs, ys], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            centers = np.repeat(centers, self.anchors_per_cell, axis=0)
            self._grid_cache[key] = centers
        return self._grid_cache[key]

    def _detect_single(
        self,
        image_bgr: np.ndarray,
        input_size: int = 640,
        score_thresh: float = 0.45,
        nms_thresh: float = 0.4,
    ) -> List[Tuple[np.ndarray, float, np.ndarray]]:
        h, w = image_bgr.shape[:2]
        scale = min(input_size / float(h), input_size / float(w))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(input_size, input_size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self.det_sess.run(None, {self.det_input: blob})

        n_levels = len(self.strides)
        all_boxes = []
        all_scores = []
        all_kps = []

        for idx, stride in enumerate(self.strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + n_levels].reshape(-1, 4) * stride
            kps_preds = outputs[idx + 2 * n_levels].reshape(-1, 10) * stride

            keep = np.where(scores >= score_thresh)[0]
            if len(keep) == 0:
                continue

            anchors = self._anchor_grid(input_size, stride)[keep]
            b = bbox_preds[keep]
            x1 = (anchors[:, 0] - b[:, 0]) / scale
            y1 = (anchors[:, 1] - b[:, 1]) / scale
            x2 = (anchors[:, 0] + b[:, 2]) / scale
            y2 = (anchors[:, 1] + b[:, 3]) / scale
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            kp = kps_preds[keep].reshape(-1, 5, 2)
            kp[:, :, 0] = (anchors[:, 0:1] + kp[:, :, 0]) / scale
            kp[:, :, 1] = (anchors[:, 1:2] + kp[:, :, 1]) / scale

            all_boxes.append(boxes)
            all_scores.append(scores[keep])
            all_kps.append(kp)

        if not all_boxes:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)

        # OpenCV NMS expects [x, y, width, height]
        xywh = np.column_stack(
            [
                boxes_cat[:, 0],
                boxes_cat[:, 1],
                boxes_cat[:, 2] - boxes_cat[:, 0],
                boxes_cat[:, 3] - boxes_cat[:, 1],
            ]
        ).tolist()
        indices = cv2.dnn.NMSBoxes(xywh, scores_cat.tolist(), score_thresh, nms_thresh)
        if len(indices) == 0:
            return []

        flat_idx = np.array(indices).reshape(-1)
        results = []
        for i in flat_idx:
            box = boxes_cat[i]
            box[0] = np.clip(box[0], 0, w - 1)
            box[1] = np.clip(box[1], 0, h - 1)
            box[2] = np.clip(box[2], 0, w - 1)
            box[3] = np.clip(box[3], 0, h - 1)
            if box[2] - box[0] < 12 or box[3] - box[1] < 12:
                continue
            results.append((box, float(scores_cat[i]), kps_cat[i]))
        return results

    def _align_crop(self, image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        matrix, _ = cv2.estimateAffinePartial2D(
            landmarks.astype(np.float32), TEMPLATE_112, method=cv2.LMEDS
        )
        if matrix is None:
            return cv2.resize(image_bgr, (112, 112))
        return cv2.warpAffine(image_bgr, matrix, (112, 112), borderValue=(0, 0, 0))

    def _embed_aligned(self, aligned_bgr_list: List[np.ndarray]) -> np.ndarray:
        if not aligned_bgr_list:
            return np.empty((0, 512), dtype=np.float32)
        embeddings = []
        for crop in aligned_bgr_list:
            blob = cv2.dnn.blobFromImage(
                crop,
                scalefactor=1.0 / 127.5,
                size=(112, 112),
                mean=(127.5, 127.5, 127.5),
                swapRB=True,
            )
            feat = self.rec_sess.run(None, {self.rec_input: blob})[0].reshape(-1).astype(np.float32)
            norm = np.linalg.norm(feat)
            if norm > 1e-8:
                feat = feat / norm
            embeddings.append(feat)
        return np.vstack(embeddings)

    def detect_and_embed(
        self,
        image_bgr: np.ndarray,
        input_size: int = 640,
        score_thresh: float = 0.45,
        tiled: bool = False,
        min_face_px: int = 20,
    ) -> List[DetectedFace]:
        """Detect faces (optionally with 2x2 overlapping tiles for stadium crowds) and compute embeddings."""
        h, w = image_bgr.shape[:2]
        raw_dets = self._detect_single(image_bgr, input_size=input_size, score_thresh=score_thresh)

        if tiled and w >= 1280 and h >= 720:
            overlap = 0.12
            tw = int(w * (0.5 + overlap / 2))
            th = int(h * (0.5 + overlap / 2))
            tile_coords = [
                (0, 0, tw, th),
                (w - tw, 0, w, th),
                (0, h - th, tw, h),
                (w - tw, h - th, w, h),
            ]
            for ox, oy, ex, ey in tile_coords:
                tile = image_bgr[oy:ey, ox:ex]
                tile_dets = self._detect_single(
                    tile, input_size=input_size, score_thresh=score_thresh
                )
                for box, sc, kp in tile_dets:
                    shifted_box = box.copy()
                    shifted_box[0] += ox
                    shifted_box[2] += ox
                    shifted_box[1] += oy
                    shifted_box[3] += oy
                    shifted_kp = kp.copy()
                    shifted_kp[:, 0] += ox
                    shifted_kp[:, 1] += oy
                    raw_dets.append((shifted_box, sc, shifted_kp))

            # Deduplicate across full frame + tiles via NMS
            if raw_dets:
                xywh = [
                    [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
                    for b, _, _ in raw_dets
                ]
                scores = [s for _, s, _ in raw_dets]
                keep = cv2.dnn.NMSBoxes(xywh, scores, score_thresh, 0.42)
                if len(keep) > 0:
                    raw_dets = [raw_dets[int(i)] for i in np.array(keep).reshape(-1)]
                else:
                    raw_dets = []

        filtered = [
            d
            for d in raw_dets
            if (d[0][2] - d[0][0]) >= min_face_px and (d[0][3] - d[0][1]) >= min_face_px
        ]
        if not filtered:
            return []

        aligned = [self._align_crop(image_bgr, kp) for _, _, kp in filtered]
        embeddings = self._embed_aligned(aligned)

        faces = []
        for (box, sc, kp), emb in zip(filtered, embeddings):
            faces.append(
                DetectedFace(
                    bbox=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                    score=sc,
                    landmarks=kp,
                    embedding=emb,
                )
            )
        # Sort by face area descending
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces


def make_face_crop(
    image_bgr: np.ndarray, bbox: Tuple[int, int, int, int], pad: float = 0.35, out_size: int = 180
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    px = int(bw * pad)
    py = int(bh * pad)
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    ch, cw = crop.shape[:2]
    scale = out_size / float(max(ch, cw))
    if scale < 1.0:
        crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
    return crop
