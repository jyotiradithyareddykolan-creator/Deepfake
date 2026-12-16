"""Face detection (OpenCV YuNet), eye-line alignment, cropping and IoU tracking."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from deepfake_detector.config import get_settings

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
CROP_SIZE = 224
CROP_MARGIN = 1.3  # box side multiplier: keeps hairline / jaw boundary where blending artifacts live


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in source-frame pixels
    score: float
    landmarks: np.ndarray  # (5, 2): right eye, left eye, nose, right mouth, left mouth
    crop: np.ndarray | None = None  # aligned RGB crop, CROP_SIZE x CROP_SIZE
    crop_transform: np.ndarray | None = None  # 2x3 affine frame -> crop


class FaceDetector:
    """Thread-safe wrapper around YuNet. One instance per process."""

    def __init__(self, model_path: Path | None = None, score_threshold: float | None = None,
                 min_size: int | None = None) -> None:
        s = get_settings()
        path = model_path or s.models_dir / YUNET_FILE
        if not path.exists():
            raise FileNotFoundError(f"Face detector model missing: {path}")
        self.score_threshold = score_threshold if score_threshold is not None else s.face_score_threshold
        self.min_size = min_size if min_size is not None else s.face_min_size
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), self.score_threshold, 0.3, 50)
        self._lock = threading.Lock()

    def detect(self, rgb: np.ndarray, max_side: int = 960) -> list[Face]:
        h, w = rgb.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        img = cv2.resize(rgb, (int(w * scale), int(h * scale))) if scale < 1.0 else rgb
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        with self._lock:
            self._det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, raw = self._det.detect(bgr)
        faces: list[Face] = []
        if raw is None:
            return faces
        for row in raw:
            x, y, bw, bh = (row[:4] / scale).tolist()
            if min(bw, bh) < self.min_size:
                continue
            lms = (row[4:14].reshape(5, 2) / scale).astype(np.float32)
            faces.append(Face(box=(int(x), int(y), int(bw), int(bh)), score=float(row[14]), landmarks=lms))
        faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return faces


def align_crop(rgb: np.ndarray, face: Face, size: int = CROP_SIZE, margin: float = CROP_MARGIN) -> Face:
    """Rotate so the eye line is horizontal, then take a square crop around the face box."""
    x, y, w, h = face.box
    right_eye, left_eye = face.landmarks[0], face.landmarks[1]
    dy, dx = float(left_eye[1] - right_eye[1]), float(left_eye[0] - right_eye[0])
    angle = float(np.degrees(np.arctan2(dy, dx)))
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * margin
    scale = size / side
    m = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    m[0, 2] += size / 2.0 - cx
    m[1, 2] += size / 2.0 - cy
    crop = cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    face.crop = crop
    face.crop_transform = m
    return face


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    items: list[tuple[int, Face]] = field(default_factory=list)  # (sampled-frame position, face)

    @property
    def last_box(self) -> tuple[int, int, int, int]:
        return self.items[-1][1].box


def track_faces(per_frame: list[list[Face]], iou_threshold: float = 0.3) -> list[Track]:
    """Greedy IoU association of detections across sampled frames into identity tracks."""
    tracks: list[Track] = []
    for pos, faces in enumerate(per_frame):
        unmatched = list(faces)
        for tr in sorted(tracks, key=lambda t: -len(t.items)):
            if not unmatched or tr.items[-1][0] == pos:
                continue
            best = max(unmatched, key=lambda f: iou(tr.last_box, f.box))
            if iou(tr.last_box, best.box) >= iou_threshold:
                tr.items.append((pos, best))
                unmatched.remove(best)
        for f in unmatched:
            tracks.append(Track(track_id=len(tracks), items=[(pos, f)]))
    return tracks
