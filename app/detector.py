from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

SUPPORTED_CLASSES = [
    "person",
    "backpack",
    "umbrella",
    "handbag",
    "suitcase",
    "bottle",
    "cup",
    "chair",
    "couch",
    "potted plant",
    "laptop",
    "keyboard",
    "cell phone",
    "car",
    "dog",
    "cat",
    "bicycle",
    "bird",
    "bench",
    "sports ball",
    "kite",
]


class ObjectDetector:
    def __init__(self) -> None:
        # Downloads yolov8n.pt (~6 MB) to ~/.cache/ultralytics/ on first run
        self.model = YOLO("yolov8n.pt")

    def detect(
        self,
        jpeg_bytes: bytes,
        target: str,
        conf_threshold: float = 0.5,
    ) -> dict | None:
        """
        Run YOLOv8 on a JPEG frame and return the highest-confidence detection
        matching `target`, or None if not found.

        Returns a dict with keys: label, conf, x1, y1, x2, y2, frame_w, frame_h
        (pixel coordinates in the input frame, not normalised).
        """
        arr = np.frombuffer(jpeg_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        results = self.model(img, conf=conf_threshold, verbose=False)

        best: dict | None = None
        for r in results:
            for box in r.boxes:
                label = self.model.names[int(box.cls)]
                if label != target:
                    continue
                c = float(box.conf)
                if best is None or c > best["conf"]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    best = {
                        "label": label,
                        "conf": round(c, 3),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "frame_w": img.shape[1],
                        "frame_h": img.shape[0],
                    }

        return best


# Module-level singleton — loaded once at startup, shared across all connections
detector = ObjectDetector()
