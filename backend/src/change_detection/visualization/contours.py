from __future__ import annotations

from typing import List

import numpy as np


def extract_contours(mask: np.ndarray, threshold: float = 0.5) -> List[np.ndarray]:
    import cv2

    if mask.ndim == 3:
        mask = mask.squeeze()
    binary = (mask > threshold).astype("uint8") * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)
