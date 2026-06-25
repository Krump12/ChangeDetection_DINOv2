from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image

from .contours import extract_contours


def save_contour_overlay(
    base_image_path: Union[str, Path],
    mask: np.ndarray,
    output_path: Union[str, Path],
    contour_color: Tuple[int, int, int] = (255, 0, 0),
    contour_width: int = 2,
    threshold: float = 0.5,
    transparent_interior: bool = True,
) -> Path:
    if not transparent_interior:
        raise ValueError("Accepted overlays must keep contour interiors transparent")

    import cv2

    image = np.asarray(Image.open(base_image_path).convert("RGB")).copy()
    before = image.copy()
    contours = extract_contours(mask, threshold=threshold)
    cv2.drawContours(image, contours, contourIdx=-1, color=contour_color, thickness=contour_width)

    fill_probe = np.zeros(image.shape[:2], dtype="uint8")
    cv2.drawContours(fill_probe, contours, -1, 1, thickness=cv2.FILLED)
    border_probe = np.zeros(image.shape[:2], dtype="uint8")
    cv2.drawContours(border_probe, contours, -1, 1, thickness=contour_width)
    interior = (fill_probe == 1) & (border_probe == 0)
    if interior.any() and not np.array_equal(image[interior], before[interior]):
        raise RuntimeError("Overlay modified contour interiors")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(target)
    return target
