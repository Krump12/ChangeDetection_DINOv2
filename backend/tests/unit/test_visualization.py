from pathlib import Path

import numpy as np
from PIL import Image

from backend.src.change_detection.visualization.contours import extract_contours
from backend.src.change_detection.visualization.overlays import save_contour_overlay


def test_contour_overlay_preserves_interior(tmp_path: Path) -> None:
    base = tmp_path / "base.png"
    out = tmp_path / "overlay.png"
    Image.new("RGB", (20, 20), (10, 20, 30)).save(base)
    mask = np.zeros((20, 20), dtype="uint8")
    mask[5:15, 5:15] = 255

    save_contour_overlay(base, mask, out, contour_width=1, threshold=127)

    overlay = np.asarray(Image.open(out).convert("RGB"))
    assert len(extract_contours(mask, threshold=127)) == 1
    assert (overlay[10, 10] == np.array([10, 20, 30])).all()
    assert not (overlay[5, 5] == np.array([10, 20, 30])).all()
