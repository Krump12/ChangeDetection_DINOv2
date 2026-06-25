from pathlib import Path

from PIL import Image

from backend.src.change_detection.data.pairing import discover_pairs


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), (1, 2, 3)).save(path)


def test_discover_pairs_reports_matches_and_skips(tmp_path: Path) -> None:
    _image(tmp_path / "A" / "same.png")
    _image(tmp_path / "B" / "same.png")
    _image(tmp_path / "A" / "missing_post.png")
    _image(tmp_path / "B" / "missing_pre.png")

    pairs, skipped = discover_pairs(tmp_path / "A", tmp_path / "B")

    assert [pair.name for pair in pairs] == ["same.png"]
    assert {item.reason for item in skipped} == {"missing_post_image", "missing_pre_image"}
