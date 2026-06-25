from pathlib import Path

from PIL import Image

from backend.src.api.schemas import BatchPredictionRequest, ModelArtifact
from backend.src.change_detection.models import dinov2_siamese  # noqa: F401
from backend.src.change_detection.engine.predictor import run_batch_prediction


def test_batch_prediction_creates_records_with_untrained_fallback(tmp_path: Path) -> None:
    pre = tmp_path / "A"
    post = tmp_path / "B"
    output = tmp_path / "out"
    pre.mkdir()
    post.mkdir()
    Image.new("RGB", (16, 16), (20, 20, 20)).save(pre / "one.png")
    Image.new("RGB", (16, 16), (30, 30, 30)).save(post / "one.png")

    request = BatchPredictionRequest(
        model=ModelArtifact(
            model_id="fallback",
            model_type="dinov2_siamese",
            checkpoint_path="",
            display_name="fallback",
            is_custom=True,
        ),
        pre_dir=str(pre),
        post_dir=str(post),
        output_dir=str(output),
        device="cpu",
    )

    results = run_batch_prediction(request, image_size=16)

    assert len(results) == 1
    assert results[0].status == "completed"
    assert (output / "summary.json").exists()
    assert Path(results[0].mask_path or "").exists()
    assert Path(results[0].overlay_path or "").exists()


def test_batch_prediction_reports_each_result_to_callback(tmp_path: Path) -> None:
    pre = tmp_path / "A"
    post = tmp_path / "B"
    output = tmp_path / "out"
    pre.mkdir()
    post.mkdir()
    for name in ["one.png", "two.png"]:
        Image.new("RGB", (16, 16), (20, 20, 20)).save(pre / name)
        Image.new("RGB", (16, 16), (30, 30, 30)).save(post / name)

    request = BatchPredictionRequest(
        model=ModelArtifact(
            model_id="fallback",
            model_type="dinov2_siamese",
            checkpoint_path="",
            display_name="fallback",
            is_custom=True,
        ),
        pre_dir=str(pre),
        post_dir=str(post),
        output_dir=str(output),
        device="cpu",
    )
    reported: list[str] = []

    results = run_batch_prediction(request, image_size=16, on_result=lambda result: reported.append(result.result_id))

    assert len(results) == 2
    assert reported == [result.result_id for result in results]
