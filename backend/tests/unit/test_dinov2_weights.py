import torch

from backend.src.change_detection.models.dinov2_siamese import _resize_pos_embed


def test_resize_pos_embed_adapts_dinov2_518_to_256_shape() -> None:
    source = torch.randn(1, 1370, 384)
    target = torch.randn(1, 325, 384)

    resized = _resize_pos_embed(source, target)

    assert resized.shape == target.shape
    assert torch.equal(resized[:, 0], source[:, 0])
