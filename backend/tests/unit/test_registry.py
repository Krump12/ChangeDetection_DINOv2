import pytest

from backend.src.change_detection.models.base import ChangeDetectionModel
from backend.src.change_detection.models.registry import ModelRegistry


class TinyModel(ChangeDetectionModel):
    pass


def test_registry_creates_registered_model() -> None:
    registry = ModelRegistry()
    registry.register("tiny", lambda **_: TinyModel(), "tiny model")

    model = registry.create("tiny")

    assert isinstance(model, TinyModel)
    assert registry.list_types() == ["tiny"]


def test_registry_rejects_unknown_model() -> None:
    registry = ModelRegistry()
    with pytest.raises(KeyError):
        registry.create("missing")
