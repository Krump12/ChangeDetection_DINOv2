from fastapi.testclient import TestClient

from backend.src.api.app import create_app


def test_health_and_model_routes_exist() -> None:
    client = TestClient(create_app())

    assert client.get("/health").status_code == 200
    models = client.get("/models")
    assert models.status_code == 200
    assert "models" in models.json()


def test_custom_model_validation_rejects_missing_file() -> None:
    client = TestClient(create_app())

    response = client.post("/models/validate", json={"checkpoint_path": "missing.pt"})

    assert response.status_code == 200
    assert response.json()["valid"] is False
