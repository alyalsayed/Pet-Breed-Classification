"""Tests for the BentoML batchable serving service."""

from PIL import Image

from serving.service import PetBreedService


def test_bentoml_service_health_and_batch_predict():
    service = PetBreedService()

    health = service.health()
    assert health["status"] == "healthy"
    assert health["num_classes"] == 37
    assert health["model_version"]

    img1 = Image.new("RGB", (256, 256), color=(120, 80, 40))
    img2 = Image.new("RGBA", (300, 300), color=(20, 140, 200, 128))
    results = service.predict([img1, img2])

    assert len(results) == 2
    for res in results:
        assert res["breed"]
        assert res["species"] in {"cat", "dog", "unknown"}
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top_3"]) == 3
        assert res["decision"] in {"accepted", "uncertain"}
        assert res["model_version"]
