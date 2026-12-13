import base64
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.api import vision as vision_api
from backend.core.config import Config
from backend.main import create_app
from backend.schemas.vision import Detection, ImageClassification, ImageNetGroupScores, ObjectDetection
from backend.vision import images, inference, models
from frontend.components.api import APIError
from frontend.views import vision as vision_view

API = "/api/vision"
SAMPLE_DIR = Path(".data/vision/samples")
real_weights = pytest.mark.skipif(
    os.getenv("RUN_VISION_SMOKE") != "1", reason="requires the optional CPU models and documented photo samples",
)


def image_bytes(kind="PNG", size=(32, 24), **kwargs):
    buffer = BytesIO()
    Image.new("RGB", size, "#906FE5").save(buffer, format=kind, **kwargs)
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path):
    weights_root = Config(tmp_path / "comments.sqlite3").vision_dir
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3", vision_dir=weights_root))) as api:
        yield api


def upload(client, endpoint, data, *, name="example.png", threshold=None):
    params = {} if threshold is None else {"threshold": threshold}
    return client.post(f"{API}/{endpoint}", params=params, files={"file": (name, data, "image/png")})


@pytest.mark.parametrize(("index", "expected"), [(151, "dog"), (268, "dog"), (281, "cat"), (285, "cat"),
                                                (269, "unknown"), (286, "unknown"), (671, "unknown")])
def test_imagenet_animal_mapping(index, expected):
    scores = [0.0] * 1000
    scores[index] = 0.9
    result = inference.animal_prediction(scores, [str(i) for i in range(1000)], 1.2)
    assert result.animal == expected
    if expected != "unknown":
        assert getattr(result.group_scores, expected) == 0.9
    else:
        assert result.group_scores.other == 1.0


def test_animal_confidence_sums_breeds_but_abstains_for_weak_or_non_animal_top_class():
    labels = ["class"] * 1000
    scores = [0.0] * 1000
    scores[151:153] = [0.32, 0.22]
    scores[0:2] = [0.24, 0.22]
    assert inference.animal_prediction(scores, labels, 1).group_scores.dog == pytest.approx(0.54)
    scores[151] = 0.20
    assert inference.animal_prediction(scores, labels, 1).animal == "unknown"
    scores[152:154] = [0.20, 0.10]
    scores[0] = 0.30
    assert inference.animal_prediction(scores, labels, 1).animal == "unknown"


def test_cat_majority_can_win_with_lynx_top1_without_counting_lynx_as_cat():
    labels = ["class"] * 1000
    labels[287] = "lynx"
    scores = [0.0] * 1000
    scores[281:283] = [0.32, 0.23]
    scores[287], scores[151] = 0.351, 0.099
    result = inference.animal_prediction(scores, labels, 1)
    assert result.animal == "cat"
    assert result.imagenet_class == "lynx"
    assert result.group_scores.cat == pytest.approx(0.55)
    assert result.group_scores.other == pytest.approx(0.351)

    scores[281:283] = [0.04, 0.02]
    scores[287] = 0.841
    result = inference.animal_prediction(scores, labels, 1)
    assert result.animal == "unknown"
    assert result.group_scores.cat == pytest.approx(0.06)


def test_abstains_at_exactly_half_or_when_pet_groups_split_the_vote():
    scores = [0.0] * 1000
    labels = ["class"] * 1000
    for cat, dog in [(0.50, 0.0), (0.45, 0.45)]:
        scores[281], scores[151], scores[0] = cat, dog, 1.0 - cat - dog
        result = inference.animal_prediction(scores, labels, 1)
        assert result.animal == "unknown"
        assert result.group_scores.cat == pytest.approx(cat)


def test_classification_upload_decodes_jpeg_and_normalizes_orientation(client, monkeypatch):
    def classify(image, root):
        assert (image.mode, image.size) == ("RGB", (24, 32))
        return ImageClassification(
            animal="dog", confidence=0.9, group_scores=ImageNetGroupScores(dog=0.9, cat=0.02, other=0.08),
            imagenet_class="Samoyed", imagenet_confidence=0.7, inference_ms=10,
        )

    monkeypatch.setattr(inference, "classify", classify)
    exif = Image.Exif()
    exif[274] = 6
    response = upload(client, "classify", image_bytes("JPEG", exif=exif), name="portrait.jpeg")
    assert response.status_code == 200
    assert response.json()["animal"] == "dog"
    assert response.json()["group_scores"] == {"dog": 0.9, "cat": 0.02, "other": 0.08}


@pytest.mark.parametrize(("data", "status", "reason"), [
    (b"", 422, "invalid_image"),
    (b"not an image", 422, "invalid_image"),
    (image_bytes("PNG")[:50], 422, "invalid_image"),
    (image_bytes("GIF"), 415, "unsupported_image"),
    (image_bytes(size=(6001, 1)), 413, "image_dimensions_too_large"),
])
def test_rejects_invalid_upload_before_model_inference(client, monkeypatch, data, status, reason):
    def classify(_image, _root):
        pytest.fail("Rejected image reached model inference")

    monkeypatch.setattr(inference, "classify", classify)
    response = upload(client, "classify", data)
    assert response.status_code == status
    assert response.json()["detail"] == reason


def test_upload_size_is_bounded_for_declared_and_streamed_requests(client, monkeypatch):
    monkeypatch.setattr(vision_api, "MAX_REQUEST_BYTES", 256)
    assert upload(client, "classify", b"x" * 300).status_code == 413
    streamed = client.post(f"{API}/classify", content=iter([b"x" * 128] * 3), headers={
        "Content-Type": "multipart/form-data; boundary=sample",
    })
    assert streamed.status_code == 413
    monkeypatch.setattr(vision_api, "MAX_REQUEST_BYTES", 1024)
    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", 32)
    assert upload(client, "detect", b"x" * 33).status_code == 413


def test_validates_threshold_and_handles_unavailable_model(client, monkeypatch):
    assert upload(client, "detect", image_bytes(), threshold=1.1).status_code == 422
    assert client.post(f"{API}/classify").status_code == 422

    def unavailable(_image, _root):
        raise models.ModelUnavailable("private path")

    monkeypatch.setattr(inference, "classify", unavailable)
    response = upload(client, "classify", image_bytes())
    assert response.status_code == 503
    assert response.json() == {"detail": "model_unavailable"}
    assert client.get("/health").status_code == 200


def test_wrong_checkpoint_digest_is_rejected_without_loading(tmp_path):
    path = tmp_path / "checkpoints" / models.YOLO_FILE
    path.parent.mkdir()
    path.write_bytes(b"wrong file")
    with pytest.raises(models.ModelUnavailable, match="checksum"):
        models.checkpoint(tmp_path, models.YOLO_FILE)


def test_first_download_is_verified_and_cached(tmp_path, monkeypatch):
    data = b"test checkpoint"
    url = "https://models.example/weights.pt"
    seen = []

    def open_checkpoint(requested, timeout):
        seen.append(requested)
        return BytesIO(data)

    monkeypatch.setitem(models.CHECKPOINTS, "weights.pt", (url, sha256(data).hexdigest(), 1024))
    monkeypatch.setattr(models, "urlopen", open_checkpoint)
    path = models.checkpoint(tmp_path, "weights.pt")
    assert path.read_bytes() == data
    assert models.checkpoint(tmp_path, "weights.pt") == path
    assert seen == [url]


def test_streamlit_uploads_images_and_renders_classification_and_detection(monkeypatch, client):
    original = image_bytes()

    def classify(_image, _root):
        return ImageClassification(
            animal="cat", confidence=0.91, group_scores=ImageNetGroupScores(dog=0.01, cat=0.91, other=0.08),
            imagenet_class="tabby", imagenet_confidence=0.8, inference_ms=10,
        )

    def detect(image, _root, threshold):
        box = Detection(label="cat", confidence=0.85, bbox_xyxy=(1, 1, 10, 10))
        return ObjectDetection(
            threshold=threshold, width=image.width, height=image.height, count=1, detections=[box],
            class_counts={"cat": 1}, annotated_jpeg_base64=base64.b64encode(image_bytes("JPEG")).decode(),
            inference_ms=12,
        )

    monkeypatch.setattr(inference, "classify", classify)
    monkeypatch.setattr(inference, "detect", detect)

    submitted = []

    def request(method, path, *, files, params, timeout):
        assert timeout == 120.0
        submitted.append((path, files["file"][0], params))
        response = client.request(method, path, files=files, params=params)
        if not response.is_success:
            raise APIError(response.status_code)
        return response.json()

    monkeypatch.setattr(vision_view, "request_json", request)
    cnn = AppTest.from_string(
        'from frontend.views.vision import render_classification\nrender_classification("ko", "CNN 이미지 분류")'
    ).run()
    cnn.file_uploader[0].upload("example.png", original, "image/png")
    cnn.button[0].click().run()
    assert not cnn.exception
    assert cnn.metric[0].value == "고양이"
    assert cnn.text[0].value == "고양이 91.0% · 개 1.0% · 기타 8.0%"
    cnn.button(key="FormSubmitter:vision_classify-예제로 체험하기").click().run()
    assert not cnn.exception
    assert cnn.metric[0].value == "고양이"
    assert submitted[-1] == ("/api/vision/classify", "cat.jpg", None)

    yolo = AppTest.from_string(
        'from frontend.views.vision import render_detection\nrender_detection("en", "YOLO Object Detection")'
    ).run()
    yolo.file_uploader[0].upload("example.png", original, "image/png")
    yolo.slider[0].set_value(0.55)
    yolo.button[0].click().run()
    assert not yolo.exception
    assert yolo.metric[0].value == "1"
    assert yolo.dataframe[0].value.iloc[0]["Class"] == "cat"
    yolo.button(key="FormSubmitter:vision_detect-Try an example").click().run()
    assert not yolo.exception
    assert yolo.metric[0].value == "1"
    assert submitted[-1] == ("/api/vision/detect", "fruit.jpg", {"threshold": 0.55})


@real_weights
def test_groups_match_the_pretrained_weights_metadata():
    from torchvision.models import ResNet18_Weights

    labels = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    first, end = inference.ANIMAL_CLASSES["dog"]
    assert (labels[first - 1], labels[first], labels[end - 1], labels[end]) == (
        "sea lion", "Chihuahua", "Mexican hairless", "timber wolf",
    )
    first, end = inference.ANIMAL_CLASSES["cat"]
    assert labels[first:end] == ["tabby", "tiger cat", "Persian cat", "Siamese cat", "Egyptian cat"]
    assert labels[end:end + 2] == ["cougar", "lynx"]


@real_weights
@pytest.mark.parametrize(("file", "expected"), [("dog.jpg", "dog"), ("cats.png", "cat"), ("bus.jpg", "unknown")])
def test_real_resnet_upload(client, file, expected):
    response = upload(client, "classify", (SAMPLE_DIR / file).read_bytes(), name=file)
    assert response.status_code == 200
    result = response.json()
    assert result["animal"] == expected
    assert result["inference_ms"] > 0
    print(file, result)


@real_weights
def test_real_yolo_upload_multiple_objects_and_empty_result(client):
    data = (SAMPLE_DIR / "bus.jpg").read_bytes()
    response = upload(client, "detect", data, name="bus.jpg", threshold=0.25)
    assert response.status_code == 200
    result = response.json()
    assert result["count"] >= 2
    assert {"bus", "person"} <= result["class_counts"].keys()
    for box in result["detections"]:
        x, y, x_end, y_end = box["bbox_xyxy"]
        assert 0 <= x <= x_end <= result["width"]
        assert 0 <= y <= y_end <= result["height"]
        assert box["confidence"] >= 0.25
    with Image.open(BytesIO(base64.b64decode(result["annotated_jpeg_base64"]))) as annotated:
        assert annotated.format == "JPEG"
    empty = upload(client, "detect", data, name="bus.jpg", threshold=1)
    assert empty.status_code == 200
    assert empty.json()["count"] == 0
    print("bus.jpg", result["class_counts"], [(item["label"], item["confidence"]) for item in result["detections"]])
