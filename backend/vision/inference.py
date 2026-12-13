from collections import Counter
from math import fsum
from pathlib import Path
from threading import Lock
from time import perf_counter

from PIL import Image

from backend.schemas.vision import Detection, ImageClassification, ImageNetGroupScores, ObjectDetection
from backend.vision.annotation import annotate
from backend.vision.models import ModelUnavailable, load_resnet, load_yolo

# ImageNet-1K label indices in torchvision's weight metadata. Wolves and wild cats are excluded.
ANIMAL_CLASSES = {"dog": (151, 269), "cat": (281, 286)}
ANIMAL_MAJORITY = 0.50

RESNET_LOCK = Lock()
YOLO_LOCK = Lock()


def animal_prediction(probabilities, labels: list[str], inference_ms: float) -> ImageClassification:
    index = max(range(len(probabilities)), key=probabilities.__getitem__)
    domestic = {
        animal: min(1.0, fsum(probabilities[first:end]))
        for animal, (first, end) in ANIMAL_CLASSES.items()
    }
    dog, cat = domestic["dog"], domestic["cat"]
    scores = ImageNetGroupScores(dog=dog, cat=cat, other=max(0.0, 1.0 - dog - cat))
    winner = "dog" if dog > cat else "cat"
    score = domestic[winner]
    # A strict majority means the winning group outweighs all remaining classes together.
    animal = winner if score > ANIMAL_MAJORITY else "unknown"
    return ImageClassification(
        animal=animal, group_scores=scores, confidence=score if animal != "unknown" else None,
        imagenet_class=labels[index],
        imagenet_confidence=float(probabilities[index]), inference_ms=inference_ms,
    )


def classify(image: Image.Image, root: Path) -> ImageClassification:
    with RESNET_LOCK:
        try:
            model, preprocess, labels = load_resnet(root)
        except Exception as error:
            raise ModelUnavailable("ResNet-18 could not be loaded") from error
        import torch

        began = perf_counter()
        with torch.inference_mode():
            scores = model(preprocess(image).unsqueeze(0)).softmax(dim=1)[0].tolist()
        elapsed = (perf_counter() - began) * 1000
    return animal_prediction(scores, labels, elapsed)


def detect(image: Image.Image, root: Path, threshold: float) -> ObjectDetection:
    # Ultralytics updates its cached predictor arguments during each call.
    with YOLO_LOCK:
        try:
            model = load_yolo(root)
        except Exception as error:
            raise ModelUnavailable("YOLOv8 Nano could not be loaded") from error

        began = perf_counter()
        result = model.predict(source=image, device="cpu", conf=threshold, imgsz=640, max_det=100, verbose=False)[0]
        detections = [
            Detection(label=result.names[int(class_id)], confidence=score, bbox_xyxy=coordinates)
            for coordinates, score, class_id in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
            )
        ]
        elapsed = (perf_counter() - began) * 1000

    return ObjectDetection(
        threshold=threshold, width=image.width, height=image.height, count=len(detections),
        class_counts=dict(Counter(item.label for item in detections)),
        detections=detections, annotated_jpeg_base64=annotate(image, detections), inference_ms=elapsed,
    )
