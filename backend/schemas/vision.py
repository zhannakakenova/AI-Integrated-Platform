from typing import Annotated, Literal

from pydantic import BaseModel, Field

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class ImageNetGroupScores(BaseModel):
    """Uncalibrated sums over disjoint subsets of the ImageNet softmax."""

    dog: Confidence
    cat: Confidence
    other: Confidence


class ImageClassification(BaseModel):
    model: Literal["ResNet-18"] = "ResNet-18"
    animal: Literal["dog", "cat", "unknown"]
    group_scores: ImageNetGroupScores
    confidence: Annotated[
        Confidence | None,
        Field(deprecated=True, description="Legacy winning group score. Uncalibrated, null on abstention."),
    ]
    imagenet_class: str
    imagenet_confidence: Confidence
    inference_ms: Annotated[float, Field(ge=0)]


class Detection(BaseModel):
    label: str
    confidence: Confidence
    bbox_xyxy: Annotated[
        tuple[float, float, float, float],
        Field(description="Left, top, right, bottom in pixels of the EXIF-normalized original image."),
    ]


class ObjectDetection(BaseModel):
    model: Literal["YOLOv8 Nano"] = "YOLOv8 Nano"
    threshold: Confidence
    width: int
    height: int
    count: int
    class_counts: dict[str, int]
    detections: list[Detection]
    annotated_jpeg_base64: str
    inference_ms: Annotated[float, Field(ge=0)]
