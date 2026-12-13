import logging
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.routing import APIRoute

from backend.core.request_limits import bounded_request
from backend.schemas.vision import ImageClassification, ObjectDetection
from backend.vision import images, inference
from backend.vision.models import ModelUnavailable

log = logging.getLogger(__name__)
MAX_REQUEST_BYTES = images.MAX_IMAGE_BYTES + 64 * 1024  # Multipart headers and boundary.


class BoundedUploadRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def limited(request: Request):
            return await handle(await bounded_request(request, MAX_REQUEST_BYTES, "image_too_large"))

        return limited


router = APIRouter(prefix="/api/vision", tags=["Computer Vision"], route_class=BoundedUploadRoute)


def vision_root(request: Request) -> Path:
    return request.app.state.vision_dir


ImageFile = Annotated[UploadFile, File(description="Single-frame JPG, JPEG or PNG. Up to 10 MiB.")]
VisionRoot = Annotated[Path, Depends(vision_root)]


def predict(file: UploadFile, operation, *args):
    try:
        image = images.decode_image(file.file.read(images.MAX_IMAGE_BYTES + 1))
        return operation(image, *args)
    except images.ImageUploadError as error:
        raise HTTPException(error.status, str(error)) from None
    except ModelUnavailable as error:
        reason = type(error.__cause__ or error).__name__
        log.warning("Vision model unavailable for %s (%s)", operation.__name__, reason)
        raise HTTPException(503, "model_unavailable") from None
    except Exception as error:
        log.error("Vision inference failed for %s (%s)", operation.__name__, type(error).__name__)
        raise HTTPException(500, "inference_failed") from None


@router.post("/classify")
def classify_image(file: ImageFile, root: VisionRoot) -> ImageClassification:
    return predict(file, inference.classify, root)


@router.post("/detect")
def detect_objects(
    file: ImageFile, root: VisionRoot, threshold: Annotated[float, Query(ge=0.01, le=1.0)] = 0.25,
) -> ObjectDetection:
    return predict(file, inference.detect, root, threshold)
