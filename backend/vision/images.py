from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 6000
SUPPORTED_FORMATS = {"JPEG", "PNG"}


class ImageUploadError(Exception):
    def __init__(self, code: str, status: int):
        super().__init__(code)
        self.status = status


def decode_image(data: bytes) -> Image.Image:
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageUploadError("image_too_large", 413)
    if not data:
        raise ImageUploadError("invalid_image", 422)

    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in SUPPORTED_FORMATS or getattr(image, "is_animated", False):
                raise ImageUploadError("unsupported_image", 415)
            if max(image.size) > MAX_IMAGE_SIDE or image.width * image.height > MAX_IMAGE_PIXELS:
                raise ImageUploadError("image_dimensions_too_large", 413)
            image.verify()

        with Image.open(BytesIO(data)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise ImageUploadError("image_dimensions_too_large", 413) from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise ImageUploadError("invalid_image", 422) from None
