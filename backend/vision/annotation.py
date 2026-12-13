import base64
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from backend.schemas.vision import Detection

COLORS = ("#B29BE9", "#E997BE", "#B1DBEC", "#F3D196", "#ADE0CA")


def annotate(image: Image.Image, detections: list[Detection]) -> str:
    canvas = image.copy()
    canvas.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=max(12, round(min(canvas.size) / 42)))
    scale_x, scale_y = canvas.width / image.width, canvas.height / image.height
    colors = {}

    for item in detections:
        color = colors.setdefault(item.label, COLORS[len(colors) % len(COLORS)])
        left, top, right, bottom = item.bbox_xyxy
        x, y, x_end, y_end = (
            round(left * scale_x), round(top * scale_y),
            round(right * scale_x), round(bottom * scale_y),
        )
        draw.rectangle((x, y, x_end, y_end), outline=color, width=max(2, canvas.width // 350))
        caption = f"{item.label} {item.confidence:.0%}"
        text_width = round(draw.textlength(caption, font=font)) + 8
        height = font.size + 6
        label_x = max(0, min(x, canvas.width - text_width))
        label_y = max(0, min(y - height, canvas.height - height))
        draw.rectangle((label_x, label_y, label_x + text_width, label_y + height), fill=color)
        draw.text((label_x + 4, label_y + 2), caption, fill="#241C37", font=font, anchor="lt")

    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
