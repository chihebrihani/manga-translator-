import base64
import io
import os
import textwrap
import time
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI()
app.mount("/static", StaticFiles(directory="."), name="static")

client = genai.Client()


class DialogueLine(BaseModel):
    order: int
    box_2d: list[int]  # [ymin, xmin, ymax, xmax] scaled 0-1000
    source_text: str
    translated_text: str
    note: str | None = None


class PageTranslation(BaseModel):
    filename: str
    detected_language: str
    lines: list[DialogueLine]
    rendered_image_base64: str | None = None
    error: str | None = None


class BatchTranslationResponse(BaseModel):
    target_language: str
    pages: list[PageTranslation]


def load_readable_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def render_translated_image(image_bytes: bytes, lines: list[DialogueLine]) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    width, height = img.size
    draw = ImageDraw.Draw(img)

    base_size = max(14, min(28, int(min(width, height) * 0.022)))

    for line in lines:
        if len(line.box_2d) != 4:
            continue
        ymin, xmin, ymax, xmax = line.box_2d
        pad_x = max(4, int(width * 0.004))
        pad_y = max(4, int(height * 0.004))

        left = max(0, min(width - 2, int((xmin / 1000) * width) - pad_x))
        top = max(0, min(height - 2, int((ymin / 1000) * height) - pad_y))
        right = max(left + 32, min(width, int((xmax / 1000) * width) + pad_x))
        bottom = max(top + 28, min(height, int((ymax / 1000) * height) + pad_y))

        draw.rectangle([left, top, right, bottom], fill="#ffffff", outline="#111827", width=1)

        box_w = max(right - left - 10, 24)
        box_h = max(bottom - top - 8, 20)

        font_size = base_size
        font = load_readable_font(font_size)
        wrapped = ""

        while font_size >= 11:
            font = load_readable_font(font_size)
            avg_char_w = max(6.0, font_size * 0.52)
            chars_per_line = max(5, int(box_w / avg_char_w))
            wrapped = textwrap.fill(line.translated_text.strip(), width=chars_per_line)
            bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=2)
            text_h = bbox[3] - bbox[1]
            text_w = bbox[2] - bbox[0]
            if text_h <= box_h and text_w <= box_w:
                break
            font_size -= 1

        bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=2)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        text_x = left + max(3, (box_w - text_w) // 2) + 3
        text_y = top + max(2, (box_h - text_h) // 2) + 2

        draw.multiline_text(
            (text_x, text_y),
            wrapped,
            fill="#000000",
            font=font,
            align="center",
            spacing=2,
        )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/translate", response_model=BatchTranslationResponse)
async def translate_manga(
    files: list[UploadFile] = File(...),
    target_language: str = Form("English"),
):
    results: list[PageTranslation] = []

    prompt = (
        f"Detect each speech bubble, text box, or caption on this manga page and translate it "
        f"into concise, natural {target_language} that fits inside comic bubbles. "
        "Order items in natural manga reading order (typically right-to-left, top-to-bottom for Japanese manga). "
        "For each item, return box_2d as [ymin, xmin, ymax, xmax] on a 0-1000 scale covering the text area, "
        "the original source_text, concise translated_text, and an optional brief note."
    )

    for idx, file in enumerate(files):
        if idx > 0:
            time.sleep(1.5)

        safe_name = file.filename or f"page_{idx + 1}"
        try:
            image_bytes = await file.read()
            mime_type = file.content_type or "image/jpeg"

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=PageTranslation,
                    temperature=0.2,
                ),
            )

            parsed = PageTranslation.model_validate_json(response.text)
            parsed.filename = safe_name
            try:
                parsed.rendered_image_base64 = render_translated_image(image_bytes, parsed.lines)
            except Exception:
                parsed.rendered_image_base64 = None
            results.append(parsed)
        except Exception as exc:
            results.append(
                PageTranslation(
                    filename=safe_name,
                    detected_language="unknown",
                    lines=[],
                    error=str(exc),
                )
            )

    return BatchTranslationResponse(
        target_language=target_language,
        pages=results,
    )
