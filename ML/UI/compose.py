import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

BACKGROUND_PATH = Path(__file__).parent / "background.png"  # put your booth background here
OUTPUT_SIZE = (1200, 800)   # final image size (w, h)
FILL = 0.70                 # drawing may take up to 70% of the background
INK_THRESHOLD = 40          # how different from the paper color a pixel must be to count as ink
CROP_PADDING = 24           # px of margin kept around the ink
CARD_BORDER = 20            # white border around the drawing


def crop_to_ink(img):
    """Trim extra whitespace: keep only the box containing the pen drawing."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb).astype(int)
    h, w = arr.shape[:2]

    # paper color = median of the four corners
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    paper = np.median(corners, axis=0)

    ink = np.abs(arr - paper).max(axis=2) > INK_THRESHOLD
    if not ink.any():
        return rgb  # nothing detected, return as is

    ys, xs = np.where(ink)
    box = (
        max(xs.min() - CROP_PADDING, 0),
        max(ys.min() - CROP_PADDING, 0),
        min(xs.max() + CROP_PADDING + 1, w),
        min(ys.max() + CROP_PADDING + 1, h),
    )
    return rgb.crop(box)


def load_background():
    """Background image, cover-fitted to OUTPUT_SIZE. Falls back to a gradient if the file is missing."""
    if BACKGROUND_PATH.exists():
        return ImageOps.fit(Image.open(BACKGROUND_PATH).convert("RGB"), OUTPUT_SIZE, Image.LANCZOS)

    w, h = OUTPUT_SIZE
    bg = Image.new("RGB", OUTPUT_SIZE)
    draw = ImageDraw.Draw(bg)
    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(30 + 40 * t), int(40 + 60 * t), int(90 + 80 * t)))
    return bg


def compose_showcase(png_bytes):
    """PNG bytes of the finished drawing -> JPEG bytes of the drawing centered on the background."""
    drawing = crop_to_ink(Image.open(io.BytesIO(png_bytes)))
    bg = load_background()
    bw, bh = bg.size

    # scale (up or down) so the drawing fits inside FILL of the background
    scale = min(bw * FILL / drawing.width, bh * FILL / drawing.height)
    drawing = drawing.resize(
        (max(1, round(drawing.width * scale)), max(1, round(drawing.height * scale))),
        Image.LANCZOS,
    )
    drawing = ImageOps.expand(drawing, border=CARD_BORDER, fill="white")

    bg.paste(drawing, ((bw - drawing.width) // 2, (bh - drawing.height) // 2))

    buf = io.BytesIO()
    bg.save(buf, format="JPEG", quality=90, optimize=True)  # JPEG keeps the email small
    return buf.getvalue()


if __name__ == "__main__":
    # quick test: python Showcase/compose.py drawing.png out.jpg
    import sys
    Path(sys.argv[2]).write_bytes(compose_showcase(Path(sys.argv[1]).read_bytes()))