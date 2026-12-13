"""Generate tests/e2e/assets/part.jpg offline: a grey metal washer on a light background."""
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    out = Path(__file__).parent / "assets" / "part.jpg"
    out.parent.mkdir(exist_ok=True)
    im = Image.new("RGB", (320, 240), (200, 200, 205))
    d = ImageDraw.Draw(im)
    d.ellipse((90, 50, 230, 190), fill=(120, 120, 130), outline=(40, 40, 40), width=6)
    d.ellipse((140, 100, 180, 140), fill=(200, 200, 205), outline=(40, 40, 40), width=4)
    im.save(out, format="JPEG", quality=90)


if __name__ == "__main__":
    main()
