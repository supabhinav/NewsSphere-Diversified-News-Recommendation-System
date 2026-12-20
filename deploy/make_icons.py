"""
Draws the site icon as PNGs (and favicon.ico) from the same shapes as
frontend/static/images/icon.svg, for browsers and phones that want a
bitmap. Run once after changing the icon:

    python -m deploy.make_icons
"""

import os

from PIL import Image, ImageChops, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "frontend", "static", "images")

TEAL = (11, 95, 107, 255)
WHITE = (255, 255, 255, 255)
SCALE = 16  # Drawn large, then shrunk, for smooth edges.


def draw(size, padding=0.0):
    """The globe on a transparent square; padding is a share of the side."""

    big = 64 * SCALE
    inset = padding * big

    def at(value):
        return inset + value * SCALE * (big - 2 * inset) / big

    globe = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(globe).ellipse([at(2), at(2), at(62), at(62)], fill=TEAL)

    lines = Image.new("L", (big, big), 0)
    pen = ImageDraw.Draw(lines)
    width = round(3.2 * SCALE * (big - 2 * inset) / big)
    pen.ellipse([at(20), at(5), at(44), at(59)], outline=255, width=width)
    for y in (18.5, 32, 45.5):
        pen.line([at(0), at(y), at(64), at(y)], fill=255, width=width)

    # Lines only inside the globe.
    inside = Image.new("L", (big, big), 0)
    ImageDraw.Draw(inside).ellipse([at(2), at(2), at(62), at(62)], fill=255)
    globe.paste(WHITE, (0, 0), ImageChops.multiply(lines, inside))

    return globe.resize((size, size), Image.LANCZOS)


def main():
    draw(32).save(os.path.join(OUT, "icon-32.png"))
    draw(192).save(os.path.join(OUT, "icon-192.png"))
    draw(512).save(os.path.join(OUT, "icon-512.png"))

    # Home screens show the icon on a square tile: a white tile with room
    # around the globe.
    tile = Image.new("RGBA", (180, 180), WHITE)
    tile.alpha_composite(draw(180, padding=0.1))
    tile.convert("RGB").save(os.path.join(OUT, "apple-touch-icon.png"))

    draw(256).save(os.path.join(OUT, "favicon.ico"), sizes=[(16, 16), (32, 32), (48, 48)])


if __name__ == "__main__":
    main()
