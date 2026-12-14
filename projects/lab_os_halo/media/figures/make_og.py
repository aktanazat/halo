"""Render the social preview using Windows system fonts."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONTS = Path("C:/Windows/Fonts")


def main():
    image = Image.new("RGB", (1200, 630), "#09090b")
    draw = ImageDraw.Draw(image)
    head = ImageFont.truetype(str(FONTS / "seguisb.ttf"), 72)
    body = ImageFont.truetype(str(FONTS / "seguisb.ttf"), 32)
    small = ImageFont.truetype(str(FONTS / "seguisb.ttf"), 22)
    draw.text((64, 175), "Lab OS", font=head, fill="#fafafa")
    draw.text((64, 295), "AI operators for lab tasks", font=body, fill="#fafafa")
    draw.text((64, 365), "Team lead: @davrens101", font=small, fill="#a1a1aa")
    draw.text(
        (64, 530),
        "All instruments, data and replays are simulated. No real hardware was used.",
        font=small,
        fill="#a1a1aa",
    )
    poster = Image.open(ROOT / "site/assets/replay_hplc.webp").convert("RGB")
    poster = poster.crop((0, 65, 960, 405))
    poster = poster.resize((472, 167), Image.Resampling.LANCZOS)
    image.paste(poster, (664, 190))
    draw.text((664, 365), "Scripted replay", font=small, fill="#a1a1aa")
    image.save(ROOT / "site/assets/og.png", optimize=True)


if __name__ == "__main__":
    main()
