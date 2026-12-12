"""Render a staged terminal GIF from the exact stdout of a completed socket demo."""

import argparse
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def record(destination):
    result = subprocess.run(
        [sys.executable, "-m", "edge.demo", "--sim", "temp_controller"],
        check=False, capture_output=True, text=True,
    )
    if result.returncode:
        raise SystemExit(result.stderr or result.stdout or f"Demo exited {result.returncode}")
    transcript = result.stdout.rstrip()
    blocks = transcript.split("\n\n")
    font = ImageFont.load_default(size=25)
    title = ImageFont.load_default(size=17)
    width, height = 1200, 680
    frames = []
    for stop in range(1, len(blocks) + 1):
        image = Image.new("RGB", (width, height), "#0c1017")
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((24, 24, width - 24, height - 24), radius=18,
                               fill="#151c28", outline="#33425c", width=2)
        for x, color in zip((52, 73, 94), ("#ff9078", "#eec67a", "#6fcca7"), strict=True):
            draw.ellipse((x, 47, x + 10, 57), fill=color)
        draw.text((122, 41), "python -m edge.demo", fill="#a8b7ce", font=title)
        draw.text((1041, 41), "SIMULATED", fill="#edc37a", font=title)
        draw.line((24, 79, width - 24, 79), fill="#33425c", width=2)
        y = 102
        for line in "\n\n".join(blocks[:stop]).splitlines():
            color = "#dde9fa"
            if "REFUSED" in line:
                color = "#ffc595"
            elif "VERIFIED" in line:
                color = "#90e6bc"
            elif line.startswith(("SIMULATED", "SESSION")):
                color = "#96c6ff"
            if draw.textlength(line, font=font) > width - 88 or y + 28 > height - 26:
                raise RuntimeError("Terminal transcript does not fit the recording frame")
            draw.text((44, y), line, font=font, fill=color)
            y += 28 if line else 15
        frames.append(image)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        destination, save_all=True, append_images=frames[1:],
        duration=[2400] + [1800] * (len(frames) - 2) + [4400], loop=0,
    )
    destination.with_suffix(".txt").write_text(transcript + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    record(parser.parse_args().output)


if __name__ == "__main__":
    main()
