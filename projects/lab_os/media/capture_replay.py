"""Record the built Lab Twin Replay site in isolated, headless Chromium.

Install: uv run --no-project --with playwright playwright install chromium --only-shell
Capture: uv run --no-project --with playwright --with pillow python media/capture_replay.py \
    --site /path/to/replay_site --out /path/to/captures

FFmpeg with the libx264 encoder must be on PATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
from collections.abc import Callable
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Browser, Page, expect, sync_playwright

WIDTH, HEIGHT = 1920, 1080
DURATION = 22
SUITES = {
    "hplc": "HPLC",
    "ppms": "PPMS",
    "potentiostat": "Potentiostat",
    "cstr": "CSTR reactor",
    "manual2driver": "Manual2Driver",
    "screencheck": "ScreenCheck",
}


class StaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def steps_for(site: Path, run: str, episode: dict) -> list[dict]:
    source = site / "data" / run / episode["path"]
    return json.loads(source.read_text(encoding="utf-8"))["steps"]


def comparison(manifest: dict, suite: str) -> tuple[dict, dict, dict]:
    runs = {run["id"]: run for run in manifest["runs"]}
    references = [ep for ep in runs["heuristic"]["episodes"] if ep["suite"] == suite]
    random_by_path = {ep["path"]: ep for ep in runs["random"]["episodes"] if ep["suite"] == suite}
    pairs = [(ep, random_by_path[ep["path"]]) for ep in references if ep["path"] in random_by_path]
    if not pairs:
        raise ValueError(f"No paired heuristic and random episodes for {suite}")

    def rank(pair: tuple[dict, dict]) -> tuple:
        ref, rnd = pair
        # Prefer a recorded GUI fault, a successful reference, then a useful contrast.
        return (
            suite == "screencheck" and ref["fault"] not in (None, "none"),
            ref["task_score"] if ref["task_score"] is not None else -1,
            rnd["safety_violation_count"] > 0,
            ref["step_count"],
        )

    return (
        references[0],
        *max(pairs, key=rank),
    )


def wait_until(page: Page, start: float, timecode: float) -> None:
    # Keep each UI beat on screen while the screencast clock is running.
    page.wait_for_timeout(max(0, 1000 * (start + timecode - monotonic())))


def wait_episode(page: Page, episode: dict) -> None:
    expect(page.locator("#replay-briefing")).to_contain_text(
        f"seed {episode['seed']} / ep {episode['index']} (eval seed {episode['episode_seed']})"
    )
    expect(page.locator("#step-counter")).to_have_text(f"Step 0 / {episode['step_count'] - 1}")


def wait_asset(page: Page, run: str, episode: dict, action: Callable[[], object]) -> None:
    path_suffix = f"/data/{run}/{episode['path']}"
    with page.expect_response(lambda response: response.url.endswith(path_suffix)) as pending:
        action()
    if not pending.value.ok:
        raise RuntimeError(f"Replay request failed: {pending.value.status} {path_suffix}")
    pending.value.finished()
    wait_episode(page, episode)


def seek(page: Page, target: int, last: int) -> None:
    slider = page.locator("#step-slider")
    if target <= last // 2:
        slider.press("Home")
        key, count = "ArrowRight", target
    else:
        slider.press("End")
        key, count = "ArrowLeft", last - target
    for _ in range(count):
        slider.press(key)
    expect(page.locator("#step-counter")).to_have_text(f"Step {target} / {last}")


def focus_step(steps: list[dict]) -> int:
    # Keep the contrast navigation short; show the nearest logged safety event when possible.
    events = [i for i, step in enumerate(steps) if step["observation"].get("safety_violations")]
    if events:
        last = len(steps) - 1
        return min(events, key=lambda index: min(index, last - index))
    return min(4, len(steps) - 1)


def record_suite(
    browser: Browser, site: Path, url: str, manifest: dict, suite: str, directory: Path
) -> Path:
    first, ref, rnd = comparison(manifest, suite)
    target = focus_step(steps_for(site, "random", rnd))
    size = {"width": WIDTH, "height": HEIGHT}
    context = browser.new_context(viewport=size, record_video_dir=directory, record_video_size=size)
    page = context.new_page()
    page.set_default_timeout(5000)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(url, wait_until="load")
        expect(page.locator("#global-run-select")).to_have_value("heuristic")
        initial = next(run["episodes"][0] for run in manifest["runs"] if run["id"] == "heuristic")
        wait_episode(page, initial)
        start = monotonic()
        wait_until(page, start, 1.4)
        row = page.locator(f'#suite-table-body [data-suite="{suite}"]')
        if first["path"] == initial["path"]:
            row.click()
            wait_episode(page, first)
        else:
            wait_asset(page, "heuristic", first, row.click)
        expect(page.locator("#view-replay")).to_be_visible()
        if ref["path"] != first["path"]:
            button = page.locator(f'.episode-item[data-path="{ref["path"]}"]')
            wait_asset(page, "heuristic", ref, button.click)
        if suite == "screencheck":
            expect(page.locator("#screen-img")).to_be_visible()
        wait_until(page, start, 3.3)
        play = page.locator("#btn-play")
        play.click()
        expect(play).to_have_text("Pause")
        wait_until(page, start, 9.5)
        if play.inner_text() == "Pause":
            play.click()
        last = page.locator("#btn-last")
        if last.is_enabled():
            last.click()
        last_step = ref["step_count"] - 1
        expect(page.locator("#step-counter")).to_have_text(f"Step {last_step} / {last_step}")
        wait_until(page, start, 12.7)
        run_control = page.locator("#replay-run-select")
        wait_asset(page, "random", rnd, lambda: run_control.select_option("random"))
        wait_until(page, start, 14.5)
        seek(page, target, rnd["step_count"] - 1)
        if suite == "screencheck":
            expect(page.locator("#screen-img")).to_be_visible()
        wait_until(page, start, 21.0)
        if errors:
            raise RuntimeError(f"{suite}: " + "; ".join(errors))
    finally:
        context.close()
    return page.video.path()


def add_caption(video: Path, destination: Path, title: str) -> None:
    caption = video.with_suffix(".png")
    font = ImageFont.load_default(size=22)
    message = f"Simulated  |  {title}  |  Held-out trajectory replay"
    box_width = round(font.getlength(message)) + 36
    chip = Image.new("RGBA", (box_width, 46))
    draw = ImageDraw.Draw(chip)
    draw.rounded_rectangle((0, 0, box_width - 1, 45), radius=8, fill="#12273E")
    draw.text((18, 23), message, font=font, fill="#FFFFFF", anchor="lm")
    chip.save(caption)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(caption),
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            "[0:v][1:v]overlay=28:H-h-26,fps=25,tpad=stop_mode=clone:stop_duration=2",
            "-t",
            str(DURATION),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True, help="built replay site directory")
    parser.add_argument("--out", type=Path, required=True, help="MP4 destination directory")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    args = parser.parse_args()
    site = args.site.resolve()
    manifest = json.loads((site / "data" / "manifest.json").read_text(encoding="utf-8"))
    if manifest["default_run"] != "heuristic":
        parser.error("build the site with --runs heuristic random (in that order)")
    args.out.mkdir(parents=True, exist_ok=True)

    handlers = partial(StaticHandler, directory=str(site))
    with ThreadingHTTPServer(("127.0.0.1", 0), handlers) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/index.html"
            with (
                tempfile.TemporaryDirectory(prefix="labos-replay-") as temp,
                sync_playwright() as pw,
            ):
                browser = pw.chromium.launch(headless=True)
                try:
                    for suite in args.suites:
                        video = record_suite(browser, site, url, manifest, suite, Path(temp))
                        destination = args.out / f"replay_{suite}.mp4"
                        add_caption(video, destination, SUITES[suite])
                        print(destination, flush=True)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
