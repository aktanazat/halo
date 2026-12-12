"""Capture one recorded step of the replay page as a 1920x1080 still (headless Edge).

The page lives in the untracked media/captures/replay_site directory. It is served unchanged,
with replay_film.css and a caption layer added, so the stills show the same recorded data as the
site replays at film sizes.
"""

import json
import math
import subprocess
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlencode

HERE = Path(__file__).resolve().parent
PAGE = HERE.parent / "captures/replay_site"
DURATION = 12  # app.js: one replay cycle in seconds
FILM_CSS = HERE / "replay_film.css"
FILM_SCRIPT = """<link rel="stylesheet" href="/film.css"><script>
const q = new URLSearchParams(location.search);
document.body.classList.add("film");
for (const key of ["title", "sub", "caption", "note"]) {
  if (!q.get(key)) continue;
  const el = document.createElement("div");
  el.className = "film-" + key;
  el.textContent = q.get(key);
  document.body.append(el);
}
const wait = setInterval(() => {
  if (!window.replayReady) return;
  clearInterval(wait);
  window.setReplayTime(Number(q.get("t")));
}, 20);
</script>"""


def step_time(suite, step):
    """Return the replay time at which the page shows the 1-based recorded step."""
    count = len(
        json.loads((PAGE / f"data/heuristic/replay/{suite}/seed0-ep0.json").read_bytes())["steps"]
    )
    progress = (step - 1) / (count - 1)
    return math.acos(1 - 2 * progress) / (2 * math.pi) * DURATION


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/film.html":
            body = (PAGE / "index.html").read_text(encoding="utf-8")
            body = body.replace("</body>", FILM_SCRIPT + "</body>").encode()
            kind = "text/html; charset=utf-8"
        elif path == "/film.css":
            body, kind = FILM_CSS.read_bytes(), "text/css; charset=utf-8"
        else:
            return super().do_GET()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def capture(edge, stills):
    """Write each still. Each item has suite, step (1-based), out, and optional text fields."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(PAGE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="lab-os-edge-") as profile:
            for still in stills:
                query = {
                    "capture": "",
                    "suite": still["suite"],
                    "t": step_time(still["suite"], still["step"]),
                }
                query.update(
                    {k: still[k] for k in ("title", "sub", "caption", "note") if still.get(k)}
                )
                url = f"http://127.0.0.1:{server.server_port}/film.html?{urlencode(query)}"
                subprocess.run(
                    [
                        str(edge),
                        "--headless",
                        "--disable-gpu",
                        "--hide-scrollbars",
                        "--window-size=1920,1080",
                        f"--user-data-dir={profile}",
                        "--virtual-time-budget=5000",
                        f"--screenshot={still['out']}",
                        url,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
    finally:
        server.shutdown()
