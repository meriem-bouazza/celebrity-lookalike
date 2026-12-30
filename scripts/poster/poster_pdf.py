"""Print the A1 poster (docs/poster/Main.dc.html) to a one-page PDF with headless Edge or Chrome.

The page must come from a local web server (see docs/poster/README.md), because the exported page shows its
built-in copy when opened as a file. The fonts come with the export (docs/poster/vendor/google-fonts/).

Needs websocket-client (pip install websocket-client) to talk to the browser (Chrome DevTools Protocol).

Usage:
    python scripts/poster/poster_pdf.py [--url http://localhost:8000/Main.dc.html] [--out docs/poster/Bouazza_Tsigka_Celebrity-Lookalike_Poster_A1.pdf]
"""
import argparse
import base64
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

WIDTH, HEIGHT = 3179, 2245  # poster size in CSS px (841 x 594 mm at 96 dpi)
PORT = 9334
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge", "google-chrome", "chromium", "chrome",
]
# A1 landscape page without margins; the page background fills the whole sheet
PAGE_CSS = ("@page { size: 841mm 594mm; margin: 0 } "
            "html, body { margin: 0 !important; padding: 0 !important; overflow: hidden !important; "
            f"background: #f6f2f4 !important; width: {WIDTH}px; height: {HEIGHT}px }}")


def find_browser(given: str | None) -> str:
    for name in ([given] if given else BROWSERS):
        if Path(name).exists() or shutil.which(name):
            return name
    raise SystemExit("No Edge or Chrome found. Give one with --browser.")


class Browser:
    """A headless browser with one page, driven over the DevTools Protocol."""

    def __init__(self, path: str, profile: str):
        self.process = subprocess.Popen([path, "--headless=new", f"--remote-debugging-port={PORT}",
                                         "--no-first-run", f"--user-data-dir={profile}", "--hide-scrollbars",
                                         "about:blank"])
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"))
                page = next(tab for tab in tabs if tab["type"] == "page")
                break
            except Exception:
                time.sleep(0.3)
        else:
            self.process.terminate()
            raise SystemExit("The browser did not start.")
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], timeout=60)
        self.n = 0

    def call(self, method: str, **params) -> dict:
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get("id") == self.n:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message.get("result", {})

    def close(self) -> None:
        self.ws.close()
        self.process.terminate()
        self.process.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000/Main.dc.html")
    parser.add_argument("--out", type=Path, default=Path("docs/poster/Bouazza_Tsigka_Celebrity-Lookalike_Poster_A1.pdf"))
    parser.add_argument("--browser", default=None, help="path to Edge or Chrome")
    parser.add_argument("--wait", type=float, default=8, help="seconds to let the page load")
    args = parser.parse_args()
    try:
        urllib.request.urlopen(args.url, timeout=5)
    except OSError:
        raise SystemExit(f"{args.url} does not answer. Start the server first (docs/poster/README.md).")

    # the browser may still hold files in its profile for a moment, so cleanup errors are ignored
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        browser = Browser(find_browser(args.browser), profile)
        try:
            browser.call("Page.enable")
            browser.call("Emulation.setDeviceMetricsOverride", width=WIDTH, height=HEIGHT, deviceScaleFactor=1,
                         mobile=False)
            browser.call("Page.navigate", url=args.url)
            time.sleep(args.wait)
            browser.call("Runtime.evaluate", expression=(
                "const style = document.createElement('style'); "
                f"style.textContent = {json.dumps(PAGE_CSS)}; document.head.appendChild(style);"))
            time.sleep(1)
            pdf = browser.call("Page.printToPDF", printBackground=True, preferCSSPageSize=True,
                               paperWidth=841 / 25.4, paperHeight=594 / 25.4,
                               marginTop=0, marginBottom=0, marginLeft=0, marginRight=0)
        finally:
            browser.close()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(base64.b64decode(pdf["data"]))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
