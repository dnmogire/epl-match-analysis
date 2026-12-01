"""Export the Streamlit report to PDF.

Usage (from the project folder):
    python src/export_pdf.py
    python src/export_pdf.py --repo-url https://github.com/YOUR_NAME/YOUR_REPO

It starts the Streamlit app, opens it in headless Chromium and prints it to report/epl_report.pdf.
Needs:  pip install playwright   and   playwright install chromium
"""
import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PORT = 8599


def wait_for_server(url, timeout=90):
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start in time")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", default=os.environ.get("REPO_URL", ""))
    ap.add_argument("--out", default=str(ROOT / "report" / "epl_report.pdf"))
    args = ap.parse_args()

    env = dict(os.environ)
    if args.repo_url:
        env["REPO_URL"] = args.repo_url
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "src" / "app.py"),
         "--server.headless", "true", "--server.port", str(PORT),
         "--browser.gatherUsageStats", "false"],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://localhost:{PORT}"
    try:
        wait_for_server(url)
        with sync_playwright() as p:
            launch = {}
            exe = os.environ.get("CHROMIUM_PATH")
            if exe:
                launch["executable_path"] = exe
            browser = p.chromium.launch(**launch)
            page = browser.new_page(viewport={"width": 1200, "height": 1600})
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector("text=9. GitHub repository", timeout=120000)
            time.sleep(8)  # let the figures finish drawing
            page.emulate_media(media="print")
            Path(args.out).parent.mkdir(exist_ok=True)
            page.pdf(path=args.out, format="Letter", print_background=True,
                     margin={"top": "0.5in", "bottom": "0.5in", "left": "0.5in", "right": "0.5in"})
            browser.close()
        print("Saved", args.out)
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()
