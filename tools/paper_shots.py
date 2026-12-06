"""High-resolution screenshots of Arrow for the papers (each look, the Keep / Go back prompt, the start screen).

    python tools/paper_shots.py        # -> papers/figures/ui/*.png (2x pixel density, silver theme)

Starts Arrow with the offline study answers and a simulated face, so no API credit is used.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ui_check import QUESTION, wait_up  # noqa: E402

OUT = ROOT / "papers" / "figures" / "ui"
LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]


def main():
    from playwright.sync_api import sync_playwright
    OUT.mkdir(parents=True, exist_ok=True)
    url = "http://127.0.0.1:8791"
    proc = subprocess.Popen([sys.executable, "run.py", "arrow", "--sensors", "mock", "--provider", "offline",
                             "--no-browser", "--no-log", "--port", "8791"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_up(url):
            print("Arrow did not start")
            return 1
        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="msedge", headless=True)
            ctx = b.new_context(viewport={"width": 1280, "height": 800}, device_scale_factor=2, reduced_motion="reduce")
            ctx.add_init_script("try { localStorage.setItem('arrow-theme', 'silver') } catch (e) {}")
            page = ctx.new_page()
            page.goto(url + "/arrow/")
            page.wait_for_selector("#veil.hidden", state="attached")
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT / "start.png"))
            page.fill("#input", QUESTION)
            page.keyboard.press("Enter")
            page.wait_for_selector(".ar-toolbar:not(.pending)", timeout=30000)
            page.evaluate("fetch('/agent/frown', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})")
            page.wait_for_selector(".pt-prompt", timeout=20000)
            page.wait_for_timeout(500)
            page.screenshot(path=str(OUT / "keep_prompt.png"))
            page.click("[data-r=keep]")
            page.set_viewport_size({"width": 1100, "height": 2400})          # tall: the whole answer in one shot
            for look in LOOKS:
                if page.get_attribute(".ar-turn:last-child .ar-look", "data-look") != look:
                    page.click(".ar-turn:last-child [data-act=diff]")
                    page.click(f".pt-look-opt[data-look={look}]")
                    page.wait_for_selector(".ar-rewrite", state="detached", timeout=30000)
                page.wait_for_timeout(500)
                page.locator(".ar-turn:last-child .ar-answer").screenshot(path=str(OUT / f"look_{look}.png"))
                print(f"  look_{look}.png")
            page.set_viewport_size({"width": 1280, "height": 800})
            page.click(".ar-turn:last-child [data-act=diff]")
            page.wait_for_selector(".pt-look-opt")
            page.wait_for_timeout(400)
            page.screenshot(path=str(OUT / "picker.png"))
            b.close()
    finally:
        proc.terminate()
    print(f"Saved to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
