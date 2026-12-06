"""Screenshots + overflow check of Arrow in every look, both themes and four screen sizes.

    python tools/ui_check.py                 # starts Arrow (mock face, offline answers) on port 8790, checks, stops
    python tools/ui_check.py --url http://127.0.0.1:8770 --sizes 1280x720
    python tools/ui_check.py --no-shots      # only the overflow check

Writes data/_ui_check/<theme>/<size>/<state>.png (not committed) and fails (exit 1) if, in any state:
  - the page scrolls sideways, or
  - a visible element sticks out of the window (unless it sits inside its own scroll box, e.g. a wide table), or
  - a block's text is wider than the block itself (text spilling out).
Uses Playwright with the installed Microsoft Edge (pip install playwright; no browser download needed).
"""

import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ["1280x720", "1366x768", "1920x1080", "390x844"]
THEMES = ["silver", "graphite"]
LOOKS = ["text", "visual", "steps", "example", "summary", "simple"]
QUESTION = "How do I choose a machine learning model for my data?"

# Runs in the page. Returns a list of problems (empty = fine).
CHECK_JS = r"""
() => {
  const W = document.documentElement.clientWidth, out = [];
  const name = (el) => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') +
    (typeof el.className === 'string' && el.className ? '.' + el.className.trim().split(/\s+/).slice(0, 2).join('.') : '');
  if (document.documentElement.scrollWidth > W + 1)
    out.push(`page scrolls sideways (${document.documentElement.scrollWidth}px > ${W}px)`);
  const drawerClosed = W <= 900 && !document.querySelector('.ar.side-open');
  const menuOpen = W <= 900 && !!document.querySelector('.ar.side-open');
  const clipped = (el) => {                     // inside a box that scrolls or clips sideways, or a closed drawer
    if (drawerClosed && el.closest('.ar-side')) return true;
    for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.overflowX !== 'visible' && a.scrollWidth > a.clientWidth + 1) return true;
    }
    return false;
  };
  for (const el of document.body.querySelectorAll('*')) {
    if (el.closest('.veil, svg, canvas, script, style')) continue;
    const s = getComputedStyle(el);
    if (s.display === 'none' || s.visibility === 'hidden' || s.position === 'fixed' && s.opacity === '0') continue;
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) continue;
    if ((r.right > W + 1 || r.left < -1) && !clipped(el))
      out.push(`${name(el)} sticks out of the window (${Math.round(r.left)}..${Math.round(r.right)} of ${W})`);
    const block = ['block', 'flex', 'grid', 'list-item', 'table-cell'].includes(s.display);
    if (block && s.overflowX === 'visible' && el.clientWidth > 0 && el.scrollWidth > el.clientWidth + 2 && !clipped(el)) {
      const text = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
      if (text) out.push(`${name(el)}: text wider than its box (${el.scrollWidth}px > ${el.clientWidth}px)`);
    }
  }
  // start screen: every button / card must be fully visible above the composer (not hidden behind it)
  const scroller = document.querySelector('#scroll');
  if (document.querySelector('#hello') && scroller && scroller.scrollTop === 0) {
    const bottom = Math.min(scroller.getBoundingClientRect().bottom, document.querySelector('#composer').getBoundingClientRect().top);
    for (const el of document.querySelectorAll('#hello button, #hello .ar-calib, #hello h1')) {
      const r = el.getBoundingClientRect();
      if (r.height && r.bottom > bottom + 1) out.push(`${name(el)} is below the fold / behind the composer on the start screen`);
    }
  }
  // the composer and the menu items must never be covered by something else
  for (const el of document.querySelectorAll('#send, #input, .ar-new, #theme, #burger')) {
    const r = el.getBoundingClientRect();
    if (!r.width || getComputedStyle(el).visibility === 'hidden' || clipped(el)) continue;
    if (menuOpen && !el.closest('.ar-side')) continue;           // the open menu covers the page on purpose
    const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    if (top && !el.contains(top) && !top.contains(el) && !top.closest('.pt-overlay, .ar-shade'))
      out.push(`${name(el)} is covered by ${name(top)}`);
  }
  return [...new Set(out)].slice(0, 12);
}
"""


def wait_up(url, secs=40):
    for _ in range(secs * 2):
        try:
            urllib.request.urlopen(url + "/arrow/config", timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="use a running Arrow instead of starting one")
    ap.add_argument("--sizes", nargs="*", default=SIZES)
    ap.add_argument("--themes", nargs="*", default=THEMES)
    ap.add_argument("--out", default=str(ROOT / "data" / "_ui_check"))
    ap.add_argument("--no-shots", action="store_true")
    args = ap.parse_args(argv)

    from playwright.sync_api import sync_playwright

    proc, url = None, args.url
    if not url:
        url = "http://127.0.0.1:8790"
        proc = subprocess.Popen([sys.executable, "run.py", "arrow", "--sensors", "mock", "--provider", "offline",
                                 "--no-browser", "--no-log", "--port", "8790"], cwd=ROOT,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_up(url):
            print("Arrow did not start")
            return 1
        problems, shots = {}, 0
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            for theme in args.themes:
                for size in args.sizes:
                    w, h = map(int, size.split("x"))
                    ctx = browser.new_context(viewport={"width": w, "height": h}, device_scale_factor=1,
                                              reduced_motion="reduce")
                    ctx.add_init_script(f"try {{ localStorage.setItem('arrow-theme', '{theme}') }} catch (e) {{}}")
                    page = ctx.new_page()
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    folder = Path(args.out) / theme / size
                    folder.mkdir(parents=True, exist_ok=True)

                    def snap(state):
                        nonlocal shots
                        page.wait_for_timeout(350)
                        found = page.evaluate(CHECK_JS)
                        if found:
                            problems[f"{theme} {size} {state}"] = found
                        if not args.no_shots:
                            page.screenshot(path=str(folder / f"{state}.png"))
                            shots += 1

                    page.goto(url + "/arrow/")
                    page.wait_for_selector("#veil.hidden", state="attached", timeout=15000)
                    page.wait_for_timeout(600)
                    snap("00_home")
                    if w <= 900:
                        page.click("#burger")
                        snap("01_menu")
                        page.click("#shade", position={"x": w - 10, "y": h // 2})
                    page.fill("#input", QUESTION)
                    page.keyboard.press("Enter")
                    page.wait_for_selector(".ar-answer .gx-block, .ar-answer > *:not(.ar-thinking)", timeout=30000)
                    page.wait_for_selector(".ar-toolbar:not(.pending)", timeout=30000)
                    # automatic switch: simulated frown -> Keep / Go back prompt
                    page.evaluate("fetch('/agent/frown', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})")
                    try:
                        page.wait_for_selector(".pt-prompt", timeout=20000)
                        snap("03_keep_prompt")
                        page.click("[data-r=keep]")
                    except Exception:
                        problems.setdefault(f"{theme} {size} auto-switch", []).append("no Keep / Go back prompt after a frown")
                    first = page.get_attribute(".ar-turn:last-child .ar-look", "data-look") or ""
                    done = set()
                    order = [first] + [k for k in LOOKS if k != first] if first in LOOKS else LOOKS
                    for i, look in enumerate(order):
                        if look != first or i:
                            page.click(".ar-turn:last-child [data-act=diff]")
                            page.wait_for_selector(".pt-look-opt", timeout=10000)
                            if len(done) == 1:
                                snap("02_picker")
                            page.click(f".pt-look-opt[data-look={look}]")
                            page.wait_for_selector(".ar-rewrite", state="detached", timeout=30000)
                        page.evaluate("document.querySelector('#scroll').scrollTo(0, 0)")
                        snap(f"10_{look}")
                        page.evaluate("const s = document.querySelector('#scroll'); s.scrollTo(0, s.scrollHeight)")
                        snap(f"11_{look}_end")
                        done.add(look)
                    if errors:
                        problems[f"{theme} {size} js"] = errors[:5]
                    ctx.close()
                    print(f"  {theme:8s} {size:9s} {'ok' if not any(k.startswith(f'{theme} {size}') for k in problems) else 'PROBLEMS'}")
            browser.close()
    finally:
        if proc:
            proc.terminate()
    for k, v in problems.items():
        print(f"\n{k}:")
        for p in v:
            print(f"  - {p}")
    print(f"\n{shots} screenshots in {args.out}" if shots else "")
    print("No overflow." if not problems else f"{len(problems)} state(s) with problems.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
