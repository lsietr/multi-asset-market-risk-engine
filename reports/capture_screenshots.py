"""Capture dashboard screenshots for the README and report.

Start the dashboard first (``streamlit run app.py``), then run from the
project root:

    python reports/capture_screenshots.py [--url http://localhost:8501]

Drives a headless Chrome (via ``choreographer``, installed with ``kaleido``)
in light mode, waits until each page has finished rendering, and writes PNGs
to ``reports/screenshots/``. Uses a throwaway browser profile.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from pathlib import Path

import choreographer as choreo

OUT = Path(__file__).resolve().parent / "screenshots"
PAGES = {
    "overview": ("", "Executive overview"),
    "risk_analytics": ("risk", "Fat tails and Monte Carlo"),
    "backtesting": ("backtesting", "Coverage and independence tests"),
    "stress_testing": ("stress", "Scenario detail"),
    "risk_attribution": ("attribution", "Reconciliation"),
    "cpi_releases": ("macro", "How to read this"),
}
WIDTH, HEIGHT = 1440, 2000


async def evaluate(tab, expr: str):
    res = await tab.send_command("Runtime.evaluate", params={"expression": expr, "returnByValue": True})
    return res.get("result", {}).get("result", {}).get("value")


async def wait_for(tab, text: str, timeout: float = 90.0) -> None:
    """Wait until ``text`` is on the page and Streamlit reports nothing still running."""
    expr = (f"(document.body && document.body.innerText.includes({text!r})"
            " && !document.querySelector('[data-testid=\"stStatusWidget\"]'))")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if await evaluate(tab, expr):
            await asyncio.sleep(3.0)          # let Plotly finish drawing
            return
        await asyncio.sleep(1.0)
    raise TimeoutError(f"page did not show {text!r} within {timeout}s")


async def capture(base_url: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    async with choreo.Browser(headless=True) as browser:
        for name, (path, marker) in PAGES.items():
            tab = await browser.create_tab("about:blank", window=True)   # size set below via device metrics
            await tab.send_command("Emulation.setEmulatedMedia",
                                   params={"features": [{"name": "prefers-color-scheme", "value": "light"}]})
            await tab.send_command("Emulation.setDeviceMetricsOverride",
                                   params={"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False})
            await tab.send_command("Page.enable")
            await tab.send_command("Page.navigate", params={"url": f"{base_url.rstrip('/')}/{path}"})
            await wait_for(tab, marker)
            shot = await tab.send_command("Page.captureScreenshot", params={"format": "png"})
            (OUT / f"{name}.png").write_bytes(base64.b64decode(shot["result"]["data"]))
            print("wrote", (OUT / f"{name}.png").name)
            await browser.close_tab(tab)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    asyncio.run(capture(parser.parse_args().url))
