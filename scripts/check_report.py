"""Chromium end-to-end test for the rendered demo, using local files only."""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
    errors = []
    external = []
    page = browser.new_page(viewport={"width": 1280, "height": 1000}, offline=True)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda req: external.append(req.url) if not req.url.startswith("file:") else None)
    page.goto(Path("docs/demo.html").resolve().as_uri())
    assert page.locator("h1").inner_text() == "ImageClassifier"

    def capture(n):
        if len(sys.argv) > 1:
            page.screenshot(path=Path(sys.argv[1]) / f"{n}.png")

    capture(0)
    page.locator("#theme").select_option("dark")
    assert page.locator("html").get_attribute("data-mode") == "dark"
    capture(1)
    page.locator("#filter").fill("features.1")
    assert page.locator("#count").inner_text().startswith("1 of")
    capture(2)
    page.locator("#filter").fill("")
    page.locator("#alerts").check()
    assert page.locator("#modules tr:visible").count() == 1 + page.locator("#modules .flag").count()
    if page.locator(".rec").count():
        page.locator(".rec summary").first.click()
        page.locator("#ranking").evaluate("node=>node.scrollIntoView()")
        capture(3)
    page.locator("#theme").select_option("light")
    capture(4)
    for width in [320, 390, 768, 1280]:
        page.set_viewport_size({"width": width, "height": 840})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
    assert not errors and not external, (errors, external)
    print(browser.version, "no external requests, no script errors, layouts OK")
    browser.close()
