"""Exercise a running local dashboard against the saved study in headless Chrome."""

import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(page, dest):
    locate = page.locator
    expect(locate("#identity")).to_contain_text("Step", timeout=45000)
    trial = locate(".scope").inner_text().split("/")[2].split()[0]
    with (ROOT / "data" / "processed" / trial / "steps.csv").open(
        encoding="utf-8"
    ) as f:
        steps = list(csv.DictReader(f))
    menu = locate("[data-testid=stSidebar] [role=radiogroup] label")

    def navigate(i, title):
        menu.nth(i).click()
        expect(locate("h1")).to_have_text(title)
        expect(locate("[data-testid=stException]")).to_have_count(0)

    def shot(name):
        page.screenshot(path=dest / (name + ".png"), animations="disabled")

    def verify(i):
        expect(locate("#identity")).to_contain_text(f"Step {i + 1:02}")
        row = locate("tr[aria-current=true]")
        expect(row).to_have_attribute("data-row", str(i))
        rec = steps[i]
        fields = locate("#detail dd").all_inner_texts()
        for k, (name, digits, unit) in enumerate(
            [
                ("strike", 3, "s"),
                ("toe_off", 3, "s"),
                ("gct_ms", 1, "ms"),
                ("flight_ms", 1, "ms"),
                ("peak_n", 0, "N"),
            ]
        ):
            val = rec[name]
            text = f"{float(val):,.{digits}f}" if val else "—"
            assert fields[k] == (f"{text} {unit}" if val else text), (i, fields, name)
            expect(row.locator("td").nth(k + 2)).to_have_text(text)
        expect(locate(f'#plot g[data-contact="{i}"] rect')).to_have_attribute(
            "fill", "var(--r4-accent)"
        )

    verify(2)
    origin = locate("#plot").bounding_box()
    locate('#plot circle[data-contact="3"]').click()
    verify(3)
    locate('#plot g[data-contact="1"]').click()
    verify(1)
    locate('#plot rect[data-contact="4"]').click()
    verify(4)
    locate("#prev").click()
    verify(3)
    locate("#next").click()
    verify(4)
    page.keyboard.press("ArrowLeft")
    verify(3)
    page.keyboard.press("ArrowRight")
    verify(4)
    locate("#plot").focus()
    initial_range = locate("#range").inner_text()
    page.keyboard.press("Enter")
    expect(locate("#range")).not_to_have_text(initial_range)
    verify(4)
    locate("#showRaw").check()
    assert locate("#plot path").count() >= 4
    locate("#plot").hover()
    expect(locate("#tip")).to_be_visible()
    assert " N" in locate("#tip").inner_text()
    shot("hover")
    assert abs(locate("#plot").bounding_box()["y"] - origin["y"]) < 2
    locate("#all").click()
    expect(locate("#out")).to_be_disabled()
    entire = locate("#range").inner_text()
    locate("#in").click()
    expect(locate("#range")).not_to_have_text(entire)
    locate("#out").click()
    expect(locate("#range")).to_have_text(entire)

    def drag(a, b):
        box = locate("#plot").bounding_box()
        y = box["y"] + 56
        page.mouse.move(box["x"] + box["width"] * a, y)
        page.mouse.down()
        page.mouse.move(box["x"] + box["width"] * b, y, steps=8)
        page.mouse.up()

    drag(0.25, 0.6)
    zoom = locate("#range").inner_text()
    assert zoom != entire
    page.keyboard.down("Shift")
    drag(0.6, 0.8)
    page.keyboard.up("Shift")
    expect(locate("#range")).not_to_have_text(zoom)
    with page.expect_download() as download:
        locate("#save").click()
    svg = download.value.path().read_text(encoding="utf8")
    assert trial in svg and "var(--" not in svg
    ElementTree.fromstring(svg)
    print("Plot, exact step identity, navigation, raw, drag, pan and SVG passed")
    locate("#side").select_option("R")
    for v in ["9", "9999", "22", "1", "9999"]:
        locate("#search").fill(v)
    expect(locate("td.empty")).to_contain_text("No steps")
    locate("#search").fill("2")
    locate("[data-sort=gct_ms]").click()
    indices = sorted(
        (i for i, s in enumerate(steps) if s["side"] == "R" and "2" in f"{i + 1:02}"),
        key=lambda i: float(steps[i]["gct_ms"]),
    )
    assert [
        int(tr.get_attribute("data-row")) for tr in locate("tr[data-row]").all()
    ] == indices
    locate("tr[data-row]").first.locator("button").click()
    verify(indices[0])
    page.keyboard.press("ArrowDown")
    verify(indices[1])
    page.keyboard.press("ArrowUp")
    verify(indices[0])
    page.keyboard.press("Enter")
    page.wait_for_timeout(600)
    verify(indices[0])
    expect(locate("#search")).to_have_value("2")
    expect(locate("#side")).to_have_value("R")
    shot("sorted")
    locate("#search").fill("")
    locate("#side").select_option("")
    locate("[data-sort=number]").click()
    locate("#more").click()
    locate("tr[data-row]").first.locator("button").click()
    verify(50)
    locate("#back").click()
    locate("tr[data-row]").nth(6).locator("button").click()
    verify(6)
    locate("#method").select_option("rules")
    page.wait_for_timeout(500)
    keep = locate("#range").inner_text()
    print("Filtering, sorting, keyboard, paging and prediction method passed")
    locate(".tools #theme").click()
    expect(locate(".r4-mode")).to_have_attribute("data-mode", "dark")
    page.wait_for_timeout(800)
    assert (
        locate("#plot path[fill=none]").last.evaluate("e=>getComputedStyle(e).stroke")
        == "rgb(216, 225, 239)"
    )
    shot("dark")
    verify(6)
    navigate(2, "Force plate analysis")
    expect(locate("[data-testid=stMetricValue]").first).to_have_text(
        f"{float(steps[6]['strike']):.3f} s"
    )
    page.get_by_role("slider").first.press("ArrowRight")
    expect(locate("[data-testid=stMetricValue]").first).to_have_text(
        f"{float(steps[7]['strike']):.3f} s"
    )
    navigate(0, "Overview")
    verify(7)
    expect(locate("#range")).not_to_have_text(keep)
    keep = locate("#range").inner_text()
    navigate(3, "Movement analysis")
    expect(locate(".js-plotly-plot").first).to_be_visible()
    navigate(1, "Trial explorer")
    verify(7)
    expect(locate("#range")).to_have_text(keep)
    expect(locate("#method")).to_have_value("rules")
    print(
        "Theme, time interval and event persistence through Force, Movement and Explorer passed"
    )
    locate(".st-key-quickExport button").click()
    expect(locate("h1")).to_have_text("Export")
    downloads = locate("[data-testid=stDownloadButton] button")
    expect(downloads).to_have_count(4)
    for i, folder in enumerate(
        ["reports/results", "reports/figures", "reports", "data/processed/" + trial]
    ):
        with page.expect_download() as res:
            downloads.nth(i).click()
        name = res.value.suggested_filename.removeprefix(trial + "_")
        assert res.value.path().read_bytes() == (ROOT / folder / name).read_bytes(), (
            name
        )
        print("Exact download", name)
    navigate(9, "Documentation")
    with page.expect_download() as res:
        page.get_by_role("button", name="Download Markdown").click()
    assert res.value.suggested_filename == "METHODS.md", res.value.suggested_filename
    assert (
        res.value.path().read_bytes()
        == (ROOT / "docs/METHODS.md").read_text(encoding="utf-8").encode()
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    dest = ROOT / "outputs/ui-qa/checks"
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 768})
        page.set_default_timeout(10000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        page.goto(f"http://127.0.0.1:{args.port}")
        expect.set_options(timeout=10000)
        try:
            check(page, dest)
            assert not errors, errors
        except Exception:
            page.screenshot(path=dest / "failure.png")
            print("Browser errors", errors)
            raise
        finally:
            browser.close()
    print("Dashboard checks passed, no console errors")


if __name__ == "__main__":
    main()
