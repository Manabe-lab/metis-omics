#!/usr/bin/env python3
"""Retake the screenshots for the Getting Started page (pages/getting_started.py).

Drives a running metis in a browser and runs DESeq2 etc → Volcano plot → GSEApy with the
demo data (data/demo/airway_counts.tsv), saving static/getting_started/*.png.

    python scripts/getting_started_screens.py [--url http://localhost:8501] [--out static/getting_started]
                                              [--chrome /usr/bin/google-chrome]

Requires playwright (pip install playwright; a separate venv is fine) and the MSigDB gene sets
(download them once on the Gene set DB Manager page). DESeq2 and GSEA are actually computed,
so it takes a few minutes.
"""
import argparse
import pathlib
import tempfile
import time
import zipfile

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo" / "airway_counts.tsv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--out", default=str(ROOT / "static" / "getting_started"))
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="metis_gs_"))

    with sync_playwright() as p:
        br = p.chromium.launch(executable_path=a.chrome, headless=True,
                               args=["--ignore-certificate-errors"])  # so that components load with a self-signed certificate too
        ctx = br.new_context(viewport={"width": 1400, "height": 900}, ignore_https_errors=True,
                             locale="en-US", accept_downloads=True)
        pg = ctx.new_page()
        main_area = pg.locator('[data-testid="stMain"]')

        def wait(sec):
            pg.wait_for_timeout(int(sec * 1000))

        def goto_app(name):
            # open from the sidebar search so that the session is kept
            box = pg.get_by_placeholder("e.g. DESeq2, GSEA, peak...")
            box.fill(name)
            box.press("Enter")
            wait(3)
            pg.locator('[data-testid="stSidebar"] [data-testid="stPageLink"]').filter(has_text=name).first.click()
            wait(6)

        def shot(name, anchor=None, block="start"):
            if anchor is not None:
                anchor.first.evaluate("(e, b) => e.scrollIntoView({block: b})", block)
                wait(1.5)
            pg.screenshot(path=str(out / f"{name}.png"))
            print("saved", name, flush=True)

        pg.goto(a.url)
        wait(6)
        shot("01_home")

        # ── DESeq2 etc ──
        goto_app("DESeq2 etc")
        main_area.locator("input[type=file]").first.set_input_files(str(DEMO))
        pg.get_by_text("Set groups:").wait_for(timeout=120000)
        wait(3)
        shot("02_de_upload", main_area.get_by_text("Input: raw count data"))
        pg.get_by_role("button", name="Submit", exact=True).click()
        wait(5)
        shot("03_de_groups", main_area.get_by_text("Setting batch?"))
        pg.get_by_role("button", name="Run Analysis").click()
        dl = pg.get_by_role("button", name="Download Results")
        dl.wait_for(timeout=900000)
        wait(3)
        shot("04_de_result", dl, block="end")
        with pg.expect_download() as d:
            dl.click()
        d.value.save_as(str(tmp / "de.zip"))
        zipfile.ZipFile(tmp / "de.zip").extractall(tmp / "de")

        # ── Volcano plot (the DESeq2 etc result is carried over) ──
        goto_app("Volcano plot")
        pg.get_by_text("Select adjusted P-value column").wait_for(timeout=60000)
        main_area.locator('[data-testid="stSelectbox"]').first.click()
        wait(1)
        pg.get_by_role("option", name="dex_vs_untrt.adj.pvalue").click()
        wait(4)
        pg.get_by_role("button", name="Make plot").click()
        pg.get_by_role("button", name="Download plots").wait_for(timeout=300000)
        wait(4)
        shot("05_volcano", main_area.get_by_text("Number of genes to label"))

        # ── GSEApy (load the downloaded result table) ──
        goto_app("GSEApy")
        main_area.locator("input[type=file]").first.set_input_files(str(tmp / "de" / "DESeq2_res.tsv"))
        pg.get_by_text("Ranking metric:").wait_for(timeout=60000)
        wait(3)
        main_area.locator("label").filter(has_text="human").first.click()
        wait(6)
        shot("06_gsea_input", main_area.get_by_text("Upload rnk file"))
        pg.get_by_role("button", name="Run prerank GSEA test").click()
        pg.get_by_text("Upregulated gene sets").wait_for(timeout=900000)
        t0 = time.time()
        while time.time() - t0 < 120 and main_area.locator("img").count() < 1:
            wait(2)
        wait(6)
        shot("07_gsea_result", main_area.get_by_text("Upregulated gene sets"))
        br.close()


if __name__ == "__main__":
    main()
