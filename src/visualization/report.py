"""Render a manuscript for the specified study and its generated tables and figures."""

import json
from pathlib import Path

import markdown
import pandas as pd
from playwright.sync_api import Error, sync_playwright

from src.evaluation.metrics import bootstrap
from src.visualization.figures import figures


def format_table(frame, columns):
    def row(values):
        return "| " + " | ".join(values) + " |"

    lines = [row(columns.values()), row(["---"] * len(columns))]
    for _, record in frame.iterrows():
        cells = []
        for key in columns:
            x = record[key]
            if key == "method":
                cells.append(x.title())
            elif key in ("matched", "missed", "false", "rate_hz", "participant"):
                cells.append(str(int(x)))
            elif key in ("f1", "frame_f1", "gct_r"):
                cells.append(f"{x:.4f}")
            elif isinstance(x, str):
                cells.append(x)
            else:
                cells.append(f"{x:.2f}")
        lines.append(row(cells))
    return "\n".join(lines)


def manuscript(tables, run):
    s = tables["summary"]
    intervals = tables["intervals"].query("metric=='gct_mae_ms'")
    exp = tables["experiments"].query("method=='network'")
    people = tables["participants"].pivot(
        index="participant", columns="method", values="gct_mae_ms"
    )
    paired = bootstrap(
        people.network - people.rules, n=run["bootstrap_replicates"], seed=run["seed"]
    )

    def section(name):
        return exp[exp.experiment == name].sort_values("rate_hz", kind="stable")

    metrics = {
        "gct_mae_ms": "GCT MAE",
        "strike_mae_ms": "Strike MAE",
        "toe_off_mae_ms": "Off MAE",
    }
    counts = {
        "matched": "Matched",
        "missed": "Missed",
        "false": "Extra",
        "f1": "Event F1",
    }
    summary = format_table(s, {"method": "Method", **counts, **metrics})
    error = format_table(
        s,
        {
            "method": "Method",
            "gct_bias_ms": "Bias",
            "gct_rmse_ms": "RMSE",
            "gct_r": "Pearson r",
            "gct_loa_low_ms": "Lower",
            "gct_loa_high_ms": "Upper",
            "frame_f1": "Frame F1",
            "cadence_mae": "Cadence MAE",
        },
    )
    ci = format_table(
        intervals,
        {
            "method": "Method",
            "estimate": "Runner mean MAE",
            "low": "2.5th percentile",
            "high": "97.5th percentile",
        },
    )
    net = s.set_index("method").loc["network"]
    replacements = {
        "comparison": summary,
        "error": error,
        "ci": ci,
        "n": str(int(net.matched + net.missed)),
        "contacts": f"{tables['trials'].contacts.sum():,}",
        "network_mae": f"{net.gct_mae_ms:.2f}",
        "missed": str(int(net.missed)),
        "paired": f"{paired['estimate']:.2f} ms (95% interval {paired['low']:.2f} to {paired['high']:.2f} ms)",
        "sampling": format_table(
            section("sampling"), {"rate_hz": "Hz", **counts, **metrics}
        ),
        "ablation": format_table(
            section("ablation"),
            {
                "condition": "Model inputs",
                "missed": "Misses",
                "f1": "Event F1",
                **metrics,
            },
        ),
        "sensitivity": format_table(
            section("sensitivity"),
            {"condition": "Change", "missed": "Misses", "false": "Extra", **metrics},
        ),
        "people": format_table(
            people.reset_index(),
            {
                "participant": "ID",
                "position": "Position",
                "rules": "Rules",
                "network": "Network",
            },
        ),
        "epoch": str(run["best_epoch"]),
        "loss": f"{tables['history'].val_loss.min():.5f}",
    }
    text = Path("docs/manuscript.md.in").read_text(encoding="utf-8")
    for k, v in replacements.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def print_pdf(md, folder):
    rendered = markdown.markdown(md, extensions=["tables", "fenced_code"])
    css = Path("docs/print.css").read_text(encoding="utf-8")
    html = f'<html lang="en"><head><meta charset="utf-8"><base href="{folder.resolve().as_uri()}/"><title>StrideLab | Force-referenced running events</title><style>{css}</style></head><body>{rendered}</body></html>'
    with sync_playwright() as p:
        for channel in ("chrome", "msedge", None):
            try:
                browser = p.chromium.launch(channel=channel, headless=True)
                break
            except Error:
                if channel is None:
                    raise
        page = browser.new_page()
        # Open a local file so that local images load without granting network access.
        preview = Path("outputs/report-preview.html").resolve()
        preview.parent.mkdir(parents=True, exist_ok=True)
        preview.write_text(html, encoding="utf-8")
        page.goto(preview.as_uri())
        if not page.evaluate(
            "Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)"
        ):
            raise ValueError("Missing report figure")
        page.pdf(
            path=folder / "REPORT.pdf", print_background=True, prefer_css_page_size=True
        )
        browser.close()


def generate(config):
    results = Path(config["paths"]["results"])
    folder = results.parent
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    if run["config"] != config or config != json.loads(
        Path("configs/study.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Narrative describes only the published study configuration")
    tables = {
        k: pd.read_csv(results / (k + ".csv"))
        for k in (
            "events",
            "summary",
            "participants",
            "intervals",
            "experiments",
            "speeds",
            "trials",
            "history",
        )
    }
    figures(tables, Path(config["paths"]["processed"]), folder / "figures")
    md = manuscript(tables, run)
    (folder / "REPORT.md").write_text(md, encoding="utf-8")
    print_pdf(md, folder)
    print("Wrote report and figures in", folder)
