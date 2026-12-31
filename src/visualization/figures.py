"""Print-ready study graphics. All values come from saved observations."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

COLORS = {"position": "#B35E29", "rules": "#485996", "network": "#00766B"}
INK = "#183146"
GOLD = "#B35E29"


def save(fig, folder, stem):
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{stem}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def example(events, processed, folder):
    # Keep the outlier in the plot and every analysis.
    row = events.loc[events.gct_error_ms.abs().idxmax()]
    signals = processed / row.trial
    start, end = row.ref_strike - 0.3, row.pred_toe_off + 0.25
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 3.35), layout="constrained"
    )
    force = pd.read_csv(signals / "force.csv")
    motion = pd.read_csv(signals / "movement.csv")
    top.plot(force.time, force.force_n, color=INK, lw=1.4)
    top.axhline(20, color=GOLD, ls="--", lw=1, label="20 N reference")
    top.set(
        ylabel="Force (N)",
        title=f"{row.trial}    /    Largest absolute network duration error",
    )
    top.legend(loc="upper right", frameon=False)
    for kind, color in (("reference", INK), ("network", COLORS["network"])):
        ax = top if kind == "reference" else bottom
        ax.fill_between(
            motion.time,
            0,
            1,
            where=motion[kind].astype(bool),
            color=color,
            alpha=0.1,
            transform=ax.get_xaxis_transform(),
            step="post",
        )
    bottom.plot(
        motion.time,
        motion.probability,
        color=COLORS["network"],
        lw=1.5,
        label="Network",
    )
    bottom.axhline(0.5, color=GOLD, ls="--", lw=1)
    bottom.set(
        xlim=(start, end),
        xlabel="Trial time (s)",
        ylabel="Probability",
        yticks=[0, 0.5, 1],
    )
    save(fig, folder, "failure")


def performance(tables, folder):
    people = tables["participants"]
    sample = (
        tables["experiments"].query("experiment=='sampling'").sort_values("rate_hz")
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for k, (method, color) in enumerate(COLORS.items()):
        sub = people[people.method == method].sort_values("participant")
        left.scatter(
            np.arange(len(sub)) + (k - 1) * 0.19,
            sub.gct_mae_ms,
            color=color,
            s=30,
            label=method.title(),
        )
        rates = sample[sample.method == method]
        right.plot(
            rates.rate_hz,
            rates.gct_mae_ms,
            marker="o",
            color=color,
            lw=1.5,
            ms=5,
            label=method.title(),
        )
    left.set(
        title="A   Held-out runners",
        xticks=np.arange(len(sub)),
        xticklabels=[f"{v:03}" for v in sub.participant],
        xlabel="Runner ID",
        ylabel="Contact time MAE (ms)",
        ylim=(0, None),
    )
    right.set(
        title="B   Sampling experiment",
        xticks=sorted(sample.rate_hz.unique()),
        xlabel="Marker rate (Hz)",
        ylabel="Contact time MAE (ms)",
        ylim=(0, None),
    )
    left.legend(frameon=False, loc="upper left")
    save(fig, folder, "comparison")


def agreement(events, folder):
    paired = events.dropna(subset=["gct_error_ms"])
    mean = (paired.ref_gct_ms + paired.pred_gct_ms) / 2
    dif = paired.gct_error_ms
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for speed, group in paired.groupby("speed"):
        color = {2.5: GOLD, 3.5: COLORS["network"], 4.5: COLORS["rules"]}[speed]
        a.scatter(
            group.ref_gct_ms,
            group.pred_gct_ms,
            s=8,
            alpha=0.45,
            color=color,
            label=f"{speed} m/s",
            rasterized=True,
        )
        b.scatter(
            mean.loc[group.index],
            group.gct_error_ms,
            s=8,
            color=color,
            alpha=0.45,
            rasterized=True,
        )
    lo, hi = paired.ref_gct_ms.min() - 10, paired.ref_gct_ms.max() + 10
    a.plot([lo, hi], [lo, hi], color=INK, lw=1)
    a.legend(loc="upper left", frameon=False, markerscale=1.7)
    a.set(
        title="A   Paired durations",
        xlabel="Force contact time (ms)",
        ylabel="Network contact time (ms)",
    )
    for sd in (-1.96, 0, 1.96):
        b.axhline(dif.mean() + sd * dif.std(), ls="--" if sd else "-", lw=1, color=INK)
    b.set(
        title="B   Bland–Altman plot",
        xlabel="Pair average (ms)",
        ylabel="Network minus force (ms)",
    )
    save(fig, folder, "agreement")


def training(tables, folder):
    h = tables["history"]
    speed = tables["speeds"]
    fig, (a, b) = plt.subplots(1, 2, layout="constrained", figsize=(9, 3.25))
    for name, col, color in (
        ("Training", "loss", INK),
        ("Validation", "val_loss", COLORS["network"]),
    ):
        a.plot(h.epoch, h[col], label=name, color=color, marker="o", ms=4)
    a.axvline(
        h.loc[h.val_loss.idxmin(), "epoch"], ls="--", lw=1, color=GOLD, label="Restored"
    )
    a.set(title="A   Learning curves", xlabel="Epoch", ylabel="Binary cross-entropy")
    a.xaxis.set_major_locator(MaxNLocator(integer=True))
    a.legend(frameon=False, fontsize=8)
    for k, (method, color) in enumerate(COLORS.items()):
        s = speed[speed.method == method].sort_values("speed")
        b.bar(
            np.arange(len(s)) + (k - 1) * 0.23,
            s.gct_mae_ms,
            width=0.22,
            color=color,
            label=method.title(),
        )
    b.set(
        title="B   Contact time by speed",
        xticks=np.arange(len(s)),
        xticklabels=s.speed,
        xlabel="Treadmill speed (m/s)",
        ylabel="MAE (ms)",
        ylim=(0, speed.gct_mae_ms.max() * 1.25),
    )
    b.legend(
        ncols=3,
        loc="upper center",
        frameon=False,
        fontsize=8,
        handlelength=1,
        columnspacing=1,
    )
    save(fig, folder, "training")


def figures(tables, processed: Path, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#DBE4E8",
        "axes.axisbelow": True,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        performance(tables, folder)
        network = tables["events"].query("method=='network'")
        example(network, processed, folder)
        agreement(network, folder)
        training(tables, folder)
