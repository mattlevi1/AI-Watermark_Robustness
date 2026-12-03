"""Detection rate against attack strength."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {
    "greenlist": {"label": "Green-list", "color": "#257de0", "marker": "o"},
    "synthid": {"label": "SynthID-Text", "color": "#f47230", "marker": "s"},
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read_metrics(run_dir):
    with open(run_dir / "results" / "metrics.csv", newline="") as f:
        return list(csv.DictReader(f))


def plot_schemes(cfg, rows, schemes, path):
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    synonym_x = [0.0] + [100 * r for r in cfg.synonym_rates]
    bt_x = max(synonym_x) + 18  # separate slot: back-translation has no strength setting

    for k, scheme in enumerate(schemes):
        style = STYLE[scheme]
        mine = [r for r in rows if r["scheme"] == scheme]
        if not mine:
            continue
        line = [r for r in mine if r["attack"] == "none" or r["attack"].startswith("synonym")]
        bt = [r for r in mine if r["attack"] == "backtranslation"]
        shift = (k - (len(schemes) - 1) / 2) * 1.4  # keeps overlapping points readable
        for group, xs, linestyle in (
            (line, [100 * float(r["achieved_strength"]) + shift for r in line], "-"),
            (bt, [bt_x + shift] * len(bt), "none"),
        ):
            if not group:
                continue
            y = [float(r["tpr"]) for r in group]
            err = [[v - float(r["tpr_ci_low"]) for v, r in zip(y, group)],
                   [float(r["tpr_ci_high"]) - v for v, r in zip(y, group)]]
            err = [[max(0.0, e) for e in side] for side in err]
            ax.errorbar(xs, y, yerr=err, color=style["color"], marker=style["marker"],
                        linestyle=linestyle, linewidth=2, markersize=7, capsize=3,
                        elinewidth=1, label=style["label"] if linestyle == "-" else None)
            if len(schemes) == 1:
                for x, v in zip(xs, y):
                    ax.annotate(f"{v:.2f}", (x, v), xytext=(7, 6), textcoords="offset points",
                                fontsize=8, color=INK)

    measured = [r for r in rows if r["scheme"] == schemes[0] and r["attack"].startswith("synonym")]
    ticks = [0.0] + [100 * float(r["achieved_strength"]) for r in measured]
    labels = ["no attack"] + [
        f"{100 * float(r['achieved_strength']):.0f}%\n(asked {100 * float(r['requested_strength']):.0f}%)"
        for r in measured
    ]
    ax.set_xticks(ticks + [bt_x], labels + ["back-\ntranslation"])
    ax.axvline(bt_x - 9, color=GRID, linewidth=1)
    ax.axhline(cfg.target_fpr, color=MUTED, linewidth=1, linestyle=":")
    ax.annotate(f"{cfg.target_fpr:.0%} false-positive rate", (0, cfg.target_fpr), xytext=(0, 4),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlim(-6, bt_x + 9)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Words replaced by a WordNet synonym", color=INK)
    ax.set_ylabel(f"True-positive rate at {cfg.target_fpr:.0%} FPR", color=INK)
    names = " vs. ".join(STYLE[s]["label"] for s in schemes)
    n = rows[0]["n"]
    ax.set_title(f"{names}: detection under editing\n{cfg.model}, {cfg.gen_tokens} tokens, "
                 f"n={n}, 95% intervals", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    if len(schemes) > 1:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.08))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"plot: wrote {path}")


def make_plots(cfg, run_dir):
    rows = read_metrics(run_dir)
    schemes = [s for s in STYLE if any(r["scheme"] == s for r in rows)]
    results = run_dir / "results"
    if "greenlist" in schemes:
        plot_schemes(cfg, rows, ["greenlist"], results / "greenlist_detection_vs_strength.png")
    if len(schemes) > 1:
        plot_schemes(cfg, rows, schemes, results / "both_detection_vs_strength.png")
