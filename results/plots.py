
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

MODEL_ORDER = ["LogisticRegression", "KNN", "SVM", "DecisionTree", "RandomForest"]
MARKERS = ["o", "s", "^", "D", "v"]

LINE_PLOTS = [  # (kolon, y etiketi, dosya adı, log y?)
    ("fit_time_s", "Training time (s)", "fit_time", True),
    ("pred_time_s", "Inference time (s)", "pred_time", True),
    ("fit_peak_ram_mb", "Peak RAM increase, training (MB)", "fit_ram", True),
    ("pred_peak_ram_mb", "Peak RAM increase, inference (MB)", "pred_ram", True),
    ("fit_energy_j", "Estimated training energy (J)", "fit_energy", True),
    ("pred_energy_j", "Estimated inference energy (J)", "pred_energy", True),
    ("f1", "F1-score", "f1", False),
    ("accuracy", "Accuracy", "accuracy", False),
]


def save(fig, outdir: Path, stem: str):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def models_in(df):
    return [m for m in MODEL_ORDER if m in set(df["model"])] + \
           [m for m in sorted(set(df["model"])) if m not in MODEL_ORDER]


def line_plot(mean, std, models, col, ylabel, stem, logy, figdir):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, m in enumerate(models):
        mm, ss = mean.loc[m], std.loc[m]
        ax.errorbar(mm["n_train"], mm[col], yerr=ss[col].fillna(0),
                    marker=MARKERS[i % len(MARKERS)], capsize=3, label=m)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ticks = sorted(mean["n_train"].unique())  # x ekseninde gerçek veri boyutlarını göster
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t)}" for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training set size (n)")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, figdir, stem)


def tradeoff_plot(mean, std, models, figdir):
    fmax = mean.index.get_level_values("fraction").max()
    sub, sd = mean.xs(fmax, level="fraction"), std.xs(fmax, level="fraction").fillna(0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (col, label) in zip(axes, [("fit_energy_j", "Training energy (J)"),
                                       ("pred_energy_j", "Inference energy (J)")]):
        for i, m in enumerate(models):
            ax.errorbar(sub.loc[m, col], sub.loc[m, "f1"], xerr=sd.loc[m, col],
                        yerr=sd.loc[m, "f1"], fmt=MARKERS[i % len(MARKERS)],
                        capsize=3, label=m)
            ax.annotate(m, (sub.loc[m, col], sub.loc[m, "f1"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel(label + f"  (n_train = {int(sub['n_train'].iloc[0])})")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("F1-score")
    save(fig, figdir, "tradeoff_f1_vs_energy")


def summary_table(df, models, outpath):
    cols = ["f1", "fit_time_s", "pred_time_s", "fit_peak_ram_mb",
            "fit_energy_j", "pred_energy_j", "model_size_kb"]
    rows = []
    for (m, f), g in df.groupby(["model", "fraction"]):
        r = {"model": m, "fraction": f, "n_train": int(g["n_train"].iloc[0]), "runs": len(g)}
        for c in cols:
            r[c] = f"{g[c].mean():.4g} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.2g}"
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab["m_idx"] = tab["model"].map({m: i for i, m in enumerate(models)})
    tab = tab.sort_values(["fraction", "m_idx"]).drop(columns="m_idx")
    tab.to_csv(outpath, index=False, encoding="utf-8")
    return tab


def scaling_exponents(mean, models, outpath):
    cols = ["fit_time_s", "pred_time_s", "fit_peak_ram_mb", "fit_energy_j",
            "pred_energy_j", "model_size_kb"]
    rows = []
    for m in models:
        mm = mean.loc[m]
        r = {"model": m}
        for c in cols:
            ok = (mm[c] > 0) & (mm["n_train"] > 0)
            r[c] = (np.polyfit(np.log(mm.loc[ok, "n_train"]), np.log(mm.loc[ok, c]), 1)[0]
                    if ok.sum() >= 2 else np.nan)
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(outpath, index=False, float_format="%.3f", encoding="utf-8")
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    args = ap.parse_args()

    path = Path(args.results)
    df = pd.read_csv(path)
    outdir, figdir = path.parent, path.parent / "figures"
    models = models_in(df)

    g = df.groupby(["model", "fraction"])
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True, ddof=1)

    for col, ylabel, stem, logy in LINE_PLOTS:
        line_plot(mean, std, models, col, ylabel, stem, logy, figdir)
    tradeoff_plot(mean, std, models, figdir)

    tab = summary_table(df, models, outdir / "summary_table.csv")
    exp = scaling_exponents(mean, models, outdir / "scaling_exponents.csv")

    print(f"Grafikler: {figdir}")
    print("\nÖlçeklenme üsleri (maliyet ~ n^k, log-log eğim):")
    print(exp.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nEn büyük veri boyutunda özet:")
    print(tab[tab["fraction"] == tab["fraction"].max()].to_string(index=False))


if __name__ == "__main__":
    main()