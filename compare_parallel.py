
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from measure import RAM_W_PER_GB  # noqa: E402

CASES = [("KNN", "pred", "KNN\npredict"),
         ("RandomForest", "fit", "RF\nfit"),
         ("RandomForest", "pred", "RF\npredict")]


def energy(df: pd.DataFrame, phase: str, tdp: float, idle: float) -> pd.Series:
    util = df[f"{phase}_cpu_util"]
    ram_gb = df[f"{phase}_peak_rss_mb"] / 1024
    power = idle + (tdp - idle) * util + RAM_W_PER_GB * ram_gb
    return power * df[f"{phase}_time_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default="results/results_pinned.csv")
    ap.add_argument("--parallel", default="results/results_parallel.csv")
    ap.add_argument("--idle-w", type=float, default=5.0)
    ap.add_argument("--tdp-sensitivity", type=float, nargs="+", default=[45.0, 65.0, 115.0])
    args = ap.parse_args()

    ser, par = pd.read_csv(args.serial), pd.read_csv(args.parallel)
    outdir = Path(args.parallel).parent
    nmax = par["fraction"].max()
    n_train = int(par.loc[par["fraction"] == nmax, "n_train"].iloc[0])

    rows, stats = [], {}
    for model, phase, label in CASES:
        s = ser[(ser["model"] == model) & (ser["fraction"] == nmax)]
        p = par[(par["model"] == model) & (par["fraction"] == nmax)]
        r = {"case": label.replace("\n", " "), "n_train": n_train}
        for name, d in (("serial", s), ("parallel", p)):
            for m in ("time_s", "power_w", "energy_j"):
                col = d[f"{phase}_{m}"]
                r[f"{name}_{m}_mean"], r[f"{name}_{m}_std"] = col.mean(), col.std(ddof=1)
                r[f"{name}_{m}_median"] = col.median()
        r["speedup_x (median)"] = r["serial_time_s_median"] / r["parallel_time_s_median"]
        r["energy_ratio_par/ser (median)"] = (r["parallel_energy_j_median"]
                                              / r["serial_energy_j_median"])
        for tdp in args.tdp_sensitivity:
            es = energy(s, phase, tdp, args.idle_w).median()
            ep = energy(p, phase, tdp, args.idle_w).median()
            r[f"energy_ratio_at_TDP{tdp:g}W"] = ep / es
        rows.append(r)
        stats[label] = r

    tab = pd.DataFrame(rows)
    tab.to_csv(outdir / "parallel_vs_serial.csv", index=False, float_format="%.4g",
               encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    panels = [("time_s", "Time (s)", True), ("power_w", "Estimated avg. power (W)", False),
              ("energy_j", "Estimated energy (J)", True)]
    x = np.arange(len(CASES))
    for ax, (m, ylabel, logy) in zip(axes, panels):
        for k, (name, color, dx) in enumerate([("serial", "tab:blue", -0.2),
                                               ("parallel", "tab:orange", 0.2)]):
            means = [stats[c[2]][f"{name}_{m}_mean"] for c in CASES]
            stds = [stats[c[2]][f"{name}_{m}_std"] for c in CASES]
            ax.bar(x + dx, means, 0.38, yerr=stds, capsize=3, color=color,
                   label="1 core (pinned)" if name == "serial" else "all cores (n_jobs=-1)")
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in CASES])
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.grid(True, axis="y", which="both", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"Serial vs. parallel execution (n_train = {n_train})", fontsize=10)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    figdir = outdir / "figures"
    figdir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"parallel_vs_serial.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    show = ["case", "serial_time_s_median", "parallel_time_s_median", "speedup_x (median)",
            "serial_power_w_median", "parallel_power_w_median",
            "serial_energy_j_median", "parallel_energy_j_median",
            "energy_ratio_par/ser (median)"] + [c for c in tab.columns
                                                if c.startswith("energy_ratio_at_TDP")]
    print(tab[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nTablo: {outdir / 'parallel_vs_serial.csv'}\nGrafik: {figdir / 'parallel_vs_serial.png'}")


if __name__ == "__main__":
    main()