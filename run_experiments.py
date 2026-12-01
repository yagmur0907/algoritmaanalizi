
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import json
import pickle
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from data import get_subset, load_and_prepare
from measure import measure

MODELS = {
    "LogisticRegression": lambda seed, nj: LogisticRegression(max_iter=1000, random_state=seed),
    "KNN": lambda seed, nj: KNeighborsClassifier(n_neighbors=5, n_jobs=nj),
    "SVM": lambda seed, nj: SVC(kernel="rbf", random_state=seed),
    "DecisionTree": lambda seed, nj: DecisionTreeClassifier(random_state=seed),
    "RandomForest": lambda seed, nj: RandomForestClassifier(
        n_estimators=100, random_state=seed, n_jobs=nj),
}

PHASE_KEYS = ["time_s", "peak_ram_mb", "peak_rss_mb", "cpu_util",
              "power_w", "energy_j", "energy_cc_j"]
FIELDS = (
    ["dataset", "model", "fraction", "n_train", "seed", "n_features", "n_jobs",
     "accuracy", "precision", "recall", "f1", "roc_auc", "model_size_kb"]
    + [f"fit_{k}" for k in PHASE_KEYS] + [f"pred_{k}" for k in PHASE_KEYS]
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["adult", "synthetic"], default="adult")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--fractions", nargs="+", type=float, default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--repeats", type=int, default=5, help="föy: en az 5")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="1 = tüm modeller tek çekirdek (en adil). -1 = tüm çekirdekler")
    p.add_argument("--cpu-tdp", type=float, default=65.0,
                   help="CPU TDP/PL1 (W). Enerji tahmini için. CPU modeline göre ayarla")
    p.add_argument("--idle-w", type=float, default=5.0, help="CPU boşta gücü (W)")
    p.add_argument("--codecarbon", action="store_true",
                   help="CodeCarbon çapraz kontrolü de kaydet (yavaşlatır)")
    p.add_argument("--out", default="results/results.csv")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--quick", action="store_true",
                   help="fractions=0.1,0.25 ve repeats=2 (sadece deneme)")
    p.add_argument("--pin-cpu", type=int, default=None, metavar="ID",
                   help="Süreci tek bir mantıksal CPU'ya sabitle ve yüksek öncelik ver. "
                        "Hibrit Intel (P+E çekirdek) işlemcilerde ölçüm gürültüsünü azaltır. "
                        "i7-13620H için P-çekirdekler 0-11'dir, örn. --pin-cpu 2. "
                        "Sadece --n-jobs 1 ile kullan.")
    return p.parse_args()


def _cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def _gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "yok/okunamadı"
    except Exception:  # noqa: BLE001
        return "yok/okunamadı"


def pin_process(cpu_id: int):
    """Süreci tek bir mantıksal CPU'ya sabitler ve önceliğini yükseltir."""
    proc = psutil.Process()
    try:
        proc.cpu_affinity([cpu_id])
        print(f"  Süreç CPU {cpu_id}'e sabitlendi.")
    except Exception as exc:  # noqa: BLE001
        print(f"[uyarı] CPU sabitleme başarısız: {exc}")
    try:
        proc.nice(psutil.HIGH_PRIORITY_CLASS if platform.system() == "Windows" else -5)
        print("  Süreç önceliği yükseltildi.")
    except Exception as exc:  # noqa: BLE001
        print(f"[uyarı] Öncelik yükseltilemedi: {exc}")


def write_system_info(path: Path, args, data_info: dict):
    versions = {}
    for pkg in ["scikit-learn", "numpy", "pandas", "scipy", "psutil",
                "codecarbon", "threadpoolctl", "matplotlib"]:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "kurulu değil"
    info = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu": _cpu_name(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "gpu": _gpu_name(),
        "gpu_used_in_experiments": False,
        "library_versions": versions,
        "energy_method": "E = P_avg x T; P = idle + (TDP-idle) x cpu_util + RAM (tahmin)",
        "cpu_tdp_w_assumed": args.cpu_tdp,
        "idle_w_assumed": args.idle_w,
        "n_jobs": args.n_jobs,
        "pin_cpu": args.pin_cpu,
        "dataset": data_info,
    }
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def warm_up(prep, models, n_jobs):
    """İlk çağrı yüklerinin (import, önbellek) ölçüme karışmaması için."""
    Xw, yw = prep.X_train[:500], prep.y_train[:500]
    for name in models:
        m = MODELS[name](0, n_jobs).fit(Xw, yw)
        m.predict(prep.X_test[:200])


def run_one(name, frac, seed, Xs, ys, prep, args, dataset_name):
    model = MODELS[name](seed, args.n_jobs)
    kw = dict(cpu_tdp_w=args.cpu_tdp, idle_w=args.idle_w, use_codecarbon=args.codecarbon)

    _, fit_m = measure(lambda: model.fit(Xs, ys), **kw)
    y_pred, pred_m = measure(lambda: model.predict(prep.X_test), **kw)


    try:
        auc = roc_auc_score(prep.y_test, _scores(model, prep.X_test))
    except Exception:  # noqa: BLE001
        auc = float("nan")
    row = {
        "dataset": dataset_name, "model": name, "fraction": round(float(frac), 4),
        "n_train": int(len(ys)), "seed": seed, "n_features": int(Xs.shape[1]),
        "n_jobs": args.n_jobs,
        "accuracy": accuracy_score(prep.y_test, y_pred),
        "precision": precision_score(prep.y_test, y_pred, zero_division=0),
        "recall": recall_score(prep.y_test, y_pred, zero_division=0),
        "f1": f1_score(prep.y_test, y_pred, zero_division=0),
        "roc_auc": auc,
        "model_size_kb": len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1024,
    }
    row.update({f"fit_{k}": v for k, v in fit_m.items()})
    row.update({f"pred_{k}": v for k, v in pred_m.items()})
    return row


def main():
    args = parse_args()
    fractions, repeats = args.fractions, args.repeats
    if args.quick:
        fractions, repeats = [0.1, 0.25], 2

    print(f"CPU: {_cpu_name()} | TDP varsayımı: {args.cpu_tdp} W | n_jobs: {args.n_jobs}")
    if args.pin_cpu is not None:
        if args.n_jobs == 1:
            pin_process(args.pin_cpu)
        else:
            print("[uyarı] --pin-cpu sadece --n-jobs 1 ile anlamlı, yok sayıldı.")
            args.pin_cpu = None
    print("Veri yükleniyor/ön işleniyor (ilk seferde OpenML'den indirir)...")
    prep = load_and_prepare(args.data)
    print(f"  {prep.info['name']}: train={prep.info['n_train']}, test={prep.info['n_test']}, "
          f"özellik={prep.info['n_features_raw']} -> {prep.info['n_features_encoded']} (one-hot)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        if args.resume:
            old = pd.read_csv(out)
            done = set(zip(old["model"], old["fraction"].round(4), old["seed"]))
            print(f"  --resume: {len(done)} koşum zaten var, atlanacak.")
        else:
            bak = out.with_name(f"{out.stem}.bak-{dt.datetime.now():%Y%m%d-%H%M%S}{out.suffix}")
            shutil.move(out, bak)
            print(f"  Eski sonuç dosyası yedeklendi: {bak}")
    if not out.exists():
        with open(out, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()
    write_system_info(out.parent / "system_info.json", args, prep.info)

    limit = args.n_jobs if args.n_jobs > 0 else None
    ctx = threadpool_limits(limits=limit) if limit else contextlib.nullcontext()
    total = len(fractions) * len(args.models) * repeats
    count = 0
    t_start = time.time()
    try:
        with ctx:
            warm_up(prep, args.models, args.n_jobs)
            for frac in fractions:
                for name in args.models:
                    for seed in range(repeats):
                        count += 1
                        if (name, round(float(frac), 4), seed) in done:
                            continue
                        Xs, ys = get_subset(prep, frac, seed)
                        row = run_one(name, frac, seed, Xs, ys, prep, args,
                                      prep.info["name"])
                        with open(out, "a", newline="", encoding="utf-8") as fh:
                            csv.DictWriter(fh, fieldnames=FIELDS).writerow(row)
                        print(f"[{count}/{total}] frac={frac:<4} {name:<18} seed={seed} "
                              f"F1={row['f1']:.3f} fit={row['fit_time_s']:.2f}s "
                              f"pred={row['pred_time_s']:.2f}s "
                              f"E_fit={row['fit_energy_j']:.1f}J "
                              f"(geçen {time.time() - t_start:.0f}s)", flush=True)
    except KeyboardInterrupt:
        print("\nDurduruldu. Kalan koşumlar için: python run_experiments.py --resume")
        return
    print(f"\nBitti. Sonuçlar: {out}\nGrafikler için: python plots.py --results {out}")


if __name__ == "__main__":
    main()