"""
compare.py — Agrégation des résultats des 4 pipelines et génération des graphiques.

Lit results/<pipeline_id>.json (+ _logits.npz) produits par les 4 notebooks et écrit :
  - figures/*.png        : graphiques de comparaison (barres d'erreur = écart-type)
  - results/summary_*.csv : tableaux récapitulatifs (moyenne, écart-type, min, max, CV)
Utilisé par notebooks/05_Comparaison_Resultats.ipynb et par report/build_report.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd

PIPELINES = ["cpu1_onnx_openvino", "cpu2_torch_compile", "gpu1_onnx_tensorrt", "gpu2_torch_compile"]
SHORT = {
    "cpu1_onnx_openvino": "CPU1 · ONNX→OpenVINO",
    "cpu2_torch_compile": "CPU2 · torch.compile",
    "gpu1_onnx_tensorrt": "GPU1 · ONNX→TensorRT",
    "gpu2_torch_compile": "GPU2 · torch.compile",
}
# Palette catégorielle validée (ordre fixe, une couleur par pipeline) ; gris = références eager
COLOR = {"cpu1_onnx_openvino": "#257de0", "cpu2_torch_compile": "#f47230",
         "gpu1_onnx_tensorrt": "#00b894", "gpu2_torch_compile": "#f2a600"}
REF_COLOR = "#8c8c8c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
VARIANT_LABEL = {
    "pytorch_eager_fp32": "PyTorch eager FP32 (réf.)",
    "openvino_fp32": "ONNX→OpenVINO FP32",
    "torchscript_fp32": "TorchScript FP32",
    "torch_compile_inductor_fp32": "torch.compile FP32",
    "torch_compile_inductor_fp16": "torch.compile FP16",
    "tensorrt_fp32": "ONNX→TensorRT FP32",
    "tensorrt_fp16": "ONNX→TensorRT FP16",
}

VARIANT_SHORT = {
    "pytorch_eager_fp32": "eager\n(réf.)", "openvino_fp32": "OpenVINO\nFP32",
    "torchscript_fp32": "TorchScript\nFP32", "torch_compile_inductor_fp32": "compile\nFP32",
    "torch_compile_inductor_fp16": "compile\nFP16", "tensorrt_fp32": "TensorRT\nFP32",
    "tensorrt_fp16": "TensorRT\nFP16",
}


def vlabel(pid, vname):
    """Étiquette d'axe compacte : 'CPU1' + variante sur deux lignes."""
    return f"{SHORT[pid].split(' · ')[0]}\n{VARIANT_SHORT.get(vname, vname)}"


matplotlib.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
})


# ----------------------------------------------------------------------------- chargement
def load_results(results_dir="results"):
    res, logits = {}, {}
    for pid in PIPELINES:
        j = Path(results_dir) / f"{pid}.json"
        if not j.exists():
            print(f"⚠️ manquant : {j}")
            continue
        res[pid] = json.loads(j.read_text(encoding="utf-8"))
        n = Path(results_dir) / f"{pid}_logits.npz"
        if n.exists():
            logits[pid] = dict(np.load(n))
    print("Pipelines chargés :", list(res))
    return res, logits


def check_same_inputs(res):
    """Vérifie que les 4 notebooks ont utilisé exactement les mêmes images et le même protocole."""
    keys = ["raw_sha256", "preprocessed_sha256_round4"]
    rows = []
    for pid, r in res.items():
        c = r["config"]
        rows.append({"pipeline": SHORT[pid], **{k: r["data"][k] for k in keys},
                     "batch": c["batch_size"], "runs": c["n_runs"], "passes": c["n_passes"],
                     "images": c["n_images"]})
    df = pd.DataFrame(rows).set_index("pipeline")
    same = df.drop_duplicates().shape[0] == 1
    print("Mêmes entrées et même protocole pour tous les pipelines :", "OUI" if same else "NON ⚠️")
    return df, same


def variant_iter(res, mains_only=False):
    for pid in PIPELINES:
        if pid not in res:
            continue
        r = res[pid]
        for vname, v in r["variants"].items():
            if mains_only and vname != r["main_variant"]:
                continue
            yield pid, vname, v


# ----------------------------------------------------------------------------- tableaux
def _fmt(d, nd=1):
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def summary_table(res, mains_only=True):
    rows = []
    for pid, vname, v in variant_iter(res, mains_only):
        s = v["summary"]
        e = v.get("energy", {}).get("summary", {})
        row = {
            "pipeline": SHORT[pid], "variante": VARIANT_LABEL.get(vname, vname),
            "rôle": v["role"], "précision": v.get("precision", "fp32"),
            "débit moy (img/s)": s["throughput_ips"]["mean"], "débit σ": s["throughput_ips"]["std"],
            "débit min": s["throughput_ips"]["min"], "débit max": s["throughput_ips"]["max"],
            "débit CV %": s["throughput_ips"]["cv_pct"],
            "latence batch moy (ms)": s["latency_batch_ms_mean"]["mean"],
            "latence batch σ": s["latency_batch_ms_mean"]["std"],
            "latence batch min": s["latency_batch_ms_mean"]["min"],
            "latence batch max": s["latency_batch_ms_mean"]["max"],
            "latence p95 (ms)": s["latency_batch_ms_p95"]["mean"],
            "latence / image (ms)": s["latency_image_ms"]["mean"],
            "50 images moy (ms)": s["time_50_images_ms"]["mean"],
            "50 images σ": s["time_50_images_ms"]["std"],
            "top-1": v["top1_accuracy"],
            "accord vs eager": v.get("vs_reference", {}).get("cifar_pred_agreement", 1.0),
            "max |Δlogit|": v.get("vs_reference", {}).get("max_abs_diff", 0.0),
        }
        if "device_energy_per_image_mj" in e:
            row.update({"énergie (mJ/img)": e["device_energy_per_image_mj"]["mean"],
                        "énergie σ": e["device_energy_per_image_mj"]["std"],
                        "puissance (W)": e["device_power_w"]["mean"],
                        "méthode énergie": v["energy"]["method"]})
        rows.append(row)
    return pd.DataFrame(rows)


def stats_table(res, metric="throughput_ips", mains_only=True):
    """Moyenne / écart-type / min / max / CV d'une métrique, par pipeline."""
    rows = []
    for pid, vname, v in variant_iter(res, mains_only):
        d = v["summary"][metric]
        rows.append({"pipeline": SHORT[pid], "variante": VARIANT_LABEL.get(vname, vname),
                     "moyenne": d["mean"], "écart-type": d["std"], "min": d["min"], "max": d["max"],
                     "CV (%)": d["cv_pct"], "n runs": d["n"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = Path(out_dir) / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path


def _bar(ax, xs, means, stds, colors, hatches=None, labels_fmt="{:.0f}", log=False):
    hatches = hatches or [None] * len(xs)
    bars = ax.bar(xs, means, yerr=stds, color=colors, width=0.62, edgecolor="white", linewidth=2,
                  capsize=4, error_kw={"elinewidth": 1.2, "ecolor": TEXT, "capthick": 1.2})
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    for x, m, s in zip(xs, means, stds):
        y = m + s
        ax.annotate(labels_fmt.format(m), (x, y), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=TEXT)
    if log:
        ax.set_yscale("log")
    return bars


def _color(pid, vname, res):
    return REF_COLOR if vname == "pytorch_eager_fp32" else COLOR[pid]


def _hatch(vname, res, pid):
    if vname == "pytorch_eager_fp32":
        return None
    if "fp16" in vname:
        return "////"
    if vname != res[pid]["main_variant"]:
        return ".."
    return None


def fig_main_metrics(res, out_dir="figures"):
    """Débit, latence par batch, temps des 50 images : les 4 pipelines principaux."""
    pids = [p for p in PIPELINES if p in res]
    mains = [res[p]["variants"][res[p]["main_variant"]] for p in pids]
    refs = [res[p]["variants"]["pytorch_eager_fp32"] for p in pids]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    specs = [("throughput_ips", "Débit (images/s, échelle log)", "{:.0f}", True),
             ("latency_batch_ms_mean", "Latence par batch de 10 images (ms, log)", "{:.1f}", True),
             ("time_50_images_ms", "Temps pour traiter les 50 images (ms, log)", "{:.0f}", True)]
    x = np.arange(len(pids))
    for ax, (m, title, fmt, log) in zip(axes, specs):
        _bar(ax, x, [v["summary"][m]["mean"] for v in mains], [v["summary"][m]["std"] for v in mains],
             [COLOR[p] for p in pids], labels_fmt=fmt, log=log)
        # référence eager de la même plateforme (trait gris)
        for xi, rv in zip(x, refs):
            ax.hlines(rv["summary"][m]["mean"], xi - 0.36, xi + 0.36, colors=REF_COLOR, linestyles="--", lw=1.4)
        ax.set_xticks(x, [SHORT[p].replace(" · ", "\n") for p in pids])
        ax.set_title(title, loc="left")
        ax.margins(y=0.15)
    axes[0].plot([], [], ls="--", color=REF_COLOR, label="PyTorch eager FP32, même matériel")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Performances des 4 pipelines (moyenne ± écart-type sur les runs indépendants)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, out_dir, "fig1_performances_pipelines")


def fig_all_variants(res, out_dir="figures", metric="throughput_ips",
                     title="Débit (images/s)", name="fig2_debit_toutes_variantes", fmt="{:.0f}"):
    """Toutes les variantes mesurées, une facette par plateforme (échelles indépendantes)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, plat in zip(axes, ["CPU", "GPU"]):
        items = [(pid, vn, v) for pid, vn, v in variant_iter(res) if res[pid]["platform"] == plat]
        if not items:
            ax.set_visible(False)
            continue
        x = np.arange(len(items))
        _bar(ax, x, [v["summary"][metric]["mean"] for _, _, v in items],
             [v["summary"][metric]["std"] for _, _, v in items],
             [_color(p, vn, res) for p, vn, _ in items],
             hatches=[_hatch(vn, res, p) for p, vn, _ in items], labels_fmt=fmt)
        ax.set_xticks(x, [vlabel(p, vn) for p, vn, _ in items], fontsize=8.5)
        ax.set_title(f"{plat} — {title}", loc="left")
        ax.margins(y=0.15)
    fig.text(0.01, -0.04, "Gris : référence PyTorch eager · plein : pipeline principal · pointillé : variante "
             "FP32 (TorchScript) · hachuré : variante FP16. Barres d'erreur : écart-type.",
             fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def fig_speedup(res, out_dir="figures"):
    """Accélération de chaque variante par rapport à PyTorch eager sur le même matériel."""
    items = [(pid, vn, v) for pid, vn, v in variant_iter(res) if vn != "pytorch_eager_fp32"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(items))
    sp, err = [], []
    for pid, vn, v in items:
        ref = res[pid]["variants"]["pytorch_eager_fp32"]["summary"]["throughput_ips"]
        cur = v["summary"]["throughput_ips"]
        s = cur["mean"] / ref["mean"]
        sp.append(s)
        err.append(s * np.sqrt((cur["std"] / cur["mean"]) ** 2 + (ref["std"] / ref["mean"]) ** 2))
    _bar(ax, x, sp, err, [COLOR[p] for p, _, _ in items], hatches=[_hatch(vn, res, p) for p, vn, _ in items],
         labels_fmt="×{:.2f}")
    ax.axhline(1, color=REF_COLOR, ls="--", lw=1.2)
    ax.text(len(items) - 0.5, 1.02, "= PyTorch eager", color=TEXT2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [vlabel(p, vn) for p, vn, _ in items], fontsize=8.5)
    ax.set_title("Accélération du débit par rapport à PyTorch eager (même plateforme)", loc="left")
    ax.margins(y=0.15)
    fig.tight_layout()
    return _save(fig, out_dir, "fig3_acceleration_vs_eager")


def fig_accuracy(res, out_dir="figures"):
    """Top-1 par variante + précision par classe (montre que les erreurs sont les mêmes partout)."""
    items = list(variant_iter(res))
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    x = np.arange(len(items))
    acc = [100 * v["top1_accuracy"] for _, _, v in items]
    accstd = [100 * v["summary"]["top1_accuracy"]["std"] for _, _, v in items]
    _bar(axes[0], x, acc, accstd, [_color(p, vn, res) for p, vn, _ in items],
         hatches=[_hatch(vn, res, p) for p, vn, _ in items], labels_fmt="{:.0f} %")
    axes[0].set_ylim(0, 100)
    axes[0].set_xticks(x, [vlabel(p, vn) for p, vn, _ in items], fontsize=8)
    axes[0].set_title("Précision Top-1 sur les 50 images (%)", loc="left")
    # précision par classe CIFAR-10
    classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    A = []
    for p, vn, v in items:
        lab = np.array(res[p]["data"]["labels"])
        pred = np.array(v["cifar_pred"])
        A.append([100 * (pred[lab == c] == c).mean() for c in range(10)])
    A = np.array(A)
    seq = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f4f6f9", "#84b9f3", "#1b64be", "#0e3d7e"])
    axes[1].imshow(A, cmap=seq, vmin=0, vmax=100, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(10):
            axes[1].text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=8,
                         color="white" if A[i, j] >= 60 else TEXT)
    axes[1].set_xticks(range(10), classes, rotation=30, ha="right", fontsize=8.5)
    axes[1].set_yticks(range(len(items)), [vlabel(p, vn).replace("\n", " ") for p, vn, _ in items], fontsize=8)
    axes[1].grid(False)
    axes[1].set_title("Précision par classe CIFAR-10 (%, 5 images par classe)", loc="left")
    fig.tight_layout()
    return _save(fig, out_dir, "fig4_precision_top1")


def fig_energy(res, out_dir="figures"):
    """Énergie par image et puissance moyenne de l'unité d'exécution, une colonne par plateforme."""
    def has_e(v):
        return "device_energy_per_image_mj" in v.get("energy", {}).get("summary", {})
    plats = [pl for pl in ["CPU", "GPU"] if any(res[p]["platform"] == pl and has_e(v) for p, _, v in variant_iter(res))]
    if not plats:
        print("Pas de mesure d'énergie disponible.")
        return None
    fig, axes = plt.subplots(2, len(plats), figsize=(7.5 * len(plats), 8.2), squeeze=False)
    for col, plat in enumerate(plats):
        items = [(p, vn, v) for p, vn, v in variant_iter(res) if res[p]["platform"] == plat and has_e(v)]
        x = np.arange(len(items))
        method = items[0][2]["energy"]["method"]
        for row, (key, title, fmt) in enumerate([("device_energy_per_image_mj", "énergie par image (mJ/image)", "{:.1f}"),
                                                 ("device_power_w", "puissance moyenne (W)", "{:.1f}")]):
            ax = axes[row, col]
            e = [v["energy"]["summary"][key] for _, _, v in items]
            _bar(ax, x, [d["mean"] for d in e], [d["std"] for d in e], [_color(p, vn, res) for p, vn, _ in items],
                 hatches=[_hatch(vn, res, p) for p, vn, _ in items], labels_fmt=fmt)
            ax.set_xticks(x, [vlabel(p, vn) for p, vn, _ in items], fontsize=8.5)
            ax.set_title(f"{plat} — {title}", loc="left")
            ax.margins(y=0.18)
        axes[1, col].set_xlabel(f"méthode : {method}", fontsize=8.5, color=TEXT2)
    fig.tight_layout()
    return _save(fig, out_dir, "fig5_energie")


def fig_variability(res, out_dir="figures"):
    """Stabilité : débit de chaque run normalisé par la moyenne + coefficient de variation."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    pids = [p for p in PIPELINES if p in res]
    for p in pids:
        v = res[p]["variants"][res[p]["main_variant"]]
        tp = np.array([r["throughput_ips"] for r in v["runs"]])
        axes[0].plot(np.arange(1, len(tp) + 1), 100 * (tp / tp.mean() - 1), marker="o", ms=8, lw=2,
                     color=COLOR[p], label=SHORT[p], markeredgecolor="white", markeredgewidth=1.5)
    axes[0].axhline(0, color=REF_COLOR, lw=1)
    axes[0].set_xlabel("run indépendant")
    axes[0].set_ylabel("écart au débit moyen (%)")
    axes[0].set_title("Débit de chaque run, relatif à la moyenne du pipeline", loc="left")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(axis="x", visible=False)
    axes[0].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    items = list(variant_iter(res))
    x = np.arange(len(items))
    for key, off, lab in [("throughput_ips", -0.2, "débit"), ("latency_batch_ms_p95", 0.2, "latence p95")]:
        cv = [v["summary"][key]["cv_pct"] for _, _, v in items]
        bars = axes[1].bar(x + off, cv, width=0.38, color=[_color(p, vn, res) for p, vn, _ in items],
                           edgecolor="white", linewidth=1.5, alpha=1.0 if key == "throughput_ips" else 0.55,
                           label=f"CV {lab}")
    axes[1].set_xticks(x, [vlabel(p, vn) for p, vn, _ in items], fontsize=7.2)
    axes[1].set_title("Coefficient de variation entre runs (%)\nopaque : débit · clair : latence p95",
                      loc="left")
    fig.tight_layout()
    return _save(fig, out_dir, "fig6_variabilite")


def fig_latency_distribution(res, out_dir="figures"):
    """Latence par batch : moyenne, p50, p95 et max de chaque run (pipelines principaux)."""
    pids = [p for p in PIPELINES if p in res]
    fig, axes = plt.subplots(1, len(pids), figsize=(3.8 * len(pids), 3.8))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, pids):
        v = res[p]["variants"][res[p]["main_variant"]]
        runs = v["runs"]
        r = np.arange(1, len(runs) + 1)
        for key, mk, lab in [("latency_batch_ms_p50", "o", "p50"), ("latency_batch_ms_p95", "^", "p95"),
                             ("latency_batch_ms_max", "x", "max")]:
            ax.plot(r, [x[key] for x in runs], marker=mk, ms=7, lw=1.5, color=COLOR[p],
                    alpha={"p50": 1, "p95": 0.7, "max": 0.45}[lab], label=lab)
        ax.set_title(SHORT[p], loc="left", fontsize=10)
        ax.set_xlabel("run")
        ax.set_xticks(r)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("latence par batch (ms)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Dispersion de la latence par batch au sein de chaque run", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout()
    return _save(fig, out_dir, "fig7_latence_distribution")


def fig_agreement_matrix(res, logits, out_dir="figures"):
    """Accord des prédictions CIFAR-10 entre toutes les variantes (toutes plateformes)."""
    items = list(variant_iter(res))
    names = [vlabel(p, vn).replace("\n", " ") for p, vn, _ in items]
    preds = [np.array(v["cifar_pred"]) for _, _, v in items]
    n = len(items)
    M = np.array([[100 * (preds[i] == preds[j]).mean() for j in range(n)] for i in range(n)])
    D = None
    if logits:
        L = [logits.get(p, {}).get(vn) for p, vn, _ in items]
        if all(l is not None for l in L):
            D = np.array([[np.abs(L[i] - L[j]).max() for j in range(n)] for i in range(n)])
    ncols = 2 if D is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.5 * ncols, 6.2))
    axes = np.atleast_1d(axes)
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cce3fd", "#257de0", "#0e3d7e"])
    im = axes[0].imshow(M, cmap=blues, vmin=min(80, M.min()), vmax=100)
    for i in range(n):
        for j in range(n):
            axes[0].text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                         color="white" if M[i, j] > 95 else TEXT)
    axes[0].set_title("Prédictions CIFAR-10 identiques (%)", loc="left")
    if D is not None:
        im2 = axes[1].imshow(np.log10(D + 1e-7), cmap=blues)
        for i in range(n):
            for j in range(n):
                axes[1].text(j, i, f"{D[i, j]:.0e}" if D[i, j] > 0 else "0", ha="center", va="center",
                             fontsize=6.3, color="white" if np.log10(D[i, j] + 1e-7) > -2 else TEXT)
        axes[1].set_title("Écart maximal des logits ImageNet |Δ|", loc="left")
    for ax in axes:
        ax.set_xticks(range(n), names, rotation=60, ha="right", fontsize=7.5)
        ax.set_yticks(range(n), names, fontsize=7.5)
        ax.grid(False)
    fig.tight_layout()
    return _save(fig, out_dir, "fig8_accord_predictions")


def fig_preparation(res, out_dir="figures"):
    """Coût de préparation (démarrage à froid) : export, compilation, construction du moteur."""
    rows = []
    for p in PIPELINES:
        if p not in res:
            continue
        pr = res[p]["preparation"]
        if "onnx" in pr:
            rows.append((p, "export ONNX", pr["onnx"]["export_time_s"]))
        if "openvino" in pr:
            rows.append((p, "OpenVINO read+compile", pr["openvino"]["read_model_s"] + pr["openvino"]["compile_model_s"]))
        if "torchscript" in pr:
            rows.append((p, "TorchScript trace+freeze", pr["torchscript"]["prepare_s"]))
        for k, lab in [("torch_compile", "torch.compile (1er appel)"), ("torch_compile_fp32", "torch.compile FP32 (1er appel)"),
                       ("torch_compile_fp16", "torch.compile FP16 (1er appel)"),
                       ("tensorrt_fp32", "TensorRT build FP32"), ("tensorrt_fp16", "TensorRT build FP16")]:
            if k in pr:
                rows.append((p, lab, pr[k].get("first_call_s", pr[k].get("build_s"))))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(rows) + 1))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[2] for r in rows], color=[COLOR[r[0]] for r in rows], height=0.6, edgecolor="white")
    for yi, r in zip(y, rows):
        ax.text(r[2], yi, f"  {r[2]:.1f} s", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y, [f"{SHORT[r[0]].split(' · ')[0]} · {r[1]}" for r in rows], fontsize=8.5)
    ax.set_xlabel("secondes")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_title("Coût de préparation du modèle (démarrage à froid)", loc="left")
    ax.margins(x=0.15)
    fig.tight_layout()
    return _save(fig, out_dir, "fig9_cout_preparation")


def make_all(results_dir="results", out_dir="figures", show=False):
    res, logits = load_results(results_dir)
    if not res:
        raise SystemExit("Aucun résultat : placer les JSON des notebooks dans " + results_dir)
    paths = [fig_main_metrics(res, out_dir), fig_all_variants(res, out_dir), fig_speedup(res, out_dir),
             fig_accuracy(res, out_dir), fig_energy(res, out_dir), fig_variability(res, out_dir),
             fig_latency_distribution(res, out_dir), fig_agreement_matrix(res, logits, out_dir),
             fig_preparation(res, out_dir),
             fig_all_variants(res, out_dir, "latency_batch_ms_mean", "Latence par batch de 10 (ms)",
                              "fig10_latence_toutes_variantes", "{:.1f}")]
    summary_table(res, mains_only=False).to_csv(Path(results_dir) / "summary_all_variants.csv", index=False)
    for m in ["throughput_ips", "latency_batch_ms_mean", "time_50_images_ms"]:
        stats_table(res, m, mains_only=False).to_csv(Path(results_dir) / f"stats_{m}.csv", index=False)
    if not show:
        plt.close("all")
    print("Figures :", [str(p) for p in paths if p])
    return res, logits


if __name__ == "__main__":
    make_all()
