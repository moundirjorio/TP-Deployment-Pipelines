"""
tp_utils.py — Code commun aux 4 pipelines de déploiement (TP Deployment Pipelines).

Ce fichier est la SOURCE UNIQUE du code partagé : il est recopié à l'identique dans
chaque notebook (cellule %%writefile) par tools/build_notebooks.py. Ainsi les 4 pipelines
utilisent exactement les mêmes données, le même prétraitement, le même protocole de mesure
et le même format de résultats.

Contenu :
  - CONFIG                  : paramètres expérimentaux communs (batch, nb de runs, ...)
  - load_cifar10_subset()   : 50 images du jeu de TEST CIFAR-10 (5 par classe, déterministe)
  - preprocess()            : 32x32 -> 224x224 + normalisation ImageNet
  - imagenet_to_cifar10()   : projection des 1000 logits ImageNet vers les 10 classes CIFAR-10
  - benchmark()             : mesure débit / latence sur plusieurs runs indépendants
  - measure_energy()        : énergie (NVML pour le GPU, RAPL ou CodeCarbon pour le CPU)
  - compare_outputs()       : accord des prédictions entre deux pipelines
  - save_results()          : JSON + NPZ dans results/
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import os
import platform
import statistics
import threading
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------
# 1. Configuration expérimentale commune (identique pour les 4 pipelines)
# --------------------------------------------------------------------------------------
CONFIG = {
    "seed": 0,
    "n_images": 50,             # 50 images du jeu de test CIFAR-10
    "images_per_class": 5,      # 5 images x 10 classes, les premières de chaque classe
    "img_size": 224,            # résolution d'entrée de ResNet-18
    "mean": [0.485, 0.456, 0.406],  # normalisation ImageNet (pré-entraînement)
    "std": [0.229, 0.224, 0.225],
    "batch_size": 10,           # 50 images = 5 batchs de 10 (taille fixe pour tous)
    "n_warmup": 10,             # batchs de chauffe minimum (non mesurés)
    "warmup_min_s": 3.0,        # ... et au moins 3 s de chauffe (montée en fréquence CPU/GPU)
    "n_runs": 5,                # répétitions indépendantes (>= 3 demandées)
    "n_passes": 10,             # passages minimum sur les 50 images par run (>= 500 images/run)
    "min_run_duration_s": 3.0,  # ... et un run dure au moins 3 s (nb de passages calibré)
    "pause_between_runs_s": 1.0,
    "rewarm_s": 0.5,            # re-chauffe continue avant chaque run
    "energy_runs": 3,           # répétitions de la mesure d'énergie
    "energy_duration_s": 15.0,  # durée d'inférence continue par mesure d'énergie
    "model": "torchvision resnet18, weights=IMAGENET1K_V1",
}

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]

# Indices ImageNet-1k regroupés par classe CIFAR-10 (vérifiés sur les catégories
# torchvision). Le score d'une classe CIFAR-10 = max des logits de ses classes ImageNet.
IMAGENET_TO_CIFAR = {
    "airplane":   [404, 895, 908],                       # airliner, warplane, wing
    "automobile": [436, 468, 511, 609, 627, 656, 661, 751, 817],  # beach wagon, cab, convertible, jeep, limousine, minivan, Model T, racer, sports car
    "bird":       list(range(7, 25)) + list(range(80, 101)) + list(range(127, 147)),  # 59 espèces d'oiseaux
    "cat":        [281, 282, 283, 284, 285],             # tabby, tiger cat, Persian, Siamese, Egyptian
    "deer":       [349, 350, 351, 352, 353],             # bighorn, ibex, hartebeest, impala, gazelle (pas de "deer" dans ImageNet-1k)
    "dog":        list(range(151, 269)),                 # 118 races de chiens
    "frog":       [30, 31, 32],                          # bullfrog, tree frog, tailed frog
    "horse":      [339, 603],                            # sorrel, horse cart
    "ship":       [403, 472, 484, 510, 554, 576, 625, 628, 724, 780, 814, 833, 871, 914],
    "truck":      [407, 555, 569, 675, 717, 734, 864, 867],  # ambulance, fire engine, garbage truck, moving van, pickup, police van, tow truck, trailer truck
}


def set_seed(seed: int = CONFIG["seed"]) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


# --------------------------------------------------------------------------------------
# 2. Informations système (pour la traçabilité des mesures)
# --------------------------------------------------------------------------------------
def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def system_info() -> dict:
    import psutil
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "colab": in_colab(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "torch": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info.update({
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
        })
        try:
            import pynvml
            pynvml.nvmlInit()
            drv = pynvml.nvmlSystemGetDriverVersion()
            info["nvidia_driver"] = drv.decode() if isinstance(drv, bytes) else drv
        except Exception:
            pass
    return info


# --------------------------------------------------------------------------------------
# 3. Données : 50 images du jeu de test CIFAR-10 + prétraitement
# --------------------------------------------------------------------------------------
def load_cifar10_subset(root: str = "./data"):
    """Retourne (images uint8 [50,32,32,3], labels [50], indices dans le test set).

    Sélection déterministe : les `images_per_class` premières images de chaque classe,
    dans l'ordre du jeu de test officiel -> le même sous-ensemble pour tous les pipelines.
    """
    from torchvision.datasets import CIFAR10
    ds = CIFAR10(root=root, train=False, download=True)
    targets = np.array(ds.targets)
    k = CONFIG["images_per_class"]
    idx = np.sort(np.concatenate([np.where(targets == c)[0][:k] for c in range(10)]))
    images = ds.data[idx]            # (50, 32, 32, 3) uint8
    labels = targets[idx]
    assert len(idx) == CONFIG["n_images"]
    return images, labels, idx


def preprocess(images_uint8: np.ndarray) -> torch.Tensor:
    """uint8 NHWC 32x32 -> float32 NCHW 224x224 normalisé (paramètres ImageNet).

    Toujours exécuté sur CPU, avant toute mesure, pour que les 4 pipelines reçoivent
    exactement le même tenseur d'entrée.
    """
    x = torch.from_numpy(images_uint8).permute(0, 3, 1, 2).float().div(255.0)
    x = F.interpolate(x, size=(CONFIG["img_size"], CONFIG["img_size"]),
                      mode="bilinear", align_corners=False)
    mean = torch.tensor(CONFIG["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(CONFIG["std"]).view(1, 3, 1, 1)
    return ((x - mean) / std).contiguous()


def make_batches(x: torch.Tensor, batch_size: int = CONFIG["batch_size"], pin: bool = False):
    batches = [x[i:i + batch_size].contiguous() for i in range(0, len(x), batch_size)]
    if pin:
        batches = [b.pin_memory() for b in batches]
    return batches


def data_fingerprint(images_uint8: np.ndarray, x: torch.Tensor) -> dict:
    """Empreintes pour prouver que tous les pipelines utilisent les mêmes entrées."""
    raw = hashlib.sha256(images_uint8.tobytes()).hexdigest()[:16]
    pre = hashlib.sha256(np.round(x.numpy(), 4).tobytes()).hexdigest()[:16]
    return {"raw_sha256": raw, "preprocessed_sha256_round4": pre,
            "input_shape": list(x.shape), "input_dtype": str(x.dtype)}


def load_resnet18():
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    return model, ResNet18_Weights.IMAGENET1K_V1.meta["categories"]


def export_onnx(model, path: str, batch_size: int = CONFIG["batch_size"], opset: int = 18) -> dict:
    """Export PyTorch -> ONNX avec une forme d'entrée FIXE [batch_size,3,224,224].

    Essaie d'abord l'exporteur moderne (torch.export / dynamo), puis l'exporteur
    historique basé sur TorchScript si le premier échoue (selon la version de PyTorch).
    """
    import onnx
    model = model.eval().cpu()
    x = torch.randn(batch_size, 3, CONFIG["img_size"], CONFIG["img_size"])
    t0 = time.perf_counter()
    exporter = None
    try:
        torch.onnx.export(model, (x,), path, input_names=["input"], output_names=["logits"],
                          opset_version=opset, dynamo=True, external_data=False)
        exporter = "torch.export (dynamo=True)"
    except Exception as e:
        print("Exporteur dynamo indisponible/échec -> exporteur TorchScript :", type(e).__name__, str(e)[:200])
        torch.onnx.export(model, (x,), path, input_names=["input"], output_names=["logits"],
                          opset_version=17, dynamo=False)
        exporter = "TorchScript (dynamo=False)"
    t_export = time.perf_counter() - t0
    m = onnx.load(path)
    onnx.checker.check_model(m)
    from collections import Counter
    ops = Counter(n.op_type for n in m.graph.node)
    info = {"exporter": exporter, "export_time_s": t_export,
            "opset": int(m.opset_import[0].version),
            "file_size_mb": os.path.getsize(path) / 1e6,
            "n_nodes": len(m.graph.node), "op_types": dict(ops.most_common())}
    print(f"ONNX exporté via {exporter} en {t_export:.1f}s : {info['n_nodes']} noeuds, "
          f"{info['file_size_mb']:.1f} Mo, opset {info['opset']}")
    print("Opérateurs ONNX :", info["op_types"])
    return info


def measure_transfer(batches, n_iter: int = 100) -> dict:
    """Coût seul des transferts hôte->GPU (entrée) + GPU->hôte (logits) pour un batch."""
    out = torch.empty(len(batches[0]), 1000, device="cuda")
    for b in batches:
        b.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    h2d, d2h = [], []
    for i in range(n_iter):
        b = batches[i % len(batches)]
        t = time.perf_counter()
        b.to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        h2d.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        out.cpu()
        d2h.append((time.perf_counter() - t) * 1000)
    res = {"h2d_ms": describe(h2d), "d2h_ms": describe(d2h),
           "input_batch_mb": batches[0].numel() * 4 / 1e6}
    print(f"Transfert entrée H2D ({res['input_batch_mb']:.1f} Mo): {res['h2d_ms']['mean']:.3f} ms | "
          f"sortie D2H : {res['d2h_ms']['mean']:.3f} ms")
    return res


# --------------------------------------------------------------------------------------
# 4. Prédictions : 1000 classes ImageNet -> 10 classes CIFAR-10
# --------------------------------------------------------------------------------------
def imagenet_to_cifar10(logits: np.ndarray) -> np.ndarray:
    """Scores CIFAR-10 [N,10] = max des logits ImageNet de chaque groupe de classes."""
    logits = np.asarray(logits, dtype=np.float32)
    return np.stack([logits[:, IMAGENET_TO_CIFAR[c]].max(axis=1) for c in CIFAR10_CLASSES], axis=1)


def predictions(logits: np.ndarray) -> dict:
    scores = imagenet_to_cifar10(logits)
    return {"cifar_pred": scores.argmax(1), "imagenet_top1": np.asarray(logits).argmax(1),
            "imagenet_top5": np.argsort(-np.asarray(logits), axis=1)[:, :5]}


def top1_accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float((predictions(logits)["cifar_pred"] == labels).mean())


def compare_outputs(logits: np.ndarray, ref_logits: np.ndarray) -> dict:
    """Écart entre les sorties d'un pipeline et une référence (PyTorch eager FP32)."""
    a, b = np.asarray(logits, np.float64), np.asarray(ref_logits, np.float64)
    pa, pb = predictions(a), predictions(b)
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {
        "cifar_pred_agreement": float((pa["cifar_pred"] == pb["cifar_pred"]).mean()),
        "imagenet_top1_agreement": float((pa["imagenet_top1"] == pb["imagenet_top1"]).mean()),
        "max_abs_diff": float(np.abs(a - b).max()),
        "mean_abs_diff": float(np.abs(a - b).mean()),
        "min_cosine_similarity": float(cos.min()),
    }


# --------------------------------------------------------------------------------------
# 5. Statistiques
# --------------------------------------------------------------------------------------
def describe(values) -> dict:
    v = [float(x) for x in values]
    mean = statistics.fmean(v)
    std = statistics.stdev(v) if len(v) > 1 else 0.0
    return {"mean": mean, "std": std, "min": min(v), "max": max(v),
            "cv_pct": (100.0 * std / mean) if mean else 0.0, "n": len(v)}


RUN_METRICS = ["throughput_ips", "time_50_images_ms", "latency_batch_ms_mean",
               "latency_batch_ms_p50", "latency_batch_ms_p95", "latency_image_ms", "top1_accuracy"]


def summarize_runs(runs: list) -> dict:
    return {m: describe([r[m] for r in runs]) for m in RUN_METRICS if m in runs[0]}


# --------------------------------------------------------------------------------------
# 6. Benchmark débit / latence
# --------------------------------------------------------------------------------------
def benchmark(infer_fn, batches, labels, name: str = "", n_runs: int = CONFIG["n_runs"],
              n_passes: int = CONFIG["n_passes"], n_warmup: int = CONFIG["n_warmup"],
              pause_s: float = CONFIG["pause_between_runs_s"],
              min_run_s: float = CONFIG["min_run_duration_s"], verbose: bool = True):
    """Mesure un pipeline.

    infer_fn(batch_cpu_float32) -> np.ndarray [B,1000] doit être SYNCHRONE et renvoyer les
    logits en mémoire hôte : la latence mesurée inclut donc, pour les GPU, les transferts
    CPU->GPU et GPU->CPU (inférence "de bout en bout", comparable entre pipelines).

    Un run = P passages sur les 50 images (5 batchs de 10), précédé d'une pause et d'une
    re-chauffe continue. P = max(n_passes, passages nécessaires pour durer >= min_run_s) :
    un pipeline GPU très rapide est ainsi mesuré sur une durée suffisante (sinon les
    fréquences GPU n'ont pas le temps de remonter et la mesure n'a pas de sens).
    Retourne (liste de runs, logits du 1er passage du dernier run).
    """
    i, t_end = 0, time.perf_counter() + CONFIG["warmup_min_s"]
    while i < n_warmup or time.perf_counter() < t_end:
        infer_fn(batches[i % len(batches)])
        i += 1
    t = time.perf_counter()
    for b in batches:
        infer_fn(b)
    t_pass = time.perf_counter() - t
    n_passes = max(n_passes, int(np.ceil(min_run_s / max(t_pass, 1e-6))))
    if verbose:
        print(f"[{name}] calibration : {1000 * t_pass:.1f} ms / passage de 50 images -> "
              f"{n_passes} passages ({n_passes * sum(len(b) for b in batches)} images) par run")

    runs, logits = [], None
    for r in range(n_runs):
        gc.collect()
        time.sleep(pause_s)
        t_end = time.perf_counter() + CONFIG["rewarm_s"]
        j = 0
        while j < 2 or time.perf_counter() < t_end:
            infer_fn(batches[j % len(batches)])
            j += 1
        lat, first_pass = [], []
        t0 = time.perf_counter()
        for p in range(n_passes):
            for b in batches:
                t = time.perf_counter()
                out = infer_fn(b)
                lat.append(time.perf_counter() - t)
                if p == 0:
                    first_pass.append(np.asarray(out))
        total = time.perf_counter() - t0
        logits = np.concatenate(first_pass)
        n_img = n_passes * sum(len(b) for b in batches)
        lat_ms = np.array(lat) * 1000.0
        run = {
            "run": r + 1,
            "n_passes": n_passes,
            "n_images": n_img,
            "total_time_s": total,
            "throughput_ips": n_img / total,
            "time_50_images_ms": 1000.0 * total / n_passes,
            "latency_batch_ms_mean": float(lat_ms.mean()),
            "latency_batch_ms_p50": float(np.percentile(lat_ms, 50)),
            "latency_batch_ms_p95": float(np.percentile(lat_ms, 95)),
            "latency_batch_ms_max": float(lat_ms.max()),
            "latency_image_ms": float(lat_ms.mean()) / len(batches[0]),
            "top1_accuracy": top1_accuracy(logits, labels),
        }
        runs.append(run)
        if verbose:
            print(f"[{name}] run {r + 1}/{n_runs}: {run['throughput_ips']:8.1f} img/s | "
                  f"batch {run['latency_batch_ms_mean']:7.2f} ms (p95 {run['latency_batch_ms_p95']:7.2f}) | "
                  f"50 img {run['time_50_images_ms']:8.1f} ms | top-1 {run['top1_accuracy']:.0%}")
    return runs, logits


# --------------------------------------------------------------------------------------
# 7. Mesure d'énergie
# --------------------------------------------------------------------------------------
class _RaplReader:
    """Compteurs RAPL Linux (énergie des packages CPU), souvent indisponibles en VM."""

    def __init__(self):
        self.domains = []
        for d in sorted(glob.glob("/sys/class/powercap/intel-rapl:*")):
            if d.count(":") != 1:      # ignorer les sous-domaines (core, uncore, dram)
                continue
            try:
                with open(os.path.join(d, "energy_uj")) as f:
                    int(f.read())
                with open(os.path.join(d, "max_energy_range_uj")) as f:
                    rng = int(f.read())
                self.domains.append((d, rng))
            except (OSError, ValueError):
                pass

    @property
    def available(self) -> bool:
        return bool(self.domains)

    def read(self):
        vals = []
        for d, _ in self.domains:
            with open(os.path.join(d, "energy_uj")) as f:
                vals.append(int(f.read()))
        return vals

    def delta_joules(self, start, end) -> float:
        tot = 0
        for (s, e, (_, rng)) in zip(start, end, self.domains):
            tot += (e - s) if e >= s else (rng - s + e)
        return tot / 1e6


class EnergyMeter:
    """Énergie consommée pendant un bloc de code.

    - GPU : NVML (compteur d'énergie cumulée de la carte si supporté, sinon intégration
      de la puissance échantillonnée à 20 Hz) -> MESURE matérielle.
    - CPU : RAPL si accessible (MESURE), sinon CodeCarbon (ESTIMATION à partir du TDP du
      processeur et de sa charge) -> la méthode utilisée est toujours enregistrée.
    """

    def __init__(self, use_gpu: bool, sample_hz: float = 20.0):
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.dt = 1.0 / sample_hz
        self.rapl = _RaplReader()
        self.nvml = None
        if self.use_gpu:
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception as e:
                print("NVML indisponible:", e)

    def _sampler(self):
        while not self._stop.is_set():
            try:
                self._power.append(self.nvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0)
            except Exception:
                pass
            time.sleep(self.dt)

    def __enter__(self):
        import psutil
        psutil.cpu_percent(None)
        self._cc = None
        if not self.rapl.available:
            try:
                import logging, warnings
                warnings.filterwarnings("ignore", category=FutureWarning, module="codecarbon")
                warnings.filterwarnings("ignore", message=".*save_to_.*")
                from codecarbon import OfflineEmissionsTracker
                logging.getLogger("codecarbon").setLevel(logging.ERROR)
                self._cc = OfflineEmissionsTracker(country_iso_code="FRA", measure_power_secs=1,
                                                   save_to_file=False, log_level="error",
                                                   tracking_mode="machine")
                self._cc.start()
            except Exception as e:
                print("CodeCarbon indisponible:", e)
                self._cc = None
        self._rapl0 = self.rapl.read() if self.rapl.available else None
        self._power, self._stop = [], threading.Event()
        self._e0 = None
        if self.nvml:
            try:
                self._e0 = self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h)  # mJ
            except Exception:
                self._e0 = None
            self._th = threading.Thread(target=self._sampler, daemon=True)
            self._th.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        import psutil
        self.duration_s = time.perf_counter() - self._t0
        res = {"duration_s": self.duration_s, "cpu_util_pct": psutil.cpu_percent(None)}
        if self.nvml:
            self._stop.set()
            self._th.join()
            mean_p = statistics.fmean(self._power) if self._power else float("nan")
            res["gpu_power_w_mean"] = mean_p
            res["gpu_power_w_max"] = max(self._power) if self._power else float("nan")
            # Mesure principale : puissance échantillonnée à 20 Hz intégrée sur la durée.
            res["gpu_energy_j"] = mean_p * self.duration_s
            res["gpu_method"] = "NVML puissance echantillonnee 20 Hz (mesure)"
            if self._e0 is not None:
                # Contrôle croisé avec le compteur d'énergie cumulée de la carte : retenu s'il est
                # cohérent (+/-25 %) avec les échantillons (il est faux sur certains GPU portables/WSL).
                e_cnt = (self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.h) - self._e0) / 1000.0
                res["gpu_energy_counter_j"] = e_cnt
                if abs(e_cnt - res["gpu_energy_j"]) <= 0.25 * res["gpu_energy_j"]:
                    res["gpu_energy_j"] = e_cnt
                    res["gpu_method"] = "NVML compteur d'energie (mesure, coherent avec les echantillons)"
        if self._rapl0 is not None:
            res["cpu_energy_j"] = self.rapl.delta_joules(self._rapl0, self.rapl.read())
            res["cpu_method"] = "RAPL (mesure)"
        elif self._cc is not None:
            try:
                self._cc.stop()
                d = self._cc.final_emissions_data
                res["cpu_energy_j"] = float(d.cpu_energy) * 3.6e6
                res["ram_energy_j"] = float(d.ram_energy) * 3.6e6
                res["cpu_power_w_est"] = float(d.cpu_power)
                res["cpu_method"] = "CodeCarbon (estimation TDP)"
            except Exception as e:
                print("CodeCarbon a échoué:", e)
        if "cpu_energy_j" in res:
            res["cpu_power_w_mean"] = res["cpu_energy_j"] / self.duration_s
        self.result = res
        return False


def measure_energy(infer_fn, batches, use_gpu: bool, name: str = "",
                   n_runs: int = CONFIG["energy_runs"],
                   duration_s: float = CONFIG["energy_duration_s"]) -> dict:
    """Inférence continue pendant `duration_s` secondes, répétée `n_runs` fois.

    Énergie par image = énergie mesurée / nombre d'images traitées pendant la fenêtre.
    "Unité d'exécution" = GPU pour les pipelines GPU, CPU pour les pipelines CPU.
    """
    for b in batches[:3]:
        infer_fn(b)
    runs = []
    for r in range(n_runs):
        gc.collect()
        time.sleep(1.0)
        n = 0
        with EnergyMeter(use_gpu) as m:
            t_end = time.perf_counter() + duration_s
            while time.perf_counter() < t_end:
                for b in batches:
                    infer_fn(b)
                    n += len(b)
        res = dict(m.result, run=r + 1, n_images=n, throughput_ips=n / m.duration_s)
        main = "gpu_energy_j" if use_gpu else "cpu_energy_j"
        if main in res:
            res["device_energy_j"] = res[main]
            res["device_energy_per_image_mj"] = 1000.0 * res[main] / n
            res["device_power_w"] = res[main] / m.duration_s
        if "cpu_energy_j" in res:
            res["cpu_energy_per_image_mj"] = 1000.0 * res["cpu_energy_j"] / n
        if "gpu_energy_j" in res:
            res["gpu_energy_per_image_mj"] = 1000.0 * res["gpu_energy_j"] / n
        runs.append(res)
        msg = f"[{name}] énergie run {r + 1}/{n_runs}: {n} img en {m.duration_s:.1f}s"
        if "device_energy_per_image_mj" in res:
            msg += (f" | {res['device_power_w']:.1f} W | {res['device_energy_per_image_mj']:.1f} mJ/img"
                    f" ({res.get('gpu_method' if use_gpu else 'cpu_method')})")
        else:
            msg += " | énergie non disponible"
        print(msg)
    keys = ["device_energy_per_image_mj", "device_power_w", "cpu_energy_per_image_mj",
            "gpu_energy_per_image_mj", "cpu_power_w_mean", "gpu_power_w_mean", "throughput_ips"]
    summary = {k: describe([r[k] for r in runs]) for k in keys if all(k in r for r in runs)}
    method = runs[0].get("gpu_method" if use_gpu else "cpu_method", "non disponible")
    return {"runs": runs, "summary": summary, "device": "GPU" if use_gpu else "CPU",
            "method": method, "cpu_method": runs[0].get("cpu_method", "non disponible")}


# --------------------------------------------------------------------------------------
# 8. Assemblage et sauvegarde des résultats
# --------------------------------------------------------------------------------------
def variant_result(runs, logits, labels, ref_logits=None, energy=None, role="variant",
                   description="", precision="fp32") -> dict:
    p = predictions(logits)
    res = {
        "role": role,
        "description": description,
        "precision": precision,
        "runs": runs,
        "summary": summarize_runs(runs),
        "top1_accuracy": top1_accuracy(logits, labels),
        "cifar_pred": p["cifar_pred"].tolist(),
        "imagenet_top1": p["imagenet_top1"].tolist(),
    }
    if ref_logits is not None:
        res["vs_reference"] = compare_outputs(logits, ref_logits)
    if energy is not None:
        res["energy"] = energy
    return res


def print_variant_table(variants: dict) -> None:
    import pandas as pd
    rows = []
    for name, v in variants.items():
        s = v["summary"]
        row = {
            "variante": name,
            "débit (img/s)": f"{s['throughput_ips']['mean']:.1f} ± {s['throughput_ips']['std']:.1f}",
            "latence batch (ms)": f"{s['latency_batch_ms_mean']['mean']:.2f} ± {s['latency_batch_ms_mean']['std']:.2f}",
            "50 images (ms)": f"{s['time_50_images_ms']['mean']:.1f}",
            "CV débit (%)": f"{s['throughput_ips']['cv_pct']:.1f}",
            "top-1": f"{v['top1_accuracy']:.0%}",
        }
        if "vs_reference" in v:
            row["accord vs eager"] = f"{v['vs_reference']['cifar_pred_agreement']:.0%}"
            row["max |Δlogit|"] = f"{v['vs_reference']['max_abs_diff']:.1e}"
        e = v.get("energy", {}).get("summary", {})
        if "device_energy_per_image_mj" in e:
            row["énergie (mJ/img)"] = f"{e['device_energy_per_image_mj']['mean']:.1f}"
        rows.append(row)
    try:
        from IPython.display import display
        display(pd.DataFrame(rows).set_index("variante"))
    except ImportError:
        print(pd.DataFrame(rows).set_index("variante").to_string())


def _to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and (o != o):   # NaN -> null
        return None
    return o


def save_results(result: dict, logits_by_variant: dict, out_dir: str = "results",
                 download: bool = True) -> str:
    os.makedirs(out_dir, exist_ok=True)
    pid = result["pipeline_id"]
    jpath = os.path.join(out_dir, f"{pid}.json")
    npath = os.path.join(out_dir, f"{pid}_logits.npz")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(result), f, indent=2, ensure_ascii=False)
    np.savez_compressed(npath, **{k: np.asarray(v, np.float32) for k, v in logits_by_variant.items()})
    print("Résultats sauvegardés :", jpath, "+", npath)
    if download and in_colab():
        from google.colab import files
        files.download(jpath)
        files.download(npath)
    return jpath
