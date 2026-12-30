"""Génère les 4 notebooks Colab à partir d'une source unique.

    python tools/build_notebooks.py

Chaque notebook embarque src/tp_utils.py via une cellule %%writefile : il est donc
autonome sur Colab (aucun fichier externe à téléverser) et les 4 pipelines partagent
exactement le même code de données / mesure.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
UTILS = (ROOT / "src" / "tp_utils.py").read_text(encoding="utf-8")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


# ----------------------------------------------------------------------------- communs
def install_cell(packages, tensorrt=False):
    pk = ", ".join(repr(p) for p in packages)
    trt = ""
    if tensorrt:
        trt = (
            "# TensorRT : roue pip correspondant à la version CUDA de PyTorch (cu12 / cu13)\n"
            "cu_major = torch.version.cuda.split('.')[0]\n"
            "pkgs.append(f'tensorrt-cu{cu_major}')\n"
        )
    return code(f"""
# Installation des dépendances (Colab fournit déjà torch, torchvision, numpy, pandas, matplotlib)
import subprocess, sys, torch
pkgs = [{pk}]
{trt}subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])
print('Installé :', pkgs)
""")


UTILS_MD = md("""
## 1. Code commun aux 4 pipelines

La cellule suivante écrit `tp_utils.py`, **identique dans les 4 notebooks** (source unique :
`src/tp_utils.py` du dépôt). Elle définit :

* la **configuration expérimentale** commune (`CONFIG`) : 50 images, batch de 10, 5 runs indépendants d'au moins 10 passages et 3 s chacun, chauffe ;
* le **chargement des 50 images** du jeu de *test* CIFAR-10 (les 5 premières de chaque classe) ;
* le **prétraitement** : redimensionnement bilinéaire 32×32 → 224×224 + normalisation ImageNet (mean/std du pré-entraînement) ;
* la **projection 1000 classes ImageNet → 10 classes CIFAR-10** (score d'une classe = max des logits ImageNet correspondants) ;
* les fonctions de **benchmark** (débit, latence), de **mesure d'énergie** (NVML / RAPL / CodeCarbon) et de **comparaison des prédictions**.
""")


def utils_cell():
    return code("%%writefile tp_utils.py\n" + UTILS)


def setup_cell(gpu: bool):
    if gpu:
        check = """
assert torch.cuda.is_available(), "Activer un GPU : Exécution > Modifier le type d'exécution > GPU (T4)"
DEVICE = 'cuda'
# FP32 strict pour la variante de référence : pas de TF32 (sans effet sur T4, utile sur Ampere+)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = True   # sélection automatique du meilleur algorithme cuDNN
"""
    else:
        check = """
DEVICE = 'cpu'
if torch.cuda.is_available():
    print("⚠️  Un GPU est présent : pour ce pipeline CPU, préférer un runtime Colab 'CPU'. Le calcul reste sur CPU.")
"""
    return code(f"""
import os, sys, json, time, importlib
import numpy as np, torch, matplotlib.pyplot as plt
import tp_utils; importlib.reload(tp_utils)
from tp_utils import *
{check}
set_seed()
N_THREADS = os.cpu_count()          # même nombre de threads pour tous les moteurs CPU
torch.set_num_threads(N_THREADS)
SYS = system_info(); SYS['n_threads_used'] = N_THREADS
print(json.dumps(SYS, indent=2, ensure_ascii=False))
print(json.dumps(CONFIG, indent=2, ensure_ascii=False))
""")


DATA_MD = md("""
## 2. Données : 50 images du test CIFAR-10 et prétraitement

Le prétraitement est fait **une seule fois, sur CPU, avant toute mesure** : les temps mesurés
ne contiennent que l'inférence. Les empreintes SHA-256 (images brutes et tenseur prétraité)
permettent de vérifier que les 4 notebooks utilisent exactement les mêmes entrées.
""")


def data_cell(pin: bool):
    return code(f"""
images, labels, test_idx = load_cifar10_subset()
x = preprocess(images)
batches = make_batches(x, CONFIG['batch_size'], pin={pin})
FP = data_fingerprint(images, x)
print('Indices test CIFAR-10 :', test_idx.tolist())
print('Empreintes :', FP)
print(f"{{len(batches)}} batchs de {{CONFIG['batch_size']}} images, tenseur {{tuple(x.shape)}}")

fig, axes = plt.subplots(5, 10, figsize=(12, 6.5))
for ax, img, lab in zip(axes.flat, images, labels):
    ax.imshow(img); ax.set_title(CIFAR10_CLASSES[lab], fontsize=7); ax.axis('off')
plt.suptitle('Les 50 images de test CIFAR-10 utilisées (32x32, avant prétraitement)')
plt.tight_layout(); plt.show()
""")


def eager_cell(gpu: bool):
    dev = "GPU" if gpu else "CPU"
    if gpu:
        fn = """
model_gpu = model.to('cuda').eval()

@torch.no_grad()
def infer_eager(b):
    # entrée CPU -> GPU, calcul, logits GPU -> CPU (le .cpu() synchronise)
    return model_gpu(b.to('cuda', non_blocking=True)).float().cpu().numpy()
"""
    else:
        fn = """
@torch.no_grad()
def infer_eager(b):
    return model(b).numpy()
"""
    return code(f"""
model, IMAGENET_CATEGORIES = load_resnet18()
{fn}
VARIANTS, LOGITS, PREP = {{}}, {{}}, {{}}
runs, logits_ref = benchmark(infer_eager, batches, labels, 'PyTorch eager {dev}')
energy = measure_energy(infer_eager, batches, use_gpu={gpu}, name='PyTorch eager {dev}')
VARIANTS['pytorch_eager_fp32'] = variant_result(runs, logits_ref, labels, energy=energy, role='reference',
    description='PyTorch eager {dev} FP32, sans optimisation (référence)')
LOGITS['pytorch_eager_fp32'] = logits_ref

# Quelques prédictions de la référence
P = predictions(logits_ref)
for i in range(0, 50, 5):
    print(f"img {{test_idx[i]:5d}} | vrai: {{CIFAR10_CLASSES[labels[i]]:10s}} | prédit: {{CIFAR10_CLASSES[P['cifar_pred'][i]]:10s}}"
          f" | top-1 ImageNet: {{IMAGENET_CATEGORIES[P['imagenet_top1'][i]]}}")
print(f"Top-1 accuracy (référence) : {{VARIANTS['pytorch_eager_fp32']['top1_accuracy']:.0%}}")
""")


def summary_cells(main_variant):
    return [
        md("""
## Synthèse du pipeline

Moyenne ± écart-type sur les runs indépendants. `CV` = coefficient de variation (écart-type / moyenne),
indicateur de stabilité. L'accord des prédictions et l'écart maximal des logits sont calculés
par rapport à la référence PyTorch eager FP32 de la même plateforme.
"""),
        code(f"""
print_variant_table(VARIANTS)

names = list(VARIANTS)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (metric, title) in zip(axes, [('throughput_ips', 'Débit (img/s)'),
                                      ('latency_batch_ms_mean', 'Latence par batch de 10 (ms)'),
                                      ('time_50_images_ms', 'Temps pour les 50 images (ms)')]):
    m = [VARIANTS[n]['summary'][metric]['mean'] for n in names]
    s = [VARIANTS[n]['summary'][metric]['std'] for n in names]
    ax.bar(names, m, yerr=s, capsize=5, color=['#9e9e9e' if n == 'pytorch_eager_fp32' else
                                                ('#1f77b4' if n == '{main_variant}' else '#7fb3e0') for n in names])
    for n_i, n in enumerate(names):   # points = runs individuels
        ax.scatter([n_i] * len(VARIANTS[n]['runs']), [r[metric] for r in VARIANTS[n]['runs']],
                   color='k', s=10, zorder=3)
    ax.set_title(title); ax.tick_params(axis='x', rotation=20)
plt.tight_layout(); plt.show()
"""),
    ]


def save_cell(pid, name, platform, main_variant, layers, versions_expr):
    return code(f"""
RESULT = {{
    'pipeline_id': '{pid}',
    'pipeline_name': '{name}',
    'platform': '{platform}',
    'main_variant': '{main_variant}',
    'layers': {layers!r},
    'config': CONFIG,
    'system': SYS,
    'versions': {versions_expr},
    'data': dict(FP, test_indices=test_idx.tolist(), labels=labels.tolist()),
    'preparation': PREP,
    'variants': VARIANTS,
}}
save_results(RESULT, LOGITS)   # écrit results/{pid}.json + _logits.npz (et les télécharge sur Colab)
""")


def notebook(cells, gpu: bool):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "toc_visible": True},
    }
    if gpu:
        nb.metadata["accelerator"] = "GPU"
        nb.metadata["colab"]["gpuType"] = "T4"
    return nb


# ======================================================================= Notebook 1
def nb1():
    pid, main = "cpu1_onnx_openvino", "openvino_fp32"
    layers = {"Haut niveau": "PyTorch (ResNet-18 pré-entraîné ImageNet)",
              "Format du modèle": "ONNX (opset 17/18, batch fixe 10)",
              "Middle level": "OpenVINO Runtime (transformations de graphe, fusion, sélection de kernels)",
              "Bas niveau": "Kernels CPU oneDNN (JIT AVX2/AVX-512)",
              "Matériel": "CPU Google Colab"}
    return notebook([
        md("""
# Pipeline CPU n°1 : PyTorch → ONNX → OpenVINO Runtime → CPU

| Couche | Composant |
|---|---|
| **Haut niveau** | PyTorch — ResNet-18 pré-entraîné sur ImageNet (`torchvision`, poids `IMAGENET1K_V1`) |
| **Format du modèle** | ONNX — graphe de calcul standardisé, indépendant du framework |
| **Middle level** | OpenVINO Runtime — lecture du graphe ONNX, transformations (fusion Conv+BN+ReLU, propagation de constantes, choix des layouts), compilation pour le CPU |
| **Bas niveau** | Kernels CPU optimisés **oneDNN** (convolutions JIT AVX2 / AVX-512) |
| **Matériel** | CPU de Google Colab |

**Exécution** : `Exécution > Modifier le type d'exécution > CPU`, puis `Exécution > Tout exécuter` (≈ 10 min).
À la fin, `results/cpu1_onnx_openvino.json` et `_logits.npz` sont téléchargés automatiquement :
les placer dans le dossier `results/` du dépôt pour le notebook de comparaison.

**Référence** : le même modèle exécuté en PyTorch *eager* sur le même CPU, avec le même protocole.
"""),
        install_cell(["openvino", "onnx", "onnxscript", "codecarbon", "nvidia-ml-py"]),
        UTILS_MD, utils_cell(),
        md("## Initialisation et informations système"), setup_cell(False),
        DATA_MD, data_cell(False),
        md("""
## 3. Référence : PyTorch eager sur CPU

Exécution opérateur par opérateur par l'interpréteur PyTorch (kernels ATen / oneDNN), sans
optimisation de graphe. Sert de base pour mesurer le gain du pipeline et vérifier les prédictions.
"""),
        eager_cell(False),
        md("""
## 4. Haut niveau → Format : export ONNX

Le modèle PyTorch est converti en un graphe ONNX statique (batch fixe de 10). Les poids sont
embarqués dans le fichier. Le graphe obtenu ne contient plus de code Python : c'est un
format d'échange que n'importe quel runtime (OpenVINO, TensorRT, ONNX Runtime…) peut lire.
"""),
        code("""
ONNX_PATH = 'resnet18_b10.onnx'
PREP['onnx'] = export_onnx(model, ONNX_PATH, CONFIG['batch_size'])
"""),
        md("""
## 5. Format → Middle level : OpenVINO Runtime

* `read_model` : conversion du graphe ONNX en représentation interne OpenVINO (IR) ;
* `compile_model(..., "CPU")` : le plugin CPU applique ses transformations (fusion Conv+BatchNorm+ReLU,
  fusion de l'addition résiduelle, choix des formats mémoire *blocked* `nChw8c/16c`) puis sélectionne
  pour chaque nœud la primitive **oneDNN** la plus rapide pour le jeu d'instructions du processeur.

On force la précision **FP32** (`INFERENCE_PRECISION_HINT=f32`) pour que la comparaison avec PyTorch
soit équitable (sinon OpenVINO peut passer en BF16 sur les CPU qui le supportent) et le même
nombre de threads que PyTorch. Le mode `LATENCY` correspond à une inférence synchrone batch par batch.
"""),
        code("""
import openvino as ov
from collections import Counter
core = ov.Core()
print('OpenVINO', ov.__version__, '|', core.get_property('CPU', 'FULL_DEVICE_NAME'))

t0 = time.perf_counter(); ov_model = core.read_model(ONNX_PATH); t_read = time.perf_counter() - t0
ov_config = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32', 'INFERENCE_NUM_THREADS': N_THREADS}
t0 = time.perf_counter(); compiled = core.compile_model(ov_model, 'CPU', ov_config); t_compile = time.perf_counter() - t0
infer_request = compiled.create_infer_request()

def infer_openvino(b):
    infer_request.infer({0: b.numpy()})
    return infer_request.get_output_tensor(0).data.copy()

PREP['openvino'] = {'read_model_s': t_read, 'compile_model_s': t_compile, 'version': ov.__version__,
                    'config': {k: str(v) for k, v in ov_config.items()}}
print(f'read_model : {t_read:.2f}s | compile_model : {t_compile:.2f}s')
"""),
        md("""
### Ce qu'OpenVINO a fait du graphe (fusion et kernels oneDNN)

Le *runtime model* est le graphe réellement exécuté. On compare son nombre de nœuds avec le graphe
ONNX, on liste les nœuds issus de la **fusion** de plusieurs opérateurs ONNX et les **primitives
oneDNN** choisies (`jit_avx512`, `brgconv_avx2`…), ce qui illustre la couche bas niveau.
"""),
        code("""
def rt(op, key):
    info = op.get_rt_info()
    if key not in info: return ''
    v = info[key]
    return v.astype(str) if hasattr(v, 'astype') else str(v)

rt_ops = compiled.get_runtime_model().get_ordered_ops()
compute = [op for op in rt_ops if rt(op, 'layerType') not in ('Input', 'Output', 'Parameter', 'Result', 'Const', 'Constant', 'Reshape', 'Reorder')]
n_reorder = sum(rt(op, 'layerType') in ('Reshape', 'Reorder') for op in rt_ops)
layer_types = Counter(rt(op, 'layerType') for op in compute)
primitives = Counter(rt(op, 'primitiveType') for op in compute)
fused = [(op.get_friendly_name(), rt(op, 'layerType'), rt(op, 'originalLayersNames')) for op in compute
         if ',' in rt(op, 'originalLayersNames')]
print(f"Graphe ONNX : {PREP['onnx']['n_nodes']} noeuds  ->  graphe exécuté OpenVINO : {len(compute)} noeuds de calcul (+ {n_reorder} Reshape/Reorder de mise en forme mémoire)")
print('Types de couches exécutées :', dict(layer_types))
print('Primitives bas niveau (oneDNN) :', dict(primitives))
print(f'{len(fused)} noeuds résultent de la fusion de plusieurs opérateurs ONNX, exemples :')
for name, lt, orig in fused[:6]:
    print(f'  [{lt}] <- {orig}')
PREP['openvino']['graph'] = {'onnx_nodes': PREP['onnx']['n_nodes'], 'runtime_compute_nodes': len(compute),
                             'layer_types': dict(layer_types), 'primitives': dict(primitives), 'n_fused_nodes': len(fused)}
"""),
        md("## 6. Mesures du pipeline ONNX → OpenVINO (même protocole que la référence)"),
        code("""
runs, logits_ov = benchmark(infer_openvino, batches, labels, 'OpenVINO FP32')
energy = measure_energy(infer_openvino, batches, use_gpu=False, name='OpenVINO FP32')
VARIANTS['openvino_fp32'] = variant_result(runs, logits_ov, labels, ref_logits=logits_ref, energy=energy,
    role='main', description='ONNX -> OpenVINO Runtime CPU (FP32, LATENCY)')
LOGITS['openvino_fp32'] = logits_ov
print('Comparaison avec PyTorch eager :', VARIANTS['openvino_fp32']['vs_reference'])
"""),
        *summary_cells(main),
        md("## 7. Sauvegarde des résultats"),
        save_cell(pid, "CPU n°1 : PyTorch → ONNX → OpenVINO → CPU", "CPU", main, layers,
                  "{'torch': torch.__version__, 'openvino': ov.__version__, "
                  "'onnx': __import__('onnx').__version__}"),
    ], gpu=False)


# ======================================================================= Notebook 2
def nb2():
    pid, main = "cpu2_torch_compile", "torch_compile_inductor_fp32"
    layers = {"Haut niveau": "PyTorch (ResNet-18 pré-entraîné ImageNet)",
              "Format du modèle": "Graphe FX capturé par TorchDynamo (torch.compile) / graphe TorchScript",
              "Middle level": "TorchInductor (freezing, fusion, génération de code C++/OpenMP) / optimiseur TorchScript",
              "Bas niveau": "Kernels C++ vectorisés générés + convolutions oneDNN (mkldnn)",
              "Matériel": "CPU Google Colab"}
    return notebook([
        md("""
# Pipeline CPU n°2 : PyTorch → TorchScript / torch.compile → CPU

| Couche | Composant |
|---|---|
| **Haut niveau** | PyTorch — ResNet-18 pré-entraîné sur ImageNet |
| **Format du modèle** | Graphe de calcul PyTorch 2 : graphe **FX** capturé par TorchDynamo (`torch.compile`) ; variante : graphe **TorchScript** (`torch.jit.trace`) |
| **Middle level** | **TorchInductor** : *freezing* des poids (constant folding, fusion Conv+BN), fusion des opérations élément par élément, génération de code ; variante : `torch.jit.freeze` + `optimize_for_inference` |
| **Bas niveau** | Kernels C++/OpenMP vectorisés générés par Inductor + convolutions **oneDNN** (mkldnn) |
| **Matériel** | CPU de Google Colab |

Pipeline principal : **`torch.compile` (Inductor)**. La variante **TorchScript** est aussi mesurée car
l'énoncé autorise les deux et elle illustre l'ancienne génération de compilation PyTorch.

**Exécution** : runtime **CPU**, `Tout exécuter` (≈ 12 min, dont la compilation).
"""),
        install_cell(["codecarbon", "nvidia-ml-py"]),
        UTILS_MD, utils_cell(),
        md("## Initialisation et informations système"), setup_cell(False),
        DATA_MD, data_cell(False),
        md("## 3. Référence : PyTorch eager sur CPU"), eager_cell(False),
        md("""
## 4. Variante TorchScript : `trace` → `freeze` → `optimize_for_inference`

* `torch.jit.trace` enregistre les opérations exécutées sur un exemple → graphe TorchScript (format sérialisable) ;
* `torch.jit.freeze` transforme les poids en constantes et plie les BatchNorm dans les convolutions ;
* `optimize_for_inference` applique des passes CPU supplémentaires (conversion vers les convolutions oneDNN/MKLDNN).
"""),
        code("""
def count_ts_nodes(graph):
    from collections import Counter
    return Counter(n.kind() for n in graph.nodes())

try:
    with torch.no_grad():
        t0 = time.perf_counter()
        ts = torch.jit.trace(model, batches[0])
        nodes_traced = count_ts_nodes(ts.inlined_graph)
        ts = torch.jit.freeze(ts.eval())
        try:
            ts = torch.jit.optimize_for_inference(ts)
        except Exception as e:
            print('optimize_for_inference indisponible :', e)
        for _ in range(3): ts(batches[0])        # le profilage JIT optimise lors des premiers appels
        t_ts = time.perf_counter() - t0
    nodes_opt = count_ts_nodes(ts.graph_for(batches[0]) if hasattr(ts, 'graph_for') else ts.graph)
    print(f'TorchScript prêt en {t_ts:.1f}s')
    print('Graphe tracé   :', sum(nodes_traced.values()), 'noeuds', dict(nodes_traced.most_common(6)))
    print('Graphe optimisé:', sum(nodes_opt.values()), 'noeuds', dict(nodes_opt.most_common(6)))
    PREP['torchscript'] = {'prepare_s': t_ts, 'nodes_traced': sum(nodes_traced.values()),
                           'nodes_optimized': sum(nodes_opt.values()), 'optimized_ops': dict(nodes_opt.most_common(10))}

    @torch.no_grad()
    def infer_ts(b):
        return ts(b).numpy()

    runs, logits_ts = benchmark(infer_ts, batches, labels, 'TorchScript CPU')
    energy = measure_energy(infer_ts, batches, use_gpu=False, name='TorchScript CPU')
    VARIANTS['torchscript_fp32'] = variant_result(runs, logits_ts, labels, ref_logits=logits_ref, energy=energy,
        description='torch.jit.trace + freeze + optimize_for_inference (FP32)')
    LOGITS['torchscript_fp32'] = logits_ts
except Exception as e:
    print('⚠️ TorchScript indisponible dans cette version de PyTorch :', e)
"""),
        md("""
## 5. Pipeline principal : `torch.compile` (TorchDynamo + TorchInductor)

1. **TorchDynamo** capture le code Python du modèle en un graphe **FX** (format) ;
2. **AOTAutograd** le décompose en opérateurs ATen de base ;
3. **TorchInductor** (middle level), avec `freezing=True`, plie les poids constants (fusion Conv+BN),
   pré-formate les poids pour oneDNN, fusionne les opérations élément par élément (ReLU, addition résiduelle…)
   et **génère du code C++/OpenMP vectorisé** compilé à la volée (bas niveau).

Le premier appel déclenche la compilation : son temps est mesuré séparément (coût de démarrage à froid).
"""),
        code("""
import torch._dynamo, torch._inductor.config as inductor_config
inductor_config.freezing = True

expl = torch._dynamo.explain(model)(batches[0])
print(f'TorchDynamo : {expl.graph_count} graphe(s), {expl.graph_break_count} rupture(s) de graphe, {expl.op_count} opérations capturées')

torch._dynamo.reset()
compiled = torch.compile(model, backend='inductor', dynamic=False)
with torch.no_grad():
    t0 = time.perf_counter(); compiled(batches[0]); t_first = time.perf_counter() - t0
    t0 = time.perf_counter(); compiled(batches[0]); t_second = time.perf_counter() - t0
print(f'1er appel (compilation incluse) : {t_first:.1f}s | 2e appel : {t_second*1000:.1f} ms')
PREP['torch_compile'] = {'backend': 'inductor', 'freezing': True, 'first_call_s': t_first,
                         'graph_count': expl.graph_count, 'graph_breaks': expl.graph_break_count, 'op_count': expl.op_count}

@torch.no_grad()
def infer_compiled(b):
    return compiled(b).numpy()
"""),
        md("## 6. Mesures du pipeline torch.compile (même protocole)"),
        code("""
runs, logits_c = benchmark(infer_compiled, batches, labels, 'torch.compile CPU')
energy = measure_energy(infer_compiled, batches, use_gpu=False, name='torch.compile CPU')
VARIANTS['torch_compile_inductor_fp32'] = variant_result(runs, logits_c, labels, ref_logits=logits_ref, energy=energy,
    role='main', description='torch.compile, backend Inductor, freezing (FP32)')
LOGITS['torch_compile_inductor_fp32'] = logits_c
print('Comparaison avec PyTorch eager :', VARIANTS['torch_compile_inductor_fp32']['vs_reference'])
"""),
        *summary_cells(main),
        md("## 7. Sauvegarde des résultats"),
        save_cell(pid, "CPU n°2 : PyTorch → TorchScript / torch.compile → CPU", "CPU", main, layers,
                  "{'torch': torch.__version__}"),
    ], gpu=False)


# ======================================================================= Notebook 3
def nb3():
    pid, main = "gpu1_onnx_tensorrt", "tensorrt_fp32"
    layers = {"Haut niveau": "PyTorch (ResNet-18 pré-entraîné ImageNet)",
              "Format du modèle": "ONNX (opset 17/18, batch fixe 10)",
              "Middle level": "TensorRT (fusion de couches, auto-tuning des tactiques, FP32 / FP16)",
              "Bas niveau": "CUDA + kernels cuDNN/cuBLAS/TensorRT (Tensor Cores en FP16)",
              "Matériel": "GPU Google Colab (NVIDIA T4)"}
    return notebook([
        md("""
# Pipeline GPU n°1 : PyTorch → ONNX → TensorRT → CUDA/cuDNN → GPU

| Couche | Composant |
|---|---|
| **Haut niveau** | PyTorch — ResNet-18 pré-entraîné sur ImageNet |
| **Format du modèle** | ONNX (batch fixe de 10) |
| **Middle level** | **TensorRT** : parsing ONNX, fusion de couches (Conv+BN+ReLU, addition résiduelle), élimination des copies, *auto-tuning* (benchmark de plusieurs kernels par couche), précision FP32 ou **FP16** |
| **Bas niveau** | **CUDA** + kernels cuDNN / cuBLAS / TensorRT (Tensor Cores en FP16) |
| **Matériel** | GPU de Google Colab (NVIDIA T4) |

Le moteur **FP32** est le pipeline principal (comparaison équitable avec les autres pipelines) ;
le moteur **FP16** est mesuré en variante (« éventuellement précision FP16 » de l'énoncé).

**Exécution** : `Exécution > Modifier le type d'exécution > GPU T4`, puis `Tout exécuter` (≈ 10 min).
"""),
        install_cell(["onnx", "onnxscript", "codecarbon", "nvidia-ml-py"], tensorrt=True),
        UTILS_MD, utils_cell(),
        md("## Initialisation et informations système"), setup_cell(True),
        DATA_MD, data_cell(True),
        md("""
## 3. Référence : PyTorch eager sur GPU

Toutes les variantes GPU reçoivent les **mêmes batchs en mémoire hôte épinglée** (*pinned*) et
renvoient les logits en mémoire hôte : les temps incluent donc les transferts CPU↔GPU, ce qui
correspond à une inférence réelle de bout en bout. Le coût seul de ces transferts est mesuré à part.
"""),
        eager_cell(True),
        code("PREP['transfer'] = measure_transfer(batches)"),
        md("## 4. Haut niveau → Format : export ONNX"),
        code("""
ONNX_PATH = 'resnet18_b10.onnx'
PREP['onnx'] = export_onnx(model.cpu(), ONNX_PATH, CONFIG['batch_size'])

# Version FP16 du graphe (poids et calculs en demi-précision, entrée/sortie FP32 via des Cast).
# Nécessaire avec TensorRT >= 11 ("strongly typed" : la précision vient des types du graphe ONNX).
import copy
class FP16Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = copy.deepcopy(m).half()
    def forward(self, x):
        return self.m(x.half()).float()
ONNX_FP16_PATH = 'resnet18_b10_fp16.onnx'
PREP['onnx_fp16'] = export_onnx(FP16Wrapper(model.cpu()), ONNX_FP16_PATH, CONFIG['batch_size'])
model.to('cuda')
"""),
        md("""
## 5. Format → Middle level : construction des moteurs TensorRT

`build_serialized_network` parse le graphe ONNX puis **optimise pour le GPU présent** :
fusion verticale/horizontale des couches, choix du format mémoire et **auto-tuning** :
pour chaque couche, plusieurs implémentations (*tactiques* cuDNN / cuBLAS / kernels TensorRT) sont
chronométrées et la plus rapide est retenue. Le moteur obtenu est spécifique à ce GPU et à cette version.

* **FP32** : TF32 désactivé → calcul FP32 strict, comparable à PyTorch ;
* **FP16** : construit à partir du graphe ONNX FP16 (et du drapeau `FP16` sous TensorRT 10) →
  kernels demi-précision sur Tensor Cores. Depuis TensorRT 11, les réseaux sont *strongly typed* :
  la précision est imposée par les types du graphe et non plus par un drapeau du builder.
"""),
        code("""
import tensorrt as trt
print('TensorRT', trt.__version__)
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine(onnx_path, fp16=False, workspace_gb=2):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(0)              # TensorRT 10 : batch explicite par défaut
    parser = trt.OnnxParser(network, TRT_LOGGER)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED   # pour inspecter les fusions
    if fp16 and hasattr(trt.BuilderFlag, 'FP16'):   # TensorRT 10 : autoriser les kernels FP16
        config.set_flag(trt.BuilderFlag.FP16)
    if not fp16 and hasattr(trt.BuilderFlag, 'TF32'):
        config.clear_flag(trt.BuilderFlag.TF32)        # FP32 strict
    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    t_build = time.perf_counter() - t0
    if serialized is None:
        raise RuntimeError('Échec de la construction du moteur TensorRT')
    engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(serialized)
    return engine, t_build, serialized.nbytes

engines = {}
for prec in ['fp32', 'fp16']:
    engine, t_build, size = build_engine(ONNX_FP16_PATH if prec == 'fp16' else ONNX_PATH, fp16=(prec == 'fp16'))
    engines[prec] = engine
    PREP[f'tensorrt_{prec}'] = {'build_s': t_build, 'engine_mb': size / 1e6, 'version': trt.__version__}
    print(f'Moteur {prec.upper()} construit en {t_build:.1f}s ({size/1e6:.1f} Mo)')
"""),
        md("""
### Inspection des moteurs : fusion de couches et kernels CUDA retenus

Chaque *couche* d'un moteur TensorRT peut regrouper plusieurs opérateurs ONNX (ex. `Conv + BatchNorm + Relu`).
Le nom de la *tactique* indique le kernel CUDA choisi (cuDNN, `xmma`/`sm75_…` pour les Tensor Cores…).
"""),
        code("""
from collections import Counter
def inspect_engine(engine, name):
    insp = engine.create_engine_inspector()
    info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info['Layers']
    types = Counter(l.get('LayerType', '?') for l in layers if isinstance(l, dict))
    tactics = Counter((l.get('TacticName') or '').split('_')[0] for l in layers if isinstance(l, dict) and l.get('TacticName'))
    print(f"[{name}] graphe ONNX : {PREP['onnx']['n_nodes']} noeuds -> moteur TensorRT : {len(layers)} couches")
    print('  types de couches :', dict(types))
    print('  familles de kernels :', dict(tactics.most_common(8)))
    for l in layers[:4]:
        if isinstance(l, dict):
            print('  ex. :', l.get('Name'), '|', l.get('TacticName'))
    return {'onnx_nodes': PREP['onnx']['n_nodes'], 'engine_layers': len(layers), 'layer_types': dict(types),
            'kernel_families': dict(tactics.most_common(10))}

for prec, engine in engines.items():
    PREP[f'tensorrt_{prec}']['graph'] = inspect_engine(engine, prec.upper())
"""),
        md("""
### Exécution : contexte TensorRT et tampons CUDA

Les tampons d'entrée/sortie sont alloués une fois sur le GPU (tenseurs PyTorch utilisés comme
simple mémoire CUDA). Pour chaque batch : copie hôte→GPU, `execute_async_v3` sur un *stream* CUDA,
copie GPU→hôte, synchronisation.
"""),
        code("""
TRT2TORCH = {trt.float32: torch.float32, trt.float16: torch.float16}

def make_trt_infer(engine):
    ctx = engine.create_execution_context()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    inp = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
    out = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
    d_in = torch.empty(tuple(engine.get_tensor_shape(inp)), dtype=TRT2TORCH[engine.get_tensor_dtype(inp)], device='cuda')
    d_out = torch.empty(tuple(engine.get_tensor_shape(out)), dtype=TRT2TORCH[engine.get_tensor_dtype(out)], device='cuda')
    ctx.set_tensor_address(inp, d_in.data_ptr()); ctx.set_tensor_address(out, d_out.data_ptr())
    stream = torch.cuda.Stream()
    def infer(b):
        with torch.cuda.stream(stream):
            d_in.copy_(b, non_blocking=True)
            ctx.execute_async_v3(stream.cuda_stream)
            res = d_out.float().cpu()
        stream.synchronize()
        return res.numpy()
    infer.ctx = ctx   # garder le contexte en vie
    return infer

trt_infer = {prec: make_trt_infer(e) for prec, e in engines.items()}
"""),
        md("## 6. Mesures des moteurs TensorRT (même protocole)"),
        code("""
for prec in ['fp32', 'fp16']:
    name = f'tensorrt_{prec}'
    runs, lg = benchmark(trt_infer[prec], batches, labels, f'TensorRT {prec.upper()}')
    energy = measure_energy(trt_infer[prec], batches, use_gpu=True, name=f'TensorRT {prec.upper()}')
    VARIANTS[name] = variant_result(runs, lg, labels, ref_logits=logits_ref, energy=energy,
        role='main' if prec == 'fp32' else 'variant', precision=prec,
        description=f'ONNX -> TensorRT {prec.upper()} -> CUDA/cuDNN')
    LOGITS[name] = lg
    print(name, 'vs PyTorch eager :', VARIANTS[name]['vs_reference'])
"""),
        *summary_cells(main),
        md("## 7. Sauvegarde des résultats"),
        save_cell(pid, "GPU n°1 : PyTorch → ONNX → TensorRT → CUDA/cuDNN → GPU", "GPU", main, layers,
                  "{'torch': torch.__version__, 'tensorrt': trt.__version__, "
                  "'onnx': __import__('onnx').__version__, 'cuda': torch.version.cuda}"),
    ], gpu=True)


# ======================================================================= Notebook 4
def nb4():
    pid, main = "gpu2_torch_compile", "torch_compile_inductor_fp32"
    layers = {"Haut niveau": "PyTorch (ResNet-18 pré-entraîné ImageNet)",
              "Format du modèle": "Graphe FX (TorchDynamo) / graphe TorchScript",
              "Middle level": "TorchInductor (fusion, kernels Triton auto-tunés, CUDA Graphs)",
              "Bas niveau": "CUDA : kernels Triton générés + cuDNN/cuBLAS",
              "Matériel": "GPU Google Colab (NVIDIA T4)"}
    return notebook([
        md("""
# Pipeline GPU n°2 : PyTorch → torch.compile / TorchScript → CUDA → GPU

| Couche | Composant |
|---|---|
| **Haut niveau** | PyTorch — ResNet-18 pré-entraîné sur ImageNet |
| **Format du modèle** | Graphe **FX** capturé par TorchDynamo (`torch.compile`) ; variante : graphe **TorchScript** |
| **Middle level** | **TorchInductor**, mode `max-autotune` : fusion des opérations, génération de kernels **Triton** auto-tunés, **CUDA Graphs** (suppression du coût de lancement des kernels) |
| **Bas niveau** | **CUDA** : kernels Triton générés + convolutions cuDNN / GEMM cuBLAS |
| **Matériel** | GPU de Google Colab (NVIDIA T4) |

Pipeline principal : `torch.compile` FP32. Variantes : TorchScript FP32 et `torch.compile` FP16
(pour comparer avec TensorRT FP16).

**Exécution** : runtime **GPU T4**, `Tout exécuter` (≈ 15 min : la compilation `max-autotune` est longue).
"""),
        install_cell(["codecarbon", "nvidia-ml-py"]),
        UTILS_MD, utils_cell(),
        md("## Initialisation et informations système"), setup_cell(True),
        DATA_MD, data_cell(True),
        md("""
## 3. Référence : PyTorch eager sur GPU

Mêmes conventions que le pipeline TensorRT : entrées en mémoire hôte épinglée, logits renvoyés
sur l'hôte, temps de bout en bout (transferts inclus).
"""),
        eager_cell(True),
        code("PREP['transfer'] = measure_transfer(batches)"),
        md("""
## 4. Variante TorchScript sur GPU : `trace` → `freeze`

`torch.jit.freeze` plie les BatchNorm dans les convolutions et fige les poids ; l'exécuteur
TorchScript (profilage + fuser NVFuser/NNC selon la version) peut fusionner certaines opérations.
"""),
        code("""
try:
    with torch.no_grad():
        t0 = time.perf_counter()
        ts = torch.jit.freeze(torch.jit.trace(model_gpu, batches[0].cuda()).eval())
        for _ in range(3): ts(batches[0].cuda())
        torch.cuda.synchronize(); t_ts = time.perf_counter() - t0
    PREP['torchscript'] = {'prepare_s': t_ts}
    print(f'TorchScript prêt en {t_ts:.1f}s')

    @torch.no_grad()
    def infer_ts(b):
        return ts(b.to('cuda', non_blocking=True)).float().cpu().numpy()

    runs, lg = benchmark(infer_ts, batches, labels, 'TorchScript GPU')
    energy = measure_energy(infer_ts, batches, use_gpu=True, name='TorchScript GPU')
    VARIANTS['torchscript_fp32'] = variant_result(runs, lg, labels, ref_logits=logits_ref, energy=energy,
        description='torch.jit.trace + freeze sur GPU (FP32)')
    LOGITS['torchscript_fp32'] = lg
except Exception as e:
    print('⚠️ TorchScript indisponible dans cette version de PyTorch :', e)
"""),
        md("""
## 5. Pipeline principal : `torch.compile(mode="max-autotune")`

* **TorchDynamo** capture le graphe FX, **AOTAutograd** le réduit aux opérateurs ATen ;
* **TorchInductor** fusionne les opérations (BN+ReLU+addition…), génère des kernels **Triton**,
  compare (*autotune*) ses propres kernels de convolution/GEMM avec cuDNN/cuBLAS et garde le meilleur ;
* les **CUDA Graphs** enregistrent la séquence de kernels et la rejouent en un seul lancement.

Le premier appel (compilation + autotuning) est chronométré à part.
`COMPILE_MODE` peut être passé à `"reduce-overhead"` si la compilation est trop longue.
"""),
        code("""
import torch._dynamo
COMPILE_MODE = 'max-autotune'

expl = torch._dynamo.explain(model_gpu)(batches[0].cuda())
print(f'TorchDynamo : {expl.graph_count} graphe(s), {expl.graph_break_count} rupture(s), {expl.op_count} opérations')

def compile_variant(m, half=False):
    torch._dynamo.reset()
    c = torch.compile(m, mode=COMPILE_MODE, dynamic=False)
    def infer(b):
        with torch.no_grad():
            xb = b.to('cuda', non_blocking=True)
            if half: xb = xb.half()
            return c(xb).float().cpu().numpy()
    t0 = time.perf_counter(); infer(batches[0]); t_first = time.perf_counter() - t0
    for b in batches: infer(b)
    return infer, t_first

infer_c32, t_first = compile_variant(model_gpu)
PREP['torch_compile_fp32'] = {'mode': COMPILE_MODE, 'first_call_s': t_first, 'graph_count': expl.graph_count,
                              'graph_breaks': expl.graph_break_count, 'op_count': expl.op_count}
print(f'torch.compile FP32 : 1er appel (compilation + autotune) {t_first:.1f}s')
"""),
        md("## 6. Mesures de torch.compile FP32 (même protocole)"),
        code("""
runs, lg = benchmark(infer_c32, batches, labels, 'torch.compile GPU FP32')
energy = measure_energy(infer_c32, batches, use_gpu=True, name='torch.compile GPU FP32')
VARIANTS['torch_compile_inductor_fp32'] = variant_result(runs, lg, labels, ref_logits=logits_ref, energy=energy,
    role='main', description=f'torch.compile mode={COMPILE_MODE}, Inductor/Triton (FP32)')
LOGITS['torch_compile_inductor_fp32'] = lg
print('vs PyTorch eager :', VARIANTS['torch_compile_inductor_fp32']['vs_reference'])
"""),
        md("""
## 7. Variante torch.compile FP16

Modèle converti en demi-précision (`.half()`), entrée convertie sur le GPU après le transfert
(même volume de données transférées que les autres variantes). Comparable au moteur TensorRT FP16.
"""),
        code("""
import copy
model_half = copy.deepcopy(model_gpu).half().eval()
infer_c16, t_first16 = compile_variant(model_half, half=True)
PREP['torch_compile_fp16'] = {'mode': COMPILE_MODE, 'first_call_s': t_first16}
print(f'torch.compile FP16 : 1er appel {t_first16:.1f}s')
runs, lg = benchmark(infer_c16, batches, labels, 'torch.compile GPU FP16')
energy = measure_energy(infer_c16, batches, use_gpu=True, name='torch.compile GPU FP16')
VARIANTS['torch_compile_inductor_fp16'] = variant_result(runs, lg, labels, ref_logits=logits_ref, energy=energy,
    precision='fp16', description=f'torch.compile mode={COMPILE_MODE}, modèle FP16')
LOGITS['torch_compile_inductor_fp16'] = lg
print('vs PyTorch eager :', VARIANTS['torch_compile_inductor_fp16']['vs_reference'])
"""),
        *summary_cells(main),
        md("## 8. Sauvegarde des résultats"),
        save_cell(pid, "GPU n°2 : PyTorch → torch.compile / TorchScript → CUDA → GPU", "GPU", main, layers,
                  "{'torch': torch.__version__, 'cuda': torch.version.cuda, "
                  "'triton': __import__('triton').__version__}"),
    ], gpu=True)


# ======================================================================= Notebook 5
def nb5():
    compare_src = (ROOT / "src" / "compare.py").read_text(encoding="utf-8")
    fig = lambda f, txt: [code(f"from IPython.display import Image, display\ndisplay(Image(f'{{FIGURES_DIR}}/{f}.png'))"), md(txt)]
    return notebook([
        md("""
# Comparaison des 4 pipelines de déploiement

Ce notebook agrège les fichiers `results/*.json` / `*_logits.npz` produits par les notebooks 01 à 04
et génère les graphiques du rapport (`figures/`) ainsi que les tableaux statistiques (`results/*.csv`).

* **En local** (dépôt cloné) : lancer depuis le dossier `notebooks/` ou la racine du dépôt.
* **Sur Colab** : téléverser les 8 fichiers de résultats quand la cellule le demande, ou cloner le dépôt.
* `RESULTS_SET = 'colab'` (mesures officielles) ou `'local'` (validation sur une machine personnelle).
"""),
        code("""
import os, sys, glob
# Jeu de résultats à analyser : 'colab' (mesures officielles Google Colab) ou 'local' (validation sur PC)
RESULTS_SET = 'colab'
# Se placer à la racine du dépôt si on est dans notebooks/
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
RESULTS_DIR, FIGURES_DIR = f'results/{RESULTS_SET}', f'figures/{RESULTS_SET}'
os.makedirs(RESULTS_DIR, exist_ok=True)
if len(glob.glob(f'{RESULTS_DIR}/*.json')) < 4:
    try:
        from google.colab import files
        print('Téléverser les fichiers *.json et *_logits.npz produits par les 4 notebooks')
        for name, data in files.upload().items():
            open(os.path.join(RESULTS_DIR, name), 'wb').write(data)
    except ImportError:
        pass
print(sorted(os.listdir(RESULTS_DIR)))
"""),
        md("Le module d'analyse (source : `src/compare.py`) :"),
        code("%%writefile compare.py\n" + compare_src),
        code("""
import importlib, compare; importlib.reload(compare)
import pandas as pd
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)
res, logits = compare.make_all(RESULTS_DIR, FIGURES_DIR, show=False)
inputs_df, same = compare.check_same_inputs(res)
inputs_df
"""),
        md("## Tableau récapitulatif (toutes les variantes)"),
        code("compare.summary_table(res, mains_only=False).round(3)"),
        md("## Statistiques par indicateur : moyenne, écart-type, min, max, CV"),
        code("""
for m, t in [('throughput_ips', 'Débit (img/s)'), ('latency_batch_ms_mean', 'Latence par batch (ms)'),
             ('time_50_images_ms', 'Temps pour 50 images (ms)')]:
    print('\\n==', t); display(compare.stats_table(res, m, mains_only=False).round(3))
"""),
        md("## Graphiques"),
        *fig("fig1_performances_pipelines", "**Fig. 1** — Débit, latence et temps des 50 images des 4 pipelines principaux (tirets gris : PyTorch eager sur le même matériel)."),
        *fig("fig2_debit_toutes_variantes", "**Fig. 2** — Débit de toutes les variantes mesurées, par plateforme."),
        *fig("fig10_latence_toutes_variantes", "**Fig. 3** — Latence par batch de toutes les variantes."),
        *fig("fig3_acceleration_vs_eager", "**Fig. 4** — Accélération par rapport à PyTorch eager."),
        *fig("fig4_precision_top1", "**Fig. 5** — Précision Top-1 et accord des prédictions avec la référence."),
        *fig("fig8_accord_predictions", "**Fig. 6** — Accord des prédictions et écart des logits entre toutes les variantes."),
        *fig("fig5_energie", "**Fig. 7** — Énergie par image et puissance moyenne."),
        *fig("fig6_variabilite", "**Fig. 8** — Stabilité des mesures entre runs indépendants."),
        *fig("fig7_latence_distribution", "**Fig. 9** — Dispersion de la latence au sein des runs."),
        *fig("fig9_cout_preparation", "**Fig. 10** — Coût de préparation (export, compilation, construction du moteur)."),
        md("L'analyse détaillée de ces graphiques se trouve dans le rapport (`report/Rapport_TP_Deployment_Pipelines.pdf`)."),
    ], gpu=False)


if __name__ == "__main__":
    out = ROOT / "notebooks"
    out.mkdir(exist_ok=True)
    for fname, builder in [("01_CPU_PyTorch_ONNX_OpenVINO.ipynb", nb1),
                           ("02_CPU_PyTorch_TorchScript_TorchCompile.ipynb", nb2),
                           ("03_GPU_PyTorch_ONNX_TensorRT.ipynb", nb3),
                           ("04_GPU_PyTorch_TorchCompile_CUDA.ipynb", nb4),
                           ("05_Comparaison_Resultats.ipynb", nb5)]:
        nb = builder()
        nbf.validate(nb)
        nbf.write(nb, out / fname)
        print("écrit", out / fname)
