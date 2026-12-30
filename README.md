# TP — Chaînes de déploiement d'un modèle d'IA (CPU / GPU)

Comparaison expérimentale de **quatre chaînes de déploiement** d'un même modèle **ResNet-18
pré-entraîné sur ImageNet**, appliqué à **50 images du jeu de test CIFAR-10** :

| # | Plateforme | Chaîne (Haut niveau → Format → Middle level → Bas niveau → Matériel) | Notebook | Colab |
|---|---|---|---|---|
| 1 | CPU | PyTorch → **ONNX** → **OpenVINO Runtime** → oneDNN → CPU | [01_CPU_PyTorch_ONNX_OpenVINO.ipynb](notebooks/01_CPU_PyTorch_ONNX_OpenVINO.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moundirjorio/TP-Deployment-Pipelines/blob/main/notebooks/01_CPU_PyTorch_ONNX_OpenVINO.ipynb) |
| 2 | CPU | PyTorch → **TorchScript / torch.compile (Inductor)** → kernels C++/oneDNN → CPU | [02_CPU_PyTorch_TorchScript_TorchCompile.ipynb](notebooks/02_CPU_PyTorch_TorchScript_TorchCompile.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moundirjorio/TP-Deployment-Pipelines/blob/main/notebooks/02_CPU_PyTorch_TorchScript_TorchCompile.ipynb) |
| 3 | GPU | PyTorch → **ONNX** → **TensorRT** (FP32 / FP16) → CUDA/cuDNN → GPU | [03_GPU_PyTorch_ONNX_TensorRT.ipynb](notebooks/03_GPU_PyTorch_ONNX_TensorRT.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moundirjorio/TP-Deployment-Pipelines/blob/main/notebooks/03_GPU_PyTorch_ONNX_TensorRT.ipynb) |
| 4 | GPU | PyTorch → **torch.compile (Inductor/Triton) / TorchScript** → CUDA → GPU | [04_GPU_PyTorch_TorchCompile_CUDA.ipynb](notebooks/04_GPU_PyTorch_TorchCompile_CUDA.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moundirjorio/TP-Deployment-Pipelines/blob/main/notebooks/04_GPU_PyTorch_TorchCompile_CUDA.ipynb) |
| — | — | Agrégation des résultats, statistiques et graphiques | [05_Comparaison_Resultats.ipynb](notebooks/05_Comparaison_Resultats.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/moundirjorio/TP-Deployment-Pipelines/blob/main/notebooks/05_Comparaison_Resultats.ipynb) |

Indicateurs mesurés pour chaque pipeline (et pour une référence **PyTorch eager** sur le même matériel) :
débit (images/s), latence (par batch, p50/p95, par image, temps des 50 images), précision Top-1,
accord des prédictions entre pipelines, puissance et énergie par image. Chaque indicateur est
répété sur **5 runs indépendants** : moyenne, écart-type, min, max, coefficient de variation.

📄 **Rapport technique** : [report/Rapport_TP_Deployment_Pipelines.pdf](report/Rapport_TP_Deployment_Pipelines.pdf)
(source Markdown : [report/rapport.md](report/rapport.md))

---

## Organisation du dépôt

```
├── notebooks/
│   ├── 01_CPU_PyTorch_ONNX_OpenVINO.ipynb          pipeline CPU n°1
│   ├── 02_CPU_PyTorch_TorchScript_TorchCompile.ipynb pipeline CPU n°2
│   ├── 03_GPU_PyTorch_ONNX_TensorRT.ipynb           pipeline GPU n°1
│   ├── 04_GPU_PyTorch_TorchCompile_CUDA.ipynb       pipeline GPU n°2
│   ├── 05_Comparaison_Resultats.ipynb               comparaison + graphiques
│   └── executed_local/                              exécutions de validation (sorties incluses)
├── src/
│   ├── tp_utils.py      code commun (données, prétraitement, benchmark, énergie) — embarqué dans chaque notebook
│   └── compare.py       agrégation des résultats et génération des figures
├── results/
│   ├── colab/           résultats officiels (JSON + logits .npz) produits sur Google Colab
│   └── local/           résultats de validation sur machine personnelle
├── figures/             graphiques générés (un dossier par jeu de résultats)
├── report/
│   ├── sections/*.md    sources du rapport
│   ├── build_report.py  Markdown → HTML → PDF
│   └── Rapport_TP_Deployment_Pipelines.pdf
└── tools/build_notebooks.py   génère les 5 notebooks à partir de src/ (source unique)
```

## Exécution

### 1. Les 4 pipelines sur Google Colab

Chaque notebook est **autonome** : il installe ses dépendances, écrit le module commun
`tp_utils.py` (cellule `%%writefile`), télécharge CIFAR-10 et les poids de ResNet-18.

| Notebook | Runtime Colab (`Exécution > Modifier le type d'exécution`) | Durée indicative |
|---|---|---|
| 01 — ONNX → OpenVINO | **CPU** | ~10 min |
| 02 — torch.compile CPU | **CPU** | ~12 min |
| 03 — ONNX → TensorRT | **GPU T4** | ~10 min |
| 04 — torch.compile GPU | **GPU T4** | ~15 min |

1. Ouvrir le notebook dans Colab avec le bouton **Open in Colab** du tableau ci-dessus.
2. Choisir le runtime indiqué, puis `Exécution > Tout exécuter`.
3. À la fin, deux fichiers sont téléchargés automatiquement : `<pipeline>.json` et `<pipeline>_logits.npz`.
   Les placer dans `results/colab/`.

### 2. Comparaison et graphiques

```bash
pip install -r requirements.txt
jupyter notebook notebooks/05_Comparaison_Resultats.ipynb      # RESULTS_SET = 'colab'
# ou, sans notebook :
python -c "import sys; sys.path.insert(0,'src'); import compare; compare.make_all('results/colab','figures/colab')"
```

Le notebook 05 fonctionne aussi sur Colab : il demande de téléverser les 8 fichiers de résultats.

### 3. Rapport PDF

```bash
python report/build_report.py     # nécessite le paquet `markdown` et Edge/Chrome (impression PDF headless)
```

### Régénérer les notebooks

Le code commun vit dans `src/` ; les notebooks sont générés par `python tools/build_notebooks.py`.
Toute modification du protocole se fait donc à un seul endroit et se répercute sur les 4 pipelines.

## Protocole (résumé)

* **Données** : les 5 premières images de chaque classe du test CIFAR-10 (50 images, indices 0–81),
  redimensionnées en bilinéaire 32→224 et normalisées avec la moyenne et l'écart-type ImageNet. Les empreintes SHA-256
  des entrées sont enregistrées dans chaque résultat, ce qui permet de vérifier que les 4 pipelines voient exactement les mêmes tenseurs.
* **Classes** : les 1000 logits ImageNet sont projetés sur les 10 classes CIFAR-10 (score d'une classe =
  max des logits de ses classes ImageNet : 118 races de chiens → *dog*, etc.). Aucun réentraînement :
  le modèle et la projection sont identiques pour tous les pipelines.
* **Mesure** : batch fixe de 10, FP32 strict pour les pipelines principaux, chauffe ≥ 3 s, 5 runs
  indépendants d'au moins 10 passages sur les 50 images **et** d'au moins 3 s chacun. La latence est mesurée
  de bout en bout (entrée et sortie en mémoire hôte, transferts CPU↔GPU inclus).
* **Énergie** : GPU mesuré par NVML (puissance échantillonnée à 20 Hz, contrôle croisé avec le compteur
  d'énergie) ; CPU mesuré par RAPL si disponible, sinon **estimé** par CodeCarbon (TDP × charge).

## Principales conclusions

> Les conclusions définitives sont tirées des mesures Colab (voir le rapport). Les tendances
> ci-dessous ont été observées sur la machine de validation (Intel Core 7 240H + RTX 5060 Laptop).

* **Aucune dégradation des prédictions** : toutes les variantes FP32 donnent des logits identiques à
  PyTorch eager à 4·10⁻⁵ près, et exactement les mêmes prédictions (Top-1 = 60 % sur les 50 images,
  limité par le transfert de domaine ImageNet → CIFAR-10 32×32 et non par le déploiement). Le FP16
  introduit un écart de logits d'environ 5·10⁻² sans changer une seule prédiction.
* **CPU** : ONNX → OpenVINO est le plus rapide et de loin le plus **stable** (×2,3 par rapport à eager, CV < 1 %),
  grâce à la fusion Conv+Add+ReLU et aux primitives oneDNN `brgconv`, avec moins de cœurs sollicités.
  torch.compile apporte un gain plus modeste (×1,3) et hérite de la variabilité d'OpenMP.
* **GPU** : TensorRT FP32 gagne environ 40 % sur eager. Le **FP16** (Tensor Cores) est le levier principal :
  il divise par environ 2 l'énergie par image. torch.compile FP16 est du même ordre que TensorRT FP16.
  En FP32 strict, torch.compile n'apporte rien de mesurable : les convolutions restent dans cuDNN.
* **Coût de préparation** : export ONNX + compilation OpenVINO ≈ 10 s ; construction TensorRT 20–40 s ;
  torch.compile `max-autotune` 1 à 2 min au premier appel. Ce coût à froid est à mettre en regard du gain en régime établi.
