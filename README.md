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
│   ├── colab/           emplacement des résultats d'une exécution sur Google Colab
│   └── local/           résultats présentés dans le rapport (exécution des notebooks sous Docker + GPU)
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

Mesures réalisées en exécutant les notebooks dans un conteneur Linux (Docker + GPU) sur une machine
**Intel Core 7 240H + NVIDIA RTX 5060 Laptop** (détails, figures et analyse : [rapport PDF](report/Rapport_TP_Deployment_Pipelines.pdf)).
Résultats bruts dans [`results/local/`](results/local/), figures dans [`figures/local/`](figures/local/).

| Pipeline (variante principale, FP32) | Débit (img/s) | Latence batch de 10 | Accélération vs eager | CV débit | Top-1 |
|---|---|---|---|---|---|
| CPU 1 · ONNX → OpenVINO | **88,7 ± 0,5** | 112,7 ms | **× 2,32** | 0,6 % | 60 % |
| CPU 2 · torch.compile (Inductor) | 55,6 ± 10,9 | 187,0 ms | × 1,34 | 19,5 % | 60 % |
| GPU 1 · ONNX → TensorRT | **1 532 ± 7** | 6,5 ms | **× 1,40** | 0,5 % | 60 % |
| GPU 2 · torch.compile `max-autotune` | 746 ± 3 | 13,4 ms | × 0,59 | 0,4 % | 60 % |
| *variante* TensorRT FP16 | 1 821 ± 126 | 5,5 ms | × 1,66 | 6,9 % | 60 % |
| *variante* torch.compile FP16 | **2 714 ± 90** | 3,7 ms | **× 2,15** | 3,3 % | 60 % |

![Performances des 4 pipelines](figures/local/fig1_performances_pipelines.png)

* **Aucune dégradation des prédictions** : les 10 variantes des 4 notebooks donnent **100 %** de
  prédictions identiques. Les logits FP32 diffèrent de moins de 4·10⁻⁵, les logits FP16 d'environ 5·10⁻².
  La précision de 60 % est limitée par la tâche (modèle ImageNet sur images 32×32, classe *dog* qui
  attire les erreurs), pas par le déploiement.
* **Le matériel domine** : le GPU est 8 à 30 fois plus rapide que le meilleur pipeline CPU et consomme
  bien moins d'énergie par image (14 à 57 mJ contre 143 à 2 800 mJ estimés sur CPU).
* **CPU** : ONNX → OpenVINO double le débit (× 2,3) avec une stabilité remarquable (CV 0,6 %) grâce à
  ses fusions Conv+Add+ReLU, aux primitives oneDNN `brgconv` et à l'épinglage des threads sur les cœurs
  performance. torch.compile gagne × 1,3 mais reste instable (CV 20 %, threads OpenMP sur CPU hybride).
* **GPU** : TensorRT est le seul gain en FP32 strict (× 1,4, CV 0,5 %). Le **FP16** (Tensor Cores) est le
  levier principal : × 2,15 sur le débit et énergie par image divisée par 3,4 avec torch.compile.
* **torch.compile GPU FP32 est plus lent que l'eager** (× 0,59) : un diagnostic montre que c'est dû à
  la conversion automatique en *channels_last* d'Inductor, défavorable en FP32 strict sur ce GPU
  (eager channels_last : 733 img/s ; torch.compile sans optimisation de layout : 1 038 img/s, soit +9 % vs eager).
* **Stabilité** : les runtimes à graphe figé (OpenVINO, TensorRT, torch.compile GPU) ont un CV < 1 %.
  La variabilité entre sessions (15 % sur l'eager GPU) dépasse largement celle entre runs : chaque
  pipeline est donc comparé à une référence eager mesurée dans le même notebook.
* **Coût de préparation** : 11 s (ONNX + OpenVINO), 25 à 46 s (ONNX + construction TensorRT), 25 à 42 s
  (torch.compile, à chaque démarrage). Le moteur TensorRT et le modèle OpenVINO se sauvegardent, pas torch.compile.

Les notebooks sont prêts pour Colab (boutons ci-dessus). Une exécution sur Colab produit les fichiers de
`results/colab/`, et le notebook 05 régénère toutes les figures à partir de ces nouveaux résultats.
