## 1. Introduction et objectifs

Un modèle entraîné n'est qu'un point de départ : pour le servir en production, il traverse une
**chaîne de déploiement** composée de plusieurs couches logicielles, du framework d'entraînement
jusqu'aux instructions exécutées par le matériel :

> **Haut niveau** (framework) → **Format du modèle** (représentation du graphe) → **Middle level**
> (runtime / compilateur d'optimisation) → **Bas niveau** (bibliothèques de kernels) → **Matériel**

L'objectif de ce TP est de mettre en œuvre **quatre chaînes de déploiement** d'un même modèle
(ResNet-18 pré-entraîné sur ImageNet), deux sur CPU et deux sur GPU, puis de mesurer
expérimentalement l'impact de chaque chaîne sur :

* les **performances** : débit (images/s) et temps d'inférence (latence) ;
* la **qualité** : précision Top-1 et cohérence des prédictions entre pipelines ;
* la **consommation énergétique** (puissance et énergie par image) ;
* la **stabilité** des mesures (moyenne, écart-type, min, max, coefficient de variation sur des runs indépendants).

## 2. Les quatre chaînes de déploiement

| Couche | CPU n°1 | CPU n°2 | GPU n°1 | GPU n°2 |
|---|---|---|---|---|
| **Haut niveau** | PyTorch | PyTorch | PyTorch | PyTorch |
| **Format** | ONNX (graphe statique, batch fixe 10) | Graphe FX (TorchDynamo) ; variante TorchScript | ONNX (FP32 et FP16) | Graphe FX (TorchDynamo) ; variante TorchScript |
| **Middle level** | OpenVINO Runtime : transformations de graphe, fusion, choix des layouts | TorchInductor : *freezing*, fusion, génération de code C++/OpenMP | TensorRT : fusion de couches, auto-tuning des tactiques, FP16 | TorchInductor `max-autotune` : fusion, kernels Triton auto-tunés, CUDA Graphs |
| **Bas niveau** | Primitives oneDNN (JIT AVX2/AVX-512) | Code C++ vectorisé généré + convolutions oneDNN | CUDA + kernels cuDNN/cuBLAS/TensorRT (Tensor Cores en FP16) | CUDA : kernels Triton générés + cuDNN/cuBLAS |
| **Matériel** | CPU x86 | CPU x86 | GPU NVIDIA | GPU NVIDIA |
| **Notebook** | `01_CPU_PyTorch_ONNX_OpenVINO` | `02_CPU_PyTorch_TorchScript_TorchCompile` | `03_GPU_PyTorch_ONNX_TensorRT` | `04_GPU_PyTorch_TorchCompile_CUDA` |

**Deux familles d'approches se dégagent.**

* **Format d'échange + runtime spécialisé** (CPU n°1, GPU n°1). Le modèle est *exporté* une fois en
  ONNX, un graphe standardisé et indépendant du framework. Un runtime dédié au matériel (OpenVINO pour
  les CPU Intel/x86, TensorRT pour les GPU NVIDIA) le réécrit ensuite : propagation des constantes, fusion
  Conv + BatchNorm + ReLU (+ addition résiduelle), choix du format mémoire, puis sélection du meilleur
  kernel de bas niveau pour chaque couche. Le modèle déployé ne dépend plus de PyTorch.
* **Compilation intégrée à PyTorch** (CPU n°2, GPU n°2). `torch.compile` capture le code Python en un
  graphe FX (TorchDynamo), le décompose en opérateurs ATen (AOTAutograd), puis TorchInductor génère du
  code optimisé : C++/OpenMP sur CPU, kernels **Triton** sur GPU. On reste dans l'écosystème PyTorch,
  sans étape d'export.

Dans chaque notebook, le même modèle est aussi exécuté en **PyTorch eager FP32** sur le même matériel et
avec le même protocole. Cette **référence** sert à mesurer le gain apporté par la chaîne et à vérifier
que les optimisations ne modifient pas les prédictions. Des variantes complémentaires sont mesurées
quand elles éclairent l'analyse : **TensorRT FP16** et **torch.compile FP16** (précision réduite), et
**TorchScript** (ancienne génération de compilation PyTorch, à titre de comparaison).

## 3. Modèle, données et prétraitement

**Modèle.** `torchvision.models.resnet18`, poids `IMAGENET1K_V1` (69,8 % de Top-1 sur ImageNet,
11,7 M de paramètres, environ 1,8 GFLOP par image en 224×224). Le modèle est utilisé tel quel, sans réentraînement.

**Données.** 50 images du **jeu de test** CIFAR-10 : les 5 premières images de chaque classe dans
l'ordre officiel du jeu de test (indices 0 à 81). Cette sélection est déterministe et **équilibrée**
(5 images × 10 classes). Le même sous-ensemble est utilisé dans les 4 notebooks, ce que vérifie une
empreinte SHA-256 des images brutes et du tenseur prétraité, enregistrée dans chaque fichier de résultats.

**Prétraitement** (identique pour tous, réalisé une seule fois sur CPU, hors mesure) :

1. conversion en flottant dans [0, 1] ;
2. **redimensionnement bilinéaire 32×32 → 224×224**, la résolution d'entrée de ResNet-18 ;
3. **normalisation ImageNet** : moyenne (0,485 ; 0,456 ; 0,406), écart-type (0,229 ; 0,224 ; 0,225), soit les
   paramètres utilisés lors du pré-entraînement.

On redimensionne directement à 224 plutôt que d'appliquer « 256 puis recadrage central 224 » : sur une
image de 32 pixels, le recadrage supprimerait une partie significative de l'objet.

**Des 1000 classes ImageNet aux 10 classes CIFAR-10.** Le modèle pré-entraîné produit 1000 logits
ImageNet, alors que l'évaluation porte sur 10 classes. Plutôt que de réentraîner une nouvelle couche de sortie
(ce qui aurait produit des poids différents selon la plateforme et le *seed*), on associe à chaque classe
CIFAR-10 l'ensemble des classes ImageNet correspondantes (par exemple les 118 races de chiens pour
*dog*, les 59 espèces d'oiseaux pour *bird*, *airliner / warplane / wing* pour *airplane*). Le **score
d'une classe CIFAR-10 est le maximum des logits de son groupe**, et la prédiction est la classe de score
maximal. Cette projection est déterministe, sans apprentissage, et strictement identique pour tous les
pipelines. ImageNet-1k ne contient pas de classe « cerf » : *deer* est approchée par les ongulés
proches (impala, gazelle, bubale, bouquetin, mouflon).

## 4. Protocole expérimental

### 4.1 Conditions communes

| Paramètre | Valeur (identique pour les 4 pipelines) |
|---|---|
| Images | 50 (test CIFAR-10), prétraitées une fois, mêmes tenseurs |
| Taille de batch | **10**, fixe : 50 images = 5 batchs ; modèles ONNX/TensorRT exportés avec cette forme |
| Précision de référence | **FP32 strict** (TF32 désactivé sur GPU, `INFERENCE_PRECISION_HINT=f32` pour OpenVINO) |
| Threads CPU | `os.cpu_count()` pour PyTorch comme pour OpenVINO |
| Chauffe | au moins 10 batchs **et** 3 s d'inférence continue (montée en fréquence, compilation JIT, caches) |
| Runs indépendants | **5** par variante, séparés par une pause de 1 s puis une re-chauffe de 0,5 s |
| Durée d'un run | au moins 10 passages sur les 50 images **et** au moins 3 s (nombre de passages calibré par variante) |
| Énergie | 3 fenêtres de 15 s d'inférence continue par variante |

**Ce qui est chronométré.** Pour chaque batch, la fonction d'inférence reçoit le tenseur en **mémoire
hôte** et renvoie les logits en **mémoire hôte**, de façon synchrone. Sur GPU, la latence inclut donc la
copie hôte→GPU de l'entrée (6 Mo par batch), le calcul et la copie GPU→hôte des logits : c'est le temps
réellement perçu par une application. Le coût seul des transferts est mesuré à part. Les mêmes batchs
en mémoire épinglée (*pinned*) sont fournis à toutes les variantes GPU.

**Indicateurs par run** : débit = images traitées / durée du run ; latence moyenne, médiane (p50),
p95 et max par batch ; latence par image (= latence batch / 10) ; temps pour traiter les 50 images ;
précision Top-1. Pour chaque indicateur on calcule sur les runs la **moyenne, l'écart-type, le
minimum, le maximum** et le **coefficient de variation** (CV = σ / moyenne), qui sert d'indicateur de stabilité.

**Pourquoi une durée minimale de run ?** Un premier essai à nombre de passages fixe (500 images par
run) donnait des runs de 0,2 à 0,4 s sur GPU. Pendant la pause entre runs, le GPU redescend en
fréquence et n'a pas le temps de remonter : le débit mesuré en FP16 variait du simple au double (CV de
39 %) pour une raison purement liée au protocole. Imposer au moins 3 s par run et une re-chauffe continue
a supprimé cet artefact (CV ramené à 5–7 % en FP16 et 0,5 % en TensorRT FP32). C'est une illustration concrète de la nécessité de répéter et de
contrôler les mesures.

### 4.2 Mesure de l'énergie

L'énergie est mesurée sur l'**unité d'exécution** du pipeline, pendant 3 fenêtres de 15 s d'inférence
continue. L'énergie par image vaut l'énergie de la fenêtre divisée par le nombre d'images traitées.

* **GPU : mesure matérielle via NVML.** La puissance de la carte est échantillonnée à 20 Hz et intégrée
  sur la durée. Le compteur d'énergie cumulée de la carte sert de contrôle croisé : il n'est retenu que s'il
  concorde à ±25 % avec les échantillons. Sur le GPU portable utilisé pour la validation locale, ce compteur
  renvoyait des valeurs aberrantes (jusqu'à 270 W pour une carte plafonnant à 40 W), d'où ce garde-fou.
* **CPU : RAPL si disponible**, sinon **estimation CodeCarbon**. Les compteurs RAPL des processeurs ne
  sont généralement pas exposés dans les machines virtuelles (Colab, WSL). CodeCarbon estime alors la
  puissance à partir du TDP du processeur et de son taux d'utilisation. Ce n'est **pas une mesure** :
  la valeur dépend du taux d'utilisation observé et elle est signalée comme estimation dans les figures.

L'énergie CPU et l'énergie GPU ne couvrent pas le même périmètre (processeur seul d'un côté, carte
graphique seule de l'autre ; ni la RAM, ni l'alimentation, ni le CPU hôte des pipelines GPU). Les comparaisons
d'énergie sont donc surtout pertinentes **au sein d'une même plateforme**.

### 4.3 Vérification de l'équivalence des prédictions

Pour chaque variante, on compare les 50 × 1000 logits à ceux de la référence PyTorch eager FP32 :
taux de prédictions CIFAR-10 identiques, taux de classes Top-1 ImageNet identiques, écart absolu
maximal et moyen des logits, similarité cosinus minimale. Le notebook 05 calcule en plus la matrice
d'accord entre **toutes** les variantes des 4 notebooks.
