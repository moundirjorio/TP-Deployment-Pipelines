<div class="cover" markdown="1">

# Chaînes de déploiement d'un modèle de vision

<p class="sub">Comparaison expérimentale de quatre pipelines d'inférence pour ResNet-18<br>
CPU : ONNX → OpenVINO · torch.compile — GPU : ONNX → TensorRT · torch.compile</p>

| | |
|---|---|
| **Module** | TP Deployment Pipelines — EIGSI |
| **Auteur** | moundirjorio |
| **Date** | 30 décembre 2026 |
| **Dépôt** | <https://github.com/moundirjorio/TP-Deployment-Pipelines> |
| **Modèle** | ResNet-18 pré-entraîné ImageNet (torchvision, `IMAGENET1K_V1`) |
| **Données** | 50 images du jeu de test CIFAR-10 (5 par classe) |

**Sommaire**

1. Introduction et objectifs
2. Les quatre chaînes de déploiement
3. Modèle, données et prétraitement
4. Protocole expérimental
5. Résultats
6. Discussion : rôle de chaque couche et compromis
7. Limites
8. Conclusion

Annexe A — Environnement logiciel et matériel · Annexe B — Reproduire les résultats

</div>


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


<div class="pagebreak"></div>

## 5. Résultats

### 5.0 Plateforme de mesure

Les quatre notebooks sont écrits pour Google Colab : runtime CPU pour les pipelines CPU, runtime GPU T4
pour les pipelines GPU. Les résultats présentés ici ont été obtenus en exécutant **ces mêmes notebooks,
sans modification**, dans un conteneur Linux (Docker, accès GPU `--gpus all`) sur la machine suivante :

| | |
|---|---|
| CPU | Intel Core 7 240H : 10 cœurs hybrides (6 performance + 4 efficacité), 16 threads logiques, AVX2 |
| GPU | NVIDIA GeForce RTX 5060 Laptop : architecture Blackwell, *compute capability* 12.0, 26 SM, 8 Go |
| Logiciel | Python 3.12, PyTorch 2.16 (CUDA 13.2), OpenVINO 2026.5, TensorRT 11.5, ONNX 1.24, Triton 3.9 |

Les chiffres absolus dépendent donc de ce matériel : un CPU Colab (2 vCPU Xeon) serait plusieurs fois
plus lent, et une T4 (Turing, 40 SM) plus lente que la RTX 5060. En revanche, les notebooks enregistrent
toujours une **référence PyTorch eager mesurée dans les mêmes conditions** : les **rapports d'accélération**,
la précision et les mécanismes observés sont les grandeurs à retenir. Pour obtenir les chiffres Colab, il
suffit de réexécuter les notebooks (annexe B) ; le notebook 05 régénère alors toutes les figures.

Les empreintes SHA-256 enregistrées par les 4 notebooks sont identiques (images brutes `ac22f720…`,
tenseur prétraité `0872f4d1…`). Les tailles de batch, le nombre de runs et le protocole sont aussi
identiques : la condition « mêmes images, même prétraitement, même protocole » est vérifiée
automatiquement (`check_same_inputs`).

### 5.1 Vue d'ensemble : débit et temps d'inférence

| Pipeline (variante principale) | Débit (img/s) | Latence batch de 10 (ms) | p95 (ms) | 50 images (ms) | Accélération vs eager | Top-1 |
|---|---|---|---|---|---|---|
| CPU n°1 · ONNX → OpenVINO FP32 | **88,7 ± 0,5** | 112,7 ± 0,7 | 117,9 | 564 | **× 2,32** | 60 % |
| CPU n°2 · torch.compile (Inductor) FP32 | 55,6 ± 10,9 | 187,0 ± 45,6 | 371,8 | 935 | × 1,34 | 60 % |
| GPU n°1 · ONNX → TensorRT FP32 | **1 532 ± 7** | 6,52 ± 0,03 | 7,86 | 32,6 | **× 1,40** | 60 % |
| GPU n°2 · torch.compile `max-autotune` FP32 | 746 ± 3 | 13,40 ± 0,05 | 16,51 | 67,0 | × 0,59 | 60 % |

<p class="caption">Moyenne ± écart-type sur 5 runs indépendants. Latence = temps synchrone d'un batch de 10 images,
transferts hôte↔GPU inclus. L'accélération est calculée par rapport à PyTorch eager FP32 mesuré dans le même notebook.</p>

![Performances des 4 pipelines](../figures/local/fig1_performances_pipelines.png)
<p class="caption">Figure 1 — Débit, latence par batch et temps de traitement des 50 images (échelle logarithmique).
Tirets gris : PyTorch eager FP32 sur le même matériel. Barres d'erreur : écart-type sur 5 runs.</p>

**Lecture de la figure 1.** L'échelle logarithmique est nécessaire, car **le choix du matériel domine
tout le reste** : le plus lent des pipelines GPU (746 img/s) reste 8 fois plus rapide que le meilleur pipeline
CPU (89 img/s). Un batch de 10 images prend 6,5 ms avec TensorRT contre 113 ms avec OpenVINO. À
matériel égal, la chaîne logicielle fait varier les performances d'un facteur 1,7 à 2,3 :

* **Sur CPU, OpenVINO l'emporte nettement** : 88,7 img/s contre 55,6 pour torch.compile, avec une barre
  d'erreur presque invisible. torch.compile apporte un gain réel mais modeste, et très instable (± 20 %).
* **Sur GPU en FP32 strict, TensorRT est le seul à accélérer** (× 1,40). torch.compile en mode
  `max-autotune` est au contraire **plus lent que l'eager** (× 0,59). Ce résultat, contre-intuitif, est
  expliqué en section 6.4 : il vient du changement de format mémoire imposé par Inductor, pas de la compilation elle-même.

### 5.2 Toutes les variantes et accélérations

![Débit de toutes les variantes](../figures/local/fig2_debit_toutes_variantes.png)
<p class="caption">Figure 2 — Débit de toutes les variantes mesurées, CPU et GPU séparés (axes linéaires indépendants).
Hachuré : variantes FP16.</p>

![Accélération par rapport à eager](../figures/local/fig3_acceleration_vs_eager.png)
<p class="caption">Figure 3 — Accélération du débit par rapport à PyTorch eager FP32 du même notebook.
Barre d'erreur : incertitude propagée des deux écarts-types.</p>

**Lecture des figures 2 et 3.**

* **La précision réduite est le levier le plus puissant sur GPU.** En FP16, torch.compile atteint
  **2 714 img/s** (× 2,15 vs eager, × 3,6 vs sa version FP32) et TensorRT 1 821 img/s (× 1,66). Le FP16
  divise par deux le volume des poids et des activations, et surtout donne accès aux **Tensor Cores**,
  inutilisés en FP32 strict (TF32 désactivé).
* **Le gain FP16 de TensorRT est plus faible qu'attendu** (+19 % par rapport à son moteur FP32), alors
  que torch.compile gagne × 3,6. Deux causes cumulées : (1) la latence de bout en bout contient environ
  1 ms de transferts incompressibles (copie hôte→GPU de 6 Mo et retour), soit 18 % des 5,5 ms d'un batch
  FP16 ; (2) l'inspection du moteur montre que TensorRT 11 sélectionne des kernels compilés pour
  l'architecture Ampere (`sm80`), exécutés en compatibilité sur ce GPU Blackwell grand public. Les
  kernels Triton générés par Inductor sont au contraire compilés pour l'architecture réelle (`sm_120`). Sur une
  T4, matériel pour lequel TensorRT dispose de tactiques natives, l'écart devrait s'inverser.
* **Les deux références eager GPU diffèrent de 15 %** (1 097 img/s dans le notebook 03 contre 1 264
  dans le notebook 04). C'est le même code, sur le même GPU, mais pendant des sessions différentes (état
  thermique et énergétique du portable). La variabilité *entre sessions* est donc bien plus grande que la
  variabilité *entre runs d'une même session* (CV ≈ 2 %). C'est pourquoi chaque pipeline est comparé à
  une référence mesurée dans la même session, et non à un chiffre absolu.

![Latence de toutes les variantes](../figures/local/fig10_latence_toutes_variantes.png)
<p class="caption">Figure 4 — Latence moyenne par batch de 10 images (ms) de toutes les variantes.</p>

La latence (figure 4) est l'image inverse du débit, car le batch est fixe et l'exécution synchrone :
latence ≈ 10 / débit. Elle reste le bon indicateur pour une application interactive. TensorRT FP32 traite
une image en **0,65 ms**, torch.compile FP16 en **0,37 ms**, OpenVINO en **11,3 ms**.

### 5.3 Précision Top-1 et cohérence des prédictions

![Précision Top-1](../figures/local/fig4_precision_top1.png)
<p class="caption">Figure 5 — À gauche : précision Top-1 sur les 50 images, par variante. À droite : précision par
classe CIFAR-10 (5 images par classe), identique pour toutes les variantes.</p>

**Toutes les variantes obtiennent exactement 60 % de Top-1 (30/50)** et la même précision par classe :
100 % pour *dog*, *ship* et *truck* ; 80 % pour *bird* et *frog* ; 40 % pour *airplane* et *horse* ; 20 %
pour *automobile*, *cat* et *deer*. Cette précision modeste n'est pas un défaut des pipelines. Elle vient
de la **tâche** : un modèle ImageNet appliqué sans réentraînement à des images de 32×32 pixels agrandies 7
fois (donc floues), avec une projection 1000 → 10 classes imparfaite. Les 20 erreurs sont très
structurées : *cat → dog* (4 images sur 5), *automobile → truck* (4/5), *horse → dog* (3/5), *deer → dog*
(3/5), *airplane → truck* (2/5). **La classe *dog* attire la majorité des erreurs** : elle regroupe
118 classes ImageNet, et prendre le maximum sur un grand groupe favorise mécaniquement ce groupe, car
une image floue d'animal a de bonnes chances d'activer fortement au moins une race de chien. *Deer*
n'existe pas dans ImageNet ; *automobile* et *truck* sont visuellement proches à 32 pixels. Les classes
bien représentées et distinctives (*dog*, *ship*, *truck*) sont parfaitement reconnues. Une moyenne des
logits par groupe, ou un réentraînement de la dernière couche, corrigerait ce biais, mais ce n'est pas
l'objet du TP : la projection est la même pour tous les pipelines.

![Accord des prédictions](../figures/local/fig8_accord_predictions.png)
<p class="caption">Figure 6 — À gauche : pourcentage de prédictions CIFAR-10 identiques entre chaque paire de variantes.
À droite : écart absolu maximal entre les 50 × 1000 logits ImageNet.</p>

**Les prédictions sont identiques à 100 % entre les 10 variantes des 4 notebooks** (figure 6, gauche),
y compris pour les classes Top-1 ImageNet. Les écarts numériques (figure 6, droite) se répartissent en
deux régimes nets :

* **FP32 (tous runtimes, CPU comme GPU) : |Δ| ≤ 4·10⁻⁵** sur des logits de l'ordre de 10 à 20, soit une
  erreur relative d'environ 10⁻⁶. Ce n'est que l'arrondi flottant : l'ordre des additions change quand
  les couches sont fusionnées ou que les convolutions sont calculées par un autre algorithme (Winograd,
  GEMM implicite…). Les optimisations FP32 sont **numériquement transparentes**.
* **FP16 : |Δ| ≈ 3 à 7·10⁻²**, soit environ 1 000 fois plus. C'est cohérent avec la mantisse de 10 bits
  du FP16 (précision relative ≈ 10⁻³). L'écart reste trop faible pour changer une seule décision sur ces
  50 images, mais il n'est pas nul : sur un grand jeu de données, quelques prédictions limites
  basculeraient. Une validation de la précision sur un échantillon représentatif reste nécessaire avant
  de déployer en FP16.

### 5.4 Énergie

![Énergie](../figures/local/fig5_energie.png)
<p class="caption">Figure 7 — Énergie par image (haut) et puissance moyenne (bas) pendant 3 fenêtres de 15 s d'inférence
continue. Gauche : CPU (estimation CodeCarbon). Droite : GPU (mesure NVML). Axes séparés : les deux méthodes n'ont pas le même périmètre.</p>

| Variante | Puissance (W) | Énergie (mJ/image) | Méthode |
|---|---|---|---|
| CPU eager (notebook 01) | 63,4 | 2 756 ± 385 | CodeCarbon (estimation) |
| CPU · OpenVINO FP32 | 11,5 | **143 ± 15** | CodeCarbon (estimation) |
| CPU eager (notebook 02) | 46,6 | 2 022 ± 353 | CodeCarbon (estimation) |
| CPU · torch.compile FP32 | 62,3 | 1 286 ± 327 | CodeCarbon (estimation) |
| GPU eager (notebook 03) | 66,9 | 57,5 ± 2,5 | NVML (mesure) |
| GPU · TensorRT FP32 | 61,0 | 54,2 ± 20,0 | NVML (mesure) |
| GPU · TensorRT FP16 | 59,5 | 28,6 ± 2,0 | NVML (mesure) |
| GPU eager (notebook 04) | 50,6 | 47,5 ± 5,6 | NVML (mesure) |
| GPU · torch.compile FP32 | 38,4 | 51,4 ± 0,3 | NVML (mesure) |
| GPU · torch.compile FP16 | 38,2 | **13,9 ± 0,1** | NVML (mesure) |

**Sur GPU (mesure matérielle),** la puissance varie peu d'une variante à l'autre (38 à 67 W) : le GPU
tourne à pleine charge. **L'énergie par image suit donc essentiellement le temps de calcul**, et le FP16
est le grand gagnant : 13,9 mJ/image pour torch.compile FP16, soit **3,4 fois moins** que l'eager FP32 du
même notebook. TensorRT FP16 divise l'énergie par 2. TensorRT FP32 gagne peu (−6 %) avec une forte
dispersion entre fenêtres (σ = 20 mJ) : à pleine charge prolongée, le GPU portable ajuste sa fréquence. Le
cas torch.compile FP32 est instructif : il consomme moins de puissance (38 W contre 51 W) parce qu'il
occupe mal le GPU, mais il met plus longtemps, si bien que l'énergie par image est légèrement supérieure (+8 %).

**Sur CPU (estimation),** OpenVINO réduit l'énergie estimée d'un facteur 19. Ce chiffre doit être
interprété avec prudence. CodeCarbon calcule la puissance comme *TDP × taux d'utilisation du CPU*. Or
OpenVINO, avec le profil `LATENCY`, place ses threads sur les **cœurs performance** et laisse le reste du
processeur inoccupé (utilisation observée ≈ 40 % contre 97 % pour l'eager, qui charge les 16 threads).
Le gain réel est certain dans son sens (2,3 fois moins de temps sur moins de cœurs), mais son ampleur est
surestimée par la méthode. Une mesure RAPL ou au wattmètre serait nécessaire pour la chiffrer.

**Comparaison entre plateformes.** Même avec ces réserves, l'ordre de grandeur est sans ambiguïté :
une image coûte **≈ 14 à 57 mJ sur GPU contre ≈ 140 à 2 800 mJ sur CPU**. Pour un débit soutenu, le GPU
est plus efficace énergétiquement : sa puissance est comparable, mais il traite 8 à 30 fois plus d'images
par seconde. Le CPU ne reprend l'avantage qu'à très faible charge, car une carte graphique consomme même au
repos (≈ 9 W mesurés ici) et coûte cher à l'achat.

### 5.5 Stabilité des mesures

| Variante | Débit moyen | Écart-type | Min | Max | CV débit | CV latence p95 |
|---|---|---|---|---|---|---|
| CPU eager (nb 01) | 38,2 | 8,9 | 24,9 | 45,5 | 23,3 % | 30 % |
| CPU · OpenVINO FP32 | 88,7 | 0,5 | 88,0 | 89,3 | **0,6 %** | 2 % |
| CPU eager (nb 02) | 41,5 | 2,9 | 37,2 | 45,2 | 6,9 % | 15 % |
| CPU · torch.compile FP32 | 55,6 | 10,9 | 37,6 | 65,9 | **19,5 %** | 34 % |
| GPU eager (nb 03) | 1 097 | 26 | 1 066 | 1 118 | 2,4 % | 3 % |
| GPU · TensorRT FP32 | 1 532 | 7 | 1 523 | 1 543 | **0,5 %** | 14 % |
| GPU · TensorRT FP16 | 1 821 | 126 | 1 661 | 1 968 | 6,9 % | 1 % |
| GPU eager (nb 04) | 1 264 | 22 | 1 236 | 1 292 | 1,7 % | 2 % |
| GPU · torch.compile FP32 | 746 | 3 | 744 | 750 | **0,4 %** | 2 % |
| GPU · torch.compile FP16 | 2 714 | 90 | 2 567 | 2 785 | 3,3 % | 7 % |

<p class="caption">Statistiques sur 5 runs indépendants (débits en images/s). CV = écart-type / moyenne.</p>

![Variabilité](../figures/local/fig6_variabilite.png)
<p class="caption">Figure 8 — À gauche : débit de chaque run des pipelines principaux, en écart à la moyenne du pipeline.
À droite : coefficient de variation entre runs du débit (opaque) et de la latence p95 (clair).</p>

![Distribution des latences](../figures/local/fig7_latence_distribution.png)
<p class="caption">Figure 9 — Latence par batch au sein de chaque run des pipelines principaux : médiane (p50), 95ᵉ centile (p95) et maximum.</p>

**Lecture des figures 8 et 9.** La stabilité sépare clairement les pipelines. La figure 9 montre en
plus que la **médiane** est presque plate pour tous les pipelines sauf torch.compile CPU : l'instabilité se
loge dans la queue de distribution (p95, max), c'est-à-dire dans quelques batchs ralentis.

* **Les runtimes « graphe figé » sont remarquablement stables** : OpenVINO (CV 0,6 %), TensorRT FP32
  (0,5 %) et torch.compile GPU FP32 (0,4 %). Leurs 5 runs sont à moins de 1 % les uns des autres. Les
  kernels et leur ordonnancement sont fixés à la compilation, sans décision dynamique.
* **Les pipelines CPU basés sur PyTorch sont instables** : eager jusqu'à 23 % de CV, torch.compile
  19,5 %, avec un run 3 effondré à −32 % (figure 8). La cause est le **processeur hybride** : PyTorch
  lance 16 threads OpenMP répartis sur les cœurs performance et les cœurs efficacité, plus lents. À chaque
  couche, tous les threads attendent le plus lent (barrière de synchronisation), et l'ordonnanceur de
  l'OS (ici en plus sous WSL2) déplace les threads au gré de l'activité de la machine. OpenVINO évite ce
  problème en épinglant ses threads sur les cœurs performance : c'est un choix de *runtime*, pas de format.
* **Les variantes FP16 sont un peu plus variables** (CV 3 à 7 %). Plus rapides, elles sollicitent plus
  la puissance du GPU, et le portable module sa fréquence pendant les runs.
* **La latence p95 est plus sensible que la moyenne** : elle capte les quelques batchs ralentis par une
  interruption ou un changement de fréquence. Pour TensorRT FP32, le débit varie de 0,5 % mais le p95 de
  14 %. Une application temps réel doit dimensionner sur le p95, pas sur la moyenne.

Le premier protocole (runs de 0,2 à 0,4 s sur GPU) donnait 39 % de CV en FP16. L'allongement des runs
(au moins 3 s) et la re-chauffe l'ont ramené à 3 à 7 %. **Une partie importante de la « variabilité » est
due au protocole de mesure**, et 3 runs constituent un strict minimum : avec 5 runs, le run aberrant de
torch.compile CPU reste visible, alors qu'avec 3 runs il aurait pu dominer, ou passer inaperçu.

### 5.6 Coût de préparation

![Coût de préparation](../figures/local/fig9_cout_preparation.png)
<p class="caption">Figure 10 — Temps de préparation avant la première inférence : export ONNX, lecture/compilation du
runtime, construction du moteur TensorRT, premier appel de torch.compile (compilation + auto-tuning).</p>

| Pipeline | Étapes de préparation | Durée |
|---|---|---|
| CPU · OpenVINO | export ONNX 5,6 s + lecture 5,1 s + compilation 0,3 s | ≈ 11 s |
| CPU · torch.compile | premier appel (capture Dynamo + génération C++) | 25,5 s |
| GPU · TensorRT FP32 / FP16 | export ONNX 4,6 s + construction du moteur 20,8 s / 41,2 s | ≈ 25 s / 46 s |
| GPU · torch.compile FP32 / FP16 | premier appel `max-autotune` | 41,5 s / 42,0 s |

La performance a un coût initial de **10 à 45 s**, à payer à chaque démarrage pour torch.compile (sauf
cache) et **une seule fois** pour les chaînes ONNX : le fichier `.onnx`, le modèle OpenVINO compilé ou le
moteur `.engine` TensorRT (52 Mo en FP32, 25 Mo en FP16) se sauvegardent et se rechargent en quelques
secondes. TensorRT FP16 met deux fois plus de temps à se construire, car il évalue davantage de tactiques. Le
moteur TensorRT est en revanche **lié au GPU et à la version** : il faut le reconstruire pour chaque
modèle de carte.


<div class="pagebreak"></div>

## 6. Discussion : rôle de chaque couche et compromis

### 6.1 Haut niveau : PyTorch eager comme référence

En mode eager, PyTorch exécute le modèle **opération par opération**, en repassant par l'interpréteur
Python entre chaque couche. Chaque convolution, normalisation et activation est un appel séparé à un kernel
de bas niveau (oneDNN sur CPU, cuDNN sur GPU), qui relit ses entrées en mémoire et y réécrit ses sorties.
Ces kernels sont déjà très optimisés : la marge de gain des couches supérieures ne vient donc pas d'un
calcul plus rapide des convolutions, mais de **ce qui se passe entre elles** (fusions, format mémoire,
choix de l'algorithme, coût de lancement). Cela explique pourquoi les gains FP32 restent compris entre
× 1,3 et × 2,3, et non d'un ordre de grandeur.

### 6.2 Format du modèle : ONNX ou graphe FX

| | ONNX (CPU n°1, GPU n°1) | Graphe FX / TorchDynamo (CPU n°2, GPU n°2) |
|---|---|---|
| Obtention | export explicite (`torch.onnx.export`, 5 s) | capture automatique au premier appel |
| Contenu observé | 49 nœuds : 20 Conv, 17 ReLU, 8 Add, 1 Gemm… (BatchNorm déjà fusionnée dans les Conv par l'exporteur) | 1 graphe, **0 rupture**, 69 opérations ATen |
| Portabilité | indépendant du framework, lisible par OpenVINO, TensorRT, ONNX Runtime… | lié à PyTorch et à sa version |
| Formes | statiques (batch fixé à 10 à l'export) | dynamiques possibles (recompilation) |
| Persistance | un fichier de 47 Mo (23 Mo en FP16), rechargeable | à recompiler à chaque processus (sauf cache) |

Le format est **le contrat entre le framework et le runtime**. ONNX fige le graphe une fois pour toutes,
ce qui permet au runtime de l'optimiser globalement et de le déployer sans PyTorch. En contrepartie, l'export
peut échouer sur du code Python dynamique (ce n'est pas le cas de ResNet-18, qui est purement statique).
Le graphe FX évite l'export, mais garde la dépendance à PyTorch.

**Observation sur TorchScript.** Les notebooks prévoyaient une variante TorchScript (`torch.jit.trace` +
`freeze`). Avec PyTorch 2.16, ces API **n'existent plus** : TorchScript, déprécié depuis PyTorch 2.x, a été
retiré au profit de `torch.export` et `torch.compile`. Les notebooks détectent son absence et sautent
proprement la variante. Sur Colab, avec une version plus ancienne de PyTorch, elle s'exécute. C'est un
rappel concret que **le format choisi engage la durée de vie du déploiement** : un format standardisé et
versionné comme ONNX vieillit mieux qu'un format interne au framework.

### 6.3 Middle level : là où se fait l'essentiel du gain

C'est la couche qui distingue réellement les pipelines. Les quatre runtimes appliquent les mêmes familles
d'optimisations, mais avec des résultats très différents :

* **OpenVINO** réduit les 49 nœuds ONNX à **23 nœuds de calcul**, dont **20 nœuds fusionnés** : chaque
  convolution absorbe son addition résiduelle et sa ReLU en *post-ops*. Les activations restent dans un
  format mémoire par blocs adapté aux registres AVX2, sans réordonnancement entre les couches. Surtout, le
  profil `LATENCY` place les threads sur les cœurs performance du CPU hybride. C'est ce qui donne à la
  fois le débit le plus élevé (× 2,3) et la meilleure stabilité (CV 0,6 %).
* **TorchInductor sur CPU** fait un travail comparable sur le graphe : *freezing* des poids, fusion des
  opérations élémentaires, génération de code C++/OpenMP. Mais il **délègue les convolutions à oneDNN
  via ATen**, comme l'eager, et conserve le modèle de threads de PyTorch (16 threads sur cœurs hybrides).
  Le gain est réel (× 1,34), mais il hérite de l'instabilité de l'eager.
* **TensorRT** réduit le graphe à **42 couches en FP32 et 26 en FP16**, puis effectue un **auto-tuning des
  tactiques** : il chronomètre plusieurs kernels candidats pour chaque couche et conserve le plus rapide
  pour ce GPU précis. Le moteur obtenu est figé, d'où un temps de construction de 20 à 40 s et une stabilité
  excellente (CV 0,5 %).
* **TorchInductor sur GPU** génère des kernels Triton pour les opérations élémentaires et utilise des
  **CUDA Graphs** en mode `max-autotune` : la séquence de kernels est enregistrée puis rejouée d'un bloc,
  sans coût de lancement. En revanche, l'auto-tuning des convolutions et des GEMM par des *templates*
  Triton est **désactivé sur ce GPU** (« Not enough SMs to use max_autotune_gemm mode ») : Inductor exige
  au moins 68 SM, et la RTX 5060 Laptop n'en a que 26. Une T4 (40 SM) serait dans le même cas. Les
  convolutions sont donc confiées à cuDNN.

### 6.4 Pourquoi torch.compile GPU FP32 est plus lent que l'eager

Le résultat × 0,59 demandait une explication. Inductor applique par défaut une **optimisation de layout** :
il convertit les tenseurs des convolutions au format *channels_last* (NHWC), le format natif des Tensor
Cores. Un diagnostic complémentaire a mesuré l'effet de ce format seul, sur le GPU, sans transferts :

| Configuration (FP32 strict, batch 10, GPU seul) | Débit (img/s) |
|---|---|
| PyTorch eager, format NCHW (par défaut) | 950 |
| PyTorch eager, format **channels_last** | **733** (−23 %) |
| torch.compile, optimisation de layout **désactivée** | **1 038** (+9 % vs eager) |

Le diagnostic est clair. En **FP32 strict**, les Tensor Cores ne sont pas utilisés, et les kernels cuDNN
FP32 au format channels_last sont **moins rapides** que leurs équivalents NCHW sur ce GPU. Le débit de
torch.compile (746 img/s) coïncide avec celui de l'eager channels_last (733 img/s). Si on désactive cette
heuristique (`torch._inductor.config.layout_optimization = False`), torch.compile redevient plus rapide
que l'eager. En **FP16**, la même heuristique est au contraire exactement le bon choix (channels_last +
Tensor Cores), d'où les 2 714 img/s.

**Enseignement :** les heuristiques d'un compilateur sont réglées pour les cas courants (FP16/TF32 sur
GPU de centre de calcul). Dans une configuration atypique (FP32 strict, GPU grand public récent, petit
batch), elles peuvent dégrader les performances. Un compilateur ne dispense donc pas de **mesurer**, et
il faut savoir lire ses journaux.

### 6.5 Bas niveau et matériel

* **CPU : les primitives oneDNN dépendent du jeu d'instructions.** OpenVINO exécute ici 17 convolutions
  `brgconv_avx2_f32`, 3 `brgconv_avx2_1x1_f32` (convolutions 1×1 des raccourcis), 2 `jit_avx2_f32` et un
  `gemm_mlas_f32` pour la couche finale. Le processeur dispose d'AVX2 mais pas d'AVX-512. Sur un Xeon
  Colab qui en dispose, le même pipeline sélectionnerait des kernels AVX-512 : **la couche basse
  s'adapte au matériel sans rien changer aux couches supérieures**. C'est précisément l'intérêt de
  l'empilement.
* **GPU : Tensor Cores et transferts.** En FP16, TensorRT choisit des kernels `xmma` à Tensor Cores ;
  en FP32 strict, il n'en utilise aucun. Les transferts ont été mesurés à part : **0,77 ms** pour copier un
  batch de 6 Mo vers le GPU, **0,22 ms** pour récupérer les logits, soit environ 1 ms par batch. C'est 15 %
  de la latence de TensorRT FP32 (6,5 ms), mais **27 % de celle de torch.compile FP16** (3,7 ms). Plus le
  calcul est optimisé, plus le **goulot d'étranglement se déplace vers le bus PCIe** (loi d'Amdahl). Pour
  aller plus loin, il faudrait faire le prétraitement directement sur le GPU, transférer des images en
  `uint8` (4 fois moins de données) ou recouvrir les transferts par le calcul (flux CUDA).
* **Matériel.** Par rapport au meilleur pipeline CPU (OpenVINO), les variantes GPU ont un débit 8 à 30
  fois supérieur. C'est un ordre
  de grandeur de plus que n'importe quelle optimisation logicielle à matériel constant.

### 6.6 Synthèse des compromis

| Critère | CPU · OpenVINO | CPU · torch.compile | GPU · TensorRT | GPU · torch.compile |
|---|---|---|---|---|
| Débit FP32 | ★★ (× 2,3) | ★ (× 1,3) | ★★★ (× 1,4) | ✗ (× 0,6, voir 6.4) |
| Débit FP16 | — | — | ★★ (× 1,7) | ★★★ (× 2,2) |
| Stabilité | ★★★ | ✗ | ★★★ | ★★★ |
| Exactitude FP32 | identique (10⁻⁵) | identique | identique | identique |
| Préparation | 11 s, une fois | 25 s par processus | 25 à 46 s, une fois par GPU | 42 s par processus |
| Portabilité | CPU x86 (Intel, AMD), ARM | partout où PyTorch tourne | GPU NVIDIA, moteur lié au modèle de carte | GPU NVIDIA/AMD (Triton) |
| Dépendances en production | OpenVINO seul | PyTorch complet | TensorRT + CUDA | PyTorch complet + compilateur |
| Effort de mise en œuvre | export + 3 lignes | **1 ligne** | export + construction du moteur + gestion des buffers | **1 ligne** |

**Recommandations.**

* **Serveur ou poste sans GPU :** ONNX → OpenVINO. Gain net, très stable, faible empreinte en production.
* **Production GPU NVIDIA à fort trafic :** ONNX → TensorRT, en FP16 après validation de la précision. Le
  coût de construction est payé une fois, le moteur est autonome et ses performances prévisibles. Sur un
  GPU récent pas encore bien couvert par la version de TensorRT, vérifier les kernels sélectionnés.
* **Développement, itérations rapides, modèles dynamiques :** torch.compile. Une seule ligne de code,
  aucun export, et le meilleur résultat mesuré ici en FP16. Il faut toutefois mesurer systématiquement,
  car ses heuristiques peuvent jouer contre l'utilisateur (section 6.4).

## 7. Limites

* **Matériel.** Les mesures ont été faites sur une machine locale (CPU hybride, GPU portable Blackwell)
  et non sur Colab. Les accélérations relatives et les mécanismes se transposent ; les chiffres absolus
  non. En particulier, l'avantage de torch.compile FP16 sur TensorRT FP16 pourrait s'inverser sur une T4.
* **Un seul batch (10) et un seul modèle.** Avec des batchs plus grands, le GPU serait mieux occupé et
  la part des transferts diminuerait. Un modèle plus profond ou un *transformer* donnerait d'autres
  rapports de force.
* **50 images.** C'est suffisant pour comparer les pipelines entre eux (prédictions identiques), mais
  trop peu pour estimer la précision absolue : l'intervalle de confiance à 95 % de 60 % sur 50 images est
  d'environ [46 % ; 72 %].
* **Énergie CPU estimée, pas mesurée** (CodeCarbon, sans RAPL sous WSL2/Colab). Elle est surestimée pour
  les pipelines qui chargent fortement le CPU. Les périmètres CPU et GPU diffèrent.
* **Environnement virtualisé** (Docker sous WSL2) et portable soumis à la régulation thermique : c'est
  la source principale de la variabilité CPU et de l'écart de 15 % entre sessions GPU.
* **TorchScript** n'a pas pu être mesuré avec PyTorch 2.16 (API retirée).

## 8. Conclusion

Les quatre chaînes de déploiement ont été mises en œuvre et mesurées selon un protocole commun : mêmes
50 images, même prétraitement, batch de 10, 5 runs indépendants calibrés en durée, référence eager dans
chaque notebook. Toutes **conservent exactement les prédictions** du modèle d'origine (60 % de Top-1,
100 % d'accord entre les variantes, écarts de logits de 10⁻⁵ en FP32 et 10⁻² en FP16).

1. **Le matériel est le premier facteur** : le GPU est 8 à 30 fois plus rapide que le meilleur pipeline
   CPU et, à puissance comparable, consomme nettement moins d'énergie par image (de 2,5 fois moins face à
   OpenVINO à près de 50 fois moins face à l'eager CPU, côté CPU sur la base d'une estimation).
2. **À matériel égal, le middle level fait la différence** : OpenVINO double le débit CPU (× 2,3) et
   TensorRT accélère le GPU de 40 % en FP32 strict, avec une stabilité excellente (CV < 1 %).
3. **La précision FP16 est le levier le plus puissant sur GPU** : jusqu'à × 2,2 sur le débit et
   × 3,4 sur l'énergie, pour une perte numérique sans effet sur les prédictions de cet échantillon.
4. **Les optimisations ne sont pas automatiquement bénéfiques** : torch.compile FP32 sur GPU ralentit
   l'inférence à cause d'une heuristique de format mémoire, ce qu'un diagnostic ciblé a permis d'établir.
5. **La rigueur du protocole conditionne les conclusions** : sans durée minimale par run ni re-chauffe, la
   variabilité atteignait 39 % ; la variabilité entre sessions (15 %) impose une référence mesurée dans
   les mêmes conditions.

Le meilleur pipeline dépend donc du contexte : **ONNX → OpenVINO** pour le CPU, **ONNX → TensorRT** pour
une production GPU stable et autonome, **torch.compile** pour la simplicité et l'itération rapide, à
condition de mesurer.

<div class="pagebreak"></div>

## Annexe A — Environnement logiciel et matériel

| Composant | Version / valeur |
|---|---|
| Système | Linux 6.6 (WSL2) dans Docker, image `python:3.12` ; hôte Windows 11 |
| CPU | Intel Core 7 240H, 16 threads logiques, AVX2 ; 16 threads utilisés par PyTorch et OpenVINO |
| GPU | NVIDIA GeForce RTX 5060 Laptop, compute capability 12.0, 26 SM, 8 Go ; pilote 610.91 |
| Python | 3.12.16 |
| PyTorch / torchvision | 2.16.0+cu132 |
| CUDA / cuDNN | 13.2 / 9.28 |
| Triton | 3.9.0 |
| ONNX | 1.24.0 (opset 18, exporteur `torch.export`, `dynamo=True`) |
| OpenVINO | 2026.5.1 |
| TensorRT | 11.5.0.63 |
| Énergie | nvidia-ml-py (NVML), CodeCarbon 3.3.3 |

Chaque fichier `results/<pipeline>.json` contient la description complète du système, les versions, la
configuration, les empreintes des données et les mesures brutes de chaque run.

## Annexe B — Reproduire les résultats

1. Ouvrir chaque notebook dans Colab grâce aux boutons *Open in Colab* du `README.md` : runtime **CPU**
   pour les notebooks 01 et 02, **GPU T4** pour 03 et 04.
2. `Exécution → Tout exécuter`. Chaque notebook installe ses dépendances, télécharge CIFAR-10 et les poids
   ResNet-18, puis télécharge à la fin ses deux fichiers de résultats (`<pipeline>.json` et `<pipeline>_logits.npz`).
3. Ouvrir `05_Comparaison_Resultats.ipynb` et y déposer les 8 fichiers : il vérifie l'identité des entrées,
   produit les tableaux statistiques et les 10 figures de ce rapport.
4. Hors Colab : `python -c "import sys; sys.path.insert(0,'src'); import compare; compare.make_all('results/local','figures/local')"`,
   puis `python report/build_report.py` pour régénérer ce PDF.

Les résultats de ce rapport sont dans `results/local/`, les notebooks exécutés (avec leurs sorties) dans
`notebooks/executed_local/` et les figures dans `figures/local/`.
