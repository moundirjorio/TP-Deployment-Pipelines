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
