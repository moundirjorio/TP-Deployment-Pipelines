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
