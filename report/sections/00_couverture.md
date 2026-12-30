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
