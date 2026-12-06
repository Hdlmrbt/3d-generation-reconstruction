# Lire les métriques de génération 3D

Le [tableau comparatif](../results/tables/03_comparison.csv) distingue la reconstruction d'un objet de test et la génération de nouveaux objets.

| Métrique | Ce qu'elle mesure | Sens |
| --- | --- | --- |
| Chamfer de test | Pour chaque objet de test, distance entre son nuage de points et sa reconstruction. Le [calcul](../src/losses.py) additionne les moyennes des distances quadratiques au plus proche voisin dans les deux sens. | Plus bas = reconstructions plus proches des entrées. |
| MMD (Minimum Matching Distance) | Pour chaque nuage de référence, distance de Chamfer au meilleur nuage généré, puis moyenne sur les références. | Plus bas = meilleurs rapprochements avec les références. |
| COV (Coverage) | Chaque nuage généré désigne sa référence la plus proche. COV est la fraction de références distinctes ainsi désignées. | Plus haut = davantage de références couvertes. |

Le VAE couvre davantage de références et obtient une MMD plus faible dans cette expérience, tandis que l'autoencodeur obtient une Chamfer de test plus faible. Les métriques répondent à des questions différentes : ce résultat ne désigne pas un modèle meilleur partout.

Pour comparer deux essais, conserver le même ensemble de test, la même normalisation, le même nombre de points par nuage et le même nombre de nuages générés. Dans [l'implémentation](../src/metrics.py), le paramètre `chunk` découpe le calcul par lots pour limiter la mémoire ; il ne change pas les références évaluées.
