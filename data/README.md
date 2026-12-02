# Fiche des données

## ModelNet10

Le projet utilise trois classes de [ModelNet10](https://modelnet.cs.princeton.edu/)
(`chair`, `table`, `toilet`). Le [notebook de préparation](../notebooks/01_data.ipynb)
télécharge les données et échantillonne 1 024 points par objet. Les effectifs par
classe sont disponibles dans le [tableau des données](../results/tables/01_dataset_stats.csv).

## Photos de la scène réelle

Les [photos de l'objet](../photos_objet/) ont été prises avec un smartphone sur
fond uni et sous lumière douce. Le notebook de reconstruction les utilise pour
la préparation de la scène avec COLMAP et l'entraînement Gaussian Splatting.
