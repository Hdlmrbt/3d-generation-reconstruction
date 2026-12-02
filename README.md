# Génération et reconstruction 3D

## Objectif

Générer des formes 3D simples (nuages de points / voxels), reconstruire un objet réel
photographié avec un smartphone via Gaussian Splatting, puis réduire la taille du
modèle et mesurer la vitesse de rendu.

## Installation

Depuis la racine du dépôt, installer les dépendances dans un environnement Python dédié.

```bash
python -m pip install -r requirements.txt
```

## Lancer les expériences

Pour la génération de formes, exécuter les trois premiers notebooks dans l'ordre.

1. [Préparation des données ModelNet10](notebooks/01_data.ipynb)
2. [Baseline PointNet autoencoder](notebooks/02_baseline.ipynb)
3. [PointNet VAE et comparaison](notebooks/03_model.ipynb)

Pour la reconstruction de l'objet réel, lancer le [notebook Gaussian Splatting et optimisation](notebooks/04_gaussian_05_Optimisation.ipynb) dans Colab avec un GPU.
La [fiche des données](data/README.md) décrit les entrées des deux expériences.

## Résultats principaux

### Génération de formes

| Modèle | Chamfer ↓ | MMD ↓ | COV ↑ |
|---|---|---|---|
| AE + gaussienne | 0.00576 | 0.01014 | 0.327 |
| VAE | 0.00739 | 0.00889 | 0.387 |

Dans cette expérience, le VAE obtient un meilleur MMD et une meilleure couverture,
tandis que l'autoencodeur obtient une distance de Chamfer plus faible. Les mesures
sont disponibles dans les [métriques de la baseline](results/tables/02_baseline_metrics.csv)
et le [tableau comparatif](results/tables/03_comparison.csv).

![Reconstructions de la baseline PointNet](results/figures/02_reconstructions.png)
![Générations de la baseline PointNet](results/figures/02_generated_samples.png)
![Exemples de génération avec le VAE](results/figures/03_generated_vae.png)
![Interpolations avec le VAE](results/figures/03_interpolation.png)

### Reconstruction de l'objet réel

Consulter les [métriques de reconstruction](results/tables/04_gs_metrics.csv), qui
comparent la qualité de rendu et la taille du modèle à 7 000 et 30 000 itérations.

![Rendus Gaussian Splatting](results/figures/04_gs_renders.png)

## Structure du dépôt

- `notebooks/` : notebooks numérotés (données, baseline, modèle, évaluation, démo)
- `src/` : code réutilisable
- `configs/` : paramètres des expériences
- `data/` : fiche des données
- `results/` : figures et tableaux
- `demo/` : application et vidéo
- `report/` : rapport final
- `docs/` : licences, fiche du modèle, réflexion éthique
