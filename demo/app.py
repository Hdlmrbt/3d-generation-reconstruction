"""Démo interactive — Projet 6 : Génération 3D (PointNet-VAE) & Reconstruction (3D Gaussian Splatting).

Lancement depuis la racine du projet :
    python demo/app.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import PointNetVAE  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VAE_CKPT = ROOT / "checkpoints" / "vae.pt"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"
DEMO_DIR = ROOT / "demo"


def load_vae() -> PointNetVAE:
    model = PointNetVAE(latent=128, n_points=1024).to(DEVICE)
    if not VAE_CKPT.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {VAE_CKPT}")
    state = torch.load(VAE_CKPT, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


VAE = load_vae()


def sample_latent(seed: int, temperature: float = 1.0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(1, VAE.latent, generator=gen) * float(temperature)
    return z.to(DEVICE)


@torch.no_grad()
def decode_points(z: torch.Tensor) -> np.ndarray:
    return VAE.decode(z)[0].cpu().numpy()


def make_3d_figure(pts: np.ndarray, title: str, colorscale: str = "Viridis") -> go.Figure:
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(
                    size=2.6,
                    color=pts[:, 2],
                    colorscale=colorscale,
                    opacity=0.92,
                ),
            )
        ]
    )
    axis_cfg = dict(
        showgrid=True,
        zeroline=False,
        showticklabels=False,
        title="",
        backgroundcolor="rgba(245, 247, 250, 0.8)",
    )
    fig.update_layout(
        title=dict(text=title, x=0.5),
        margin=dict(l=0, r=0, t=36, b=0),
        height=480,
        scene=dict(
            xaxis=axis_cfg,
            yaxis=axis_cfg,
            zaxis=axis_cfg,
            aspectmode="data",
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.05)),
        ),
    )
    return fig


def save_ascii_ply(pts: np.ndarray, seed: int) -> str:
    out_path = Path(tempfile.gettempdir()) / f"vae_shape_seed_{int(seed)}.ply"
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        for x, y, z in pts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")
    return str(out_path)


def generate_shape(seed: int, temperature: float, colorscale: str):
    pts = decode_points(sample_latent(seed, temperature))
    fig = make_3d_figure(pts, f"Forme générée (graine = {int(seed)}, σ = {temperature:.2f})", colorscale)
    ply_path = save_ascii_ply(pts, seed)
    return fig, ply_path


def random_seed_and_generate(temperature: float, colorscale: str):
    seed = int(np.random.randint(0, 10000))
    fig, ply_path = generate_shape(seed, temperature, colorscale)
    return seed, fig, ply_path


def interpolate_shapes(seed_a: int, seed_b: int, alpha: float, colorscale: str):
    z_a = sample_latent(seed_a, 1.0)
    z_b = sample_latent(seed_b, 1.0)
    z = (1.0 - float(alpha)) * z_a + float(alpha) * z_b
    pts = decode_points(z)
    title = f"Interpolation (graine {int(seed_a)} → {int(seed_b)} | α = {alpha:.2f})"
    return make_3d_figure(pts, title, colorscale)


def load_compression_table() -> pd.DataFrame | None:
    csv_path = TABLES_DIR / "05_compression.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def find_demo_video() -> str | None:
    for ext in ("*.mp4", "*.webm", "*.mov"):
        matches = sorted(DEMO_DIR.glob(ext))
        if matches:
            return str(matches[0])
    return None


def build_demo() -> gr.Blocks:
    init_fig, init_ply = generate_shape(42, 1.0, "Viridis")
    init_interp = interpolate_shapes(12, 77, 0.5, "Viridis")
    comp_df = load_compression_table()
    demo_video = find_demo_video()

    with gr.Blocks(title="Projet 6 — Génération et reconstruction 3D") as demo:
        gr.Markdown(
            "# Projet 6 — Génération et reconstruction 3D\n"
            "**Équipe :** Houda Lamrabet · Iliass Moumi · Youness Aatoure  \n"
            "Explorez en direct la génération de nuages de points 3D (*PointNet-VAE* sur ModelNet10) "
            "et les résultats de reconstruction réelle par *3D Gaussian Splatting*."
        )

        with gr.Tabs():
            # ── Onglet 1 : Génération VAE ────────────────────────────────────
            with gr.Tab("1. Génération 3D (VAE)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        seed_in = gr.Number(value=42, precision=0, label="Graine aléatoire (seed)")
                        temp_in = gr.Slider(0.3, 1.5, value=1.0, step=0.05, label="Température latente (σ)")
                        cmap_in = gr.Dropdown(
                            choices=["Viridis", "Plasma", "Turbo", "Cividis", "Portland"],
                            value="Viridis",
                            label="Palette de couleurs (hauteur Z)",
                        )
                        with gr.Row():
                            gen_btn = gr.Button("Générer", variant="primary")
                            rand_btn = gr.Button("Graine aléatoire")
                        ply_out = gr.File(value=init_ply, label="Exporter le nuage (.ply)")
                        gr.Markdown(
                            "*Astuce : cliquez-glissez sur le nuage 3D pour le faire pivoter "
                            "et utilisez la molette pour zoomer.*"
                        )
                    with gr.Column(scale=2):
                        plot_gen = gr.Plot(value=init_fig, label="Nuage de 1 024 points")

                gen_btn.click(generate_shape, [seed_in, temp_in, cmap_in], [plot_gen, ply_out])
                seed_in.submit(generate_shape, [seed_in, temp_in, cmap_in], [plot_gen, ply_out])
                temp_in.change(generate_shape, [seed_in, temp_in, cmap_in], [plot_gen, ply_out])
                cmap_in.change(generate_shape, [seed_in, temp_in, cmap_in], [plot_gen, ply_out])
                rand_btn.click(random_seed_and_generate, [temp_in, cmap_in], [seed_in, plot_gen, ply_out])

            # ── Onglet 2 : Interpolation latente ─────────────────────────────
            with gr.Tab("2. Interpolation latente"):
                with gr.Row():
                    with gr.Column(scale=1):
                        seed_a = gr.Number(value=12, precision=0, label="Forme A (graine)")
                        seed_b = gr.Number(value=77, precision=0, label="Forme B (graine)")
                        alpha_in = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="Interpolation α (0 = A → 1 = B)")
                        cmap_i = gr.Dropdown(
                            choices=["Viridis", "Plasma", "Turbo", "Cividis", "Portland"],
                            value="Viridis",
                            label="Palette de couleurs",
                        )
                        interp_btn = gr.Button("Mettre à jour", variant="primary")
                    with gr.Column(scale=2):
                        plot_interp = gr.Plot(value=init_interp, label="Forme interpolée")

                for trigger in (alpha_in.change, cmap_i.change, interp_btn.click, seed_a.submit, seed_b.submit):
                    trigger(interpolate_shapes, [seed_a, seed_b, alpha_in, cmap_i], [plot_interp])

            # ── Onglet 3 : Reconstruction 3D Gaussian Splatting ──────────────
            with gr.Tab("3. Reconstruction 3DGS & Compression"):
                gr.Markdown(
                    "### Scène réelle : peluche panda (90 vues COLMAP · 7 000 itérations · GPU T4)\n"
                    "- **Qualité test :** PSNR **32,62 dB** · SSIM **0,9596** · LPIPS **0,0878**\n"
                    "- **Modèle complet :** 384 942 gaussiennes · 91,0 Mo · 91,6 FPS\n"
                    "- **Meilleur compromis :** SH degré 1 (seuil 0) → **38,2 Mo** (−58 %) · 29,56 dB · 97,8 FPS "
                    "| SH degré 0 → **25,0 Mo** (−72,5 %) · 28,50 dB\n\n"
                    "**Visionneuse 3D temps réel :** glissez votre fichier `point_cloud.ply` dans "
                    "[SuperSplat](https://superspl.at/editor) ou [antimatter15/splat](https://antimatter15.com/splat/)."
                )

                if demo_video:
                    gr.Video(value=demo_video, label="Vidéo de parcours de la scène reconstruite")

                with gr.Row():
                    renders_img = FIGURES_DIR / "04_run3_renders.png"
                    cams_img = FIGURES_DIR / "04_cameras.png"
                    if renders_img.exists():
                        gr.Image(value=str(renders_img), label="Vues de test réelles (haut) vs rendus 3DGS (bas)")
                    if cams_img.exists():
                        gr.Image(value=str(cams_img), label="Trajectoire des 90 caméras COLMAP")

                curve_img = FIGURES_DIR / "05_compression_curve.png"
                if curve_img.exists():
                    gr.Image(value=str(curve_img), label="Courbes qualité (PSNR) et vitesse (FPS) vs taille")

                if comp_df is not None:
                    gr.Dataframe(value=comp_df, label="Tableau complet de compression (05_compression.csv)", interactive=False)

    return demo


if __name__ == "__main__":
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    app = build_demo()
    app.launch(theme=gr.themes.Soft())
