"""
Generate all figures, animation frames, and numerical results needed by rapport.tex.

Outputs (under figures/):
  - vasculature.png             standalone vein + O2 field figure
  - snapshot_tXXXX.png          hero snapshots at selected steps (full 7-panel)
  - panels_final.png            final state, 7-panel figure (high-res)
  - populations.png             time series of HEALTHY/PROLIF/QUIES/NECROTIC
  - necrotic_radius.png         necrotic radius vs. step
  - density_final.png           four density maps at final step
  - frames/frame_XXX.png        sequence of frames for \animategraphics
  - timeseries.csv              raw time-series data
  - numerical_summary.txt       printed numerical results (also echoed to stdout)

Run:
    mesaenv\\Scripts\\python.exe generate_report_assets.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

import tumeurMAS
from tumeurMAS import TumorModel, STATE_COLOR, STATE_SIZE, TISSUE_BG
from oxygen_pde import Microenvironment
from run_simulation import CONFIG, apply_config, _PDESubsteppingModel


# -----------------------------------------------------------------------------
# Output folders
# -----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
FRAMES_DIR = os.path.join(FIG_DIR, "frames")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# Schedule
# -----------------------------------------------------------------------------
TOTAL_STEPS = CONFIG["frames"]                  # 1600 by default
SNAPSHOT_STEPS = [0, 50, 200, 400, 800, 1200, 1600]
# Frames for \animategraphics: ~60 frames over the run
FRAME_STRIDE = max(1, TOTAL_STEPS // 60)


# -----------------------------------------------------------------------------
# Colormaps and helpers
# -----------------------------------------------------------------------------
def _state_cmap(color, name):
    return LinearSegmentedColormap.from_list(name, ["#ffffff", color])

STATE_CMAPS = {s: _state_cmap(c, f"cmap_{s}") for s, c in STATE_COLOR.items()}


def density_maps(model):
    maps = {s: np.zeros((model.width, model.height)) for s in STATE_COLOR}
    for a in model.agents:
        if a.pos is None:
            continue
        x, y = a.pos
        maps[a.state][x, y] += 1
    return maps


def smooth(arr, sigma=0.8):
    if sigma <= 0:
        return arr
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(arr, sigma=sigma)
    except ImportError:
        return arr


def render_full_panel(model, step_idx, history_df, save_path, title_suffix=""):
    """Render the same 7-panel figure as run_simulation.py and save to disk."""
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, width_ratios=[2, 1, 1])
    ax_tissue = fig.add_subplot(gs[:, 0])
    ax_o2 = fig.add_subplot(gs[0, 1])
    ax_pop = fig.add_subplot(gs[0, 2])
    ax_healthy = fig.add_subplot(gs[1, 1])
    ax_prolif = fig.add_subplot(gs[1, 2])
    ax_quies = fig.add_subplot(gs[2, 1])
    ax_necro = fig.add_subplot(gs[2, 2])
    density_axes = {
        "HEALTHY":       ax_healthy,
        "PROLIFERATIVE": ax_prolif,
        "QUIESCENT":     ax_quies,
        "NECROTIC":      ax_necro,
    }

    ax_tissue.imshow(model.env.oxygen.T, cmap=TISSUE_BG, origin="lower",
                     vmin=0, vmax=CONFIG["O2_VESSEL"], interpolation="bilinear")
    vein_rgba = np.zeros((*model.env.veins.shape, 4))
    vein_rgba[..., 0] = 0.75
    vein_rgba[..., 1] = 0.08
    vein_rgba[..., 2] = 0.18
    vein_rgba[..., 3] = model.env.veins.astype(float) * 0.95
    ax_tissue.imshow(np.transpose(vein_rgba, (1, 0, 2)),
                     origin="lower", interpolation="nearest")

    xs, ys, cs, ss = [], [], [], []
    rng = np.random.default_rng(0)
    for a in model.agents:
        if a.pos is None:
            continue
        xs.append(a.pos[0] + rng.uniform(-0.25, 0.25))
        ys.append(a.pos[1] + rng.uniform(-0.25, 0.25))
        cs.append(STATE_COLOR[a.state])
        ss.append(STATE_SIZE[a.state])
    if xs:
        ax_tissue.scatter(xs, ys, s=ss, c=cs, edgecolors="black",
                          linewidths=0.3, alpha=0.9)
    ax_tissue.set_xlim(-0.5, model.width - 0.5)
    ax_tissue.set_ylim(-0.5, model.height - 0.5)
    ax_tissue.set_facecolor("#fbe9ef")

    necro = sum(1 for a in model.agents if a.state == "NECROTIC")
    ax_tissue.set_title(
        f"Tissu - pas {step_idx}  |  cellules: {len(model.agents)}  |  "
        f"necrosees: {necro}{title_suffix}")
    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', markerfacecolor=c,
               markeredgecolor='black', markersize=7, label=lbl)
        for lbl, c in STATE_COLOR.items()
    ]
    legend_handles.append(Line2D([0], [0], color="#bf142e", lw=2, label="Vaisseau"))
    ax_tissue.legend(handles=legend_handles, loc="lower left",
                     framealpha=0.85, fontsize=8)

    im_o2 = ax_o2.imshow(model.env.oxygen.T, cmap="magma", origin="lower",
                         vmin=0, vmax=CONFIG["O2_VESSEL"])
    ax_o2.set_title("Champ d'oxygene")
    ax_o2.set_xticks([]); ax_o2.set_yticks([])
    plt.colorbar(im_o2, ax=ax_o2, fraction=0.046, pad=0.04)

    ax_pop.set_title("Dynamique des populations")
    ax_pop.set_xlabel("Pas")
    ax_pop.set_ylabel("# cellules")
    if not history_df.empty:
        for label, color in STATE_COLOR.items():
            ax_pop.plot(history_df.index, history_df[label], color=color,
                        label=label, lw=1.5)
        ax_pop.legend(fontsize=7, loc="upper left")
        ax_pop.grid(True, alpha=0.3)

    maps = density_maps(model)
    for state, ax in density_axes.items():
        arr = smooth(maps[state].T, 0.8)
        ax.imshow(arr, cmap=STATE_CMAPS[state], origin="lower",
                  vmin=0, vmax=max(1.0, arr.max()), interpolation="bilinear")
        ax.contour(model.env.veins.T, levels=[0.5], colors="#bf142e",
                   linewidths=0.6, alpha=0.7)
        ax.set_title(f"Densite {state}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def render_vasculature(model, save_path):
    """Standalone figure: veins + steady-state-like oxygen field (initial)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    axes[0].imshow(model.env.veins.T, cmap="Reds", origin="lower")
    axes[0].set_title("Reseau vasculaire genere")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    im = axes[1].imshow(model.env.oxygen.T, cmap="magma", origin="lower",
                        vmin=0, vmax=CONFIG["O2_VESSEL"])
    axes[1].contour(model.env.veins.T, levels=[0.5], colors="#bf142e",
                    linewidths=0.7)
    axes[1].set_title("Champ d'oxygene initial")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def render_populations(history_df, save_path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for label, color in STATE_COLOR.items():
        ax.plot(history_df.index, history_df[label], color=color,
                label=label, lw=1.8)
    ax.set_xlabel("Pas de simulation")
    ax.set_ylabel("Nombre de cellules")
    ax.set_title("Evolution des populations par etat")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def render_necrotic_radius(radii, save_path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    steps = np.arange(len(radii))
    ax.plot(steps, radii, color="#3b3b3b", lw=1.8)
    ax.set_xlabel("Pas de simulation")
    ax.set_ylabel("Rayon necrotique (pixels)")
    ax.set_title("Croissance de la zone necrotique")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def render_density_final(model, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    maps = density_maps(model)
    for ax, (state, _) in zip(axes.flat, STATE_COLOR.items()):
        arr = smooth(maps[state].T, 0.8)
        ax.imshow(arr, cmap=STATE_CMAPS[state], origin="lower",
                  vmin=0, vmax=max(1.0, arr.max()), interpolation="bilinear")
        ax.contour(model.env.veins.T, levels=[0.5], colors="#bf142e",
                   linewidths=0.6, alpha=0.7)
        ax.set_title(f"Densite {state}")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Cartes de densite par etat (pas final)")
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def necrotic_radius(model):
    """Radius of gyration of necrotic cells (approximation of necrotic zone)."""
    pts = [a.pos for a in model.agents if a.state == "NECROTIC" and a.pos is not None]
    if len(pts) < 2:
        return 0.0
    arr = np.array(pts, dtype=float)
    c = arr.mean(axis=0)
    return float(np.sqrt(((arr - c) ** 2).sum(axis=1).mean()))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    apply_config(CONFIG)
    _PDESubsteppingModel._pde_substeps = CONFIG["pde_substeps"]

    model = _PDESubsteppingModel(
        width=CONFIG["width"], height=CONFIG["height"],
        initial_tumor=CONFIG["initial_tumor"],
        healthy_density=CONFIG["healthy_density"],
        seed=CONFIG["seed"],
    )

    # 1) Vasculature figure (computed before stepping the model)
    print("[1/5] Rendering vasculature figure...")
    render_vasculature(model, os.path.join(FIG_DIR, "vasculature.png"))

    # 2) Step the model, save frames + snapshots + radii
    print(f"[2/5] Running simulation: {TOTAL_STEPS} steps "
          f"(snapshot stride = {FRAME_STRIDE})...")
    radii = []
    frame_index = 0
    snapshot_set = set(SNAPSHOT_STEPS)
    first_necrosis_step = None
    max_pop = 0

    for step in range(TOTAL_STEPS + 1):
        history_df = model.datacollector.get_model_vars_dataframe()
        pop = len(model.agents)
        max_pop = max(max_pop, pop)
        radii.append(necrotic_radius(model))

        if (first_necrosis_step is None and
                any(a.state == "NECROTIC" for a in model.agents)):
            first_necrosis_step = step

        if step in snapshot_set:
            path = os.path.join(FIG_DIR, f"snapshot_t{step:04d}.png")
            render_full_panel(model, step, history_df, path)
            print(f"  saved {os.path.basename(path)}  (cells={pop})")

        if step % FRAME_STRIDE == 0 and frame_index < 999:
            path = os.path.join(FRAMES_DIR, f"frame_{frame_index:03d}.png")
            render_full_panel(model, step, history_df, path)
            frame_index += 1

        if step < TOTAL_STEPS:
            model.step()

    # 3) Final panel (large)
    print("[3/5] Rendering final panel...")
    history_df = model.datacollector.get_model_vars_dataframe()
    render_full_panel(model, TOTAL_STEPS, history_df,
                      os.path.join(FIG_DIR, "panels_final.png"))
    render_density_final(model, os.path.join(FIG_DIR, "density_final.png"))

    # 4) Time series & necrotic radius
    print("[4/5] Rendering time series...")
    render_populations(history_df, os.path.join(FIG_DIR, "populations.png"))
    render_necrotic_radius(radii, os.path.join(FIG_DIR, "necrotic_radius.png"))

    # CSV dump
    csv_path = os.path.join(FIG_DIR, "timeseries.csv")
    history_df.to_csv(csv_path, index_label="step")

    # 5) Numerical summary
    print("[5/5] Numerical summary...")
    final = history_df.iloc[-1]
    total_final = int(final.sum())

    lines = []
    lines.append("=" * 60)
    lines.append("  RESUME NUMERIQUE DE LA SIMULATION")
    lines.append("=" * 60)
    lines.append(f"Domaine                    : {CONFIG['width']} x {CONFIG['height']}")
    lines.append(f"Nombre total de pas        : {TOTAL_STEPS}")
    lines.append(f"Seed                       : {CONFIG['seed']}")
    lines.append("")
    lines.append("Comptages finaux par etat :")
    for state in STATE_COLOR:
        n = int(final[state])
        pct = 100.0 * n / max(1, total_final)
        lines.append(f"  {state:<14s} : {n:6d}   ({pct:5.1f} %)")
    lines.append(f"  {'TOTAL':<14s} : {total_final:6d}")
    lines.append("")
    lines.append(f"Population maximale        : {max_pop}")
    lines.append(f"Premiere necrose au pas    : "
                 f"{first_necrosis_step if first_necrosis_step is not None else 'jamais'}")
    lines.append(f"Rayon necrotique final     : {radii[-1]:.2f} pixels")
    lines.append(f"Rayon necrotique maximal   : {max(radii):.2f} pixels")
    lines.append("")
    lines.append(f"Nombre de frames d'animation : {frame_index}")
    lines.append(f"Dossier figures             : {FIG_DIR}")
    summary = "\n".join(lines)

    print()
    print(summary)
    with open(os.path.join(FIG_DIR, "numerical_summary.txt"), "w",
              encoding="utf-8") as f:
        f.write(summary)

    # LaTeX-formatted summary table for \input in rapport.tex
    table_lines = []
    table_lines.append(r"\begin{table}[H]")
    table_lines.append(r"\centering")
    table_lines.append(r"\caption{Synthese numerique de la simulation "
                       r"($" + str(CONFIG["width"]) + r" \times " +
                       str(CONFIG["height"]) + r"$, "
                       + str(TOTAL_STEPS) + r" pas, seed = "
                       + str(CONFIG["seed"]) + r").}")
    table_lines.append(r"\label{tab:numres}")
    table_lines.append(r"\begin{tabular}{lr}")
    table_lines.append(r"\toprule")
    table_lines.append(r"Grandeur & Valeur \\")
    table_lines.append(r"\midrule")
    for state in STATE_COLOR:
        n = int(final[state])
        pct = 100.0 * n / max(1, total_final)
        table_lines.append(
            f"Cellules {state} (final) & {n} ({pct:.1f}\\%) \\\\")
    table_lines.append(
        f"Total cellules (final) & {total_final} \\\\")
    table_lines.append(r"\midrule")
    table_lines.append(f"Population maximale & {max_pop} \\\\")
    first_n = (str(first_necrosis_step)
               if first_necrosis_step is not None else "n.a.")
    table_lines.append(f"Premier pas avec necrose & {first_n} \\\\")
    table_lines.append(
        f"Rayon necrotique final (pixels) & {radii[-1]:.2f} \\\\")
    table_lines.append(
        f"Rayon necrotique max (pixels) & {max(radii):.2f} \\\\")
    table_lines.append(r"\bottomrule")
    table_lines.append(r"\end{tabular}")
    table_lines.append(r"\end{table}")
    with open(os.path.join(FIG_DIR, "numerical_summary_table.tex"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(table_lines))

    print()
    print(f"Done. {frame_index} animation frames written to {FRAMES_DIR}")


if __name__ == "__main__":
    main()
