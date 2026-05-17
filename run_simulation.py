"""
Central runner for the tumor MAS + oxygen PDE simulation.

All tunable parameters live in the CONFIG dict below. Edit values here, then run:

    mesaenv\\Scripts\\python.exe run_simulation.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D

from matplotlib.colors import LinearSegmentedColormap

from oxygen_pde import Microenvironment
from tumeurMAS import TumorModel, STATE_COLOR, STATE_SIZE, TISSUE_BG
import tumeurMAS


def _state_cmap(color, name):
    """Return a colormap going from transparent white to the state's color."""
    return LinearSegmentedColormap.from_list(name, ["#ffffff", color])


STATE_CMAPS = {s: _state_cmap(c, f"cmap_{s}") for s, c in STATE_COLOR.items()}


# =============================================================================
#                              CONFIGURATION
# =============================================================================
CONFIG = {
    # ---------------- Animation ----------------
    "frames":        1600,   # total simulation steps
    "interval_ms":   10,     # delay between frames in ms (lower = faster)
    "repeat":        False,
    "figsize":       (16, 9),
    "density_smooth": 0.8,   # Gaussian sigma applied to density maps (0 = raw)
    "save_to":       None,   # e.g. "tumor_run.mp4" or "tumor_run.gif"; None = display

    # ---------------- Model (grid / populations) ----------------
    "width":             80,
    "height":            80,
    "initial_tumor":     25,
    "healthy_density":   0.55,   # fraction of non-vein pixels seeded with healthy cells
    "seed":              3,
    "pde_substeps":      3,      # PDE iterations per agent step

    # ---------------- Microenvironment (PDE) ----------------
    "D_O2":            1.0,
    "O2_VESSEL":       100.0,
    "K_O2_TUMOR":      0.6,    # tumor cells consume O2 ~30x faster than healthy
    "K_O2_HEALTHY":    0.02,

    # ---------------- Agent thresholds ----------------
    "O_NECROSE":          5.0,    # O2 below this -> NECROTIC (permanent)
    "O_QUIESCENCE":       12.0,   # O2 below this (and above necrose) -> QUIESCENT
    "TUMOR_DIV_PROB":     0.22,   # base proliferation rate (scaled by O2 Hill)
    "HEALTHY_DIV_PROB":   0.005,
    "MUTATION_PROB":      0.001,
    "TUMOR_MOTILITY":     0.30,   # how easily tumor cells crawl (0 = stationary)
}


def apply_config(cfg):
    """Push CONFIG values into the modules' class-level defaults."""
    for k in ("D_O2", "O2_VESSEL", "K_O2_TUMOR", "K_O2_HEALTHY"):
        setattr(Microenvironment, k, cfg[k])

    A = tumeurMAS.CellAgent
    A.O_NECROSE = cfg["O_NECROSE"]
    A.O_QUIESCENCE = cfg["O_QUIESCENCE"]
    A.TUMOR_DIV_PROB = cfg["TUMOR_DIV_PROB"]
    A.HEALTHY_DIV_PROB = cfg["HEALTHY_DIV_PROB"]
    A.MUTATION_PROB = cfg["MUTATION_PROB"]
    A.TUMOR_MOTILITY = cfg["TUMOR_MOTILITY"]


def _density_maps(model):
    """Return one (W, H) count map per cell state."""
    maps = {s: np.zeros((model.width, model.height)) for s in STATE_COLOR}
    for a in model.agents:
        if a.pos is None:
            continue
        x, y = a.pos
        maps[a.state][x, y] += 1
    return maps


def _smooth(arr, sigma):
    """Optional Gaussian blur (uses scipy if sigma > 0, else returns input)."""
    if sigma <= 0:
        return arr
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(arr, sigma=sigma)
    except ImportError:
        return arr


def build_figure(model, cfg):
    """Build the visualization figure and the update() callback."""
    fig = plt.figure(figsize=cfg["figsize"], constrained_layout=True)
    # 3 rows x 3 cols. Tissue spans all 3 rows on the left (2/5 of the width).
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

    # --- Tissue panel (H&E-style)
    o2_bg = ax_tissue.imshow(model.env.oxygen.T, cmap=TISSUE_BG,
                             origin="lower", vmin=0, vmax=cfg["O2_VESSEL"],
                             interpolation="bilinear")
    vein_rgba = np.zeros((*model.env.veins.shape, 4))
    vein_rgba[..., 0] = 0.75
    vein_rgba[..., 1] = 0.08
    vein_rgba[..., 2] = 0.18
    vein_rgba[..., 3] = model.env.veins.astype(float) * 0.95
    ax_tissue.imshow(np.transpose(vein_rgba, (1, 0, 2)),
                     origin="lower", interpolation="nearest")
    cell_scatter = ax_tissue.scatter([], [], s=[], c=[], edgecolors="black",
                                     linewidths=0.3, alpha=0.9)
    ax_tissue.set_xlim(-0.5, model.width - 0.5)
    ax_tissue.set_ylim(-0.5, model.height - 0.5)
    ax_tissue.set_facecolor("#fbe9ef")
    ax_tissue.set_title("Tissue (H&E-like view) - veins in red")

    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', markerfacecolor=c,
               markeredgecolor='black', markersize=7, label=lbl)
        for lbl, c in STATE_COLOR.items()
    ]
    legend_handles.append(Line2D([0], [0], color="#bf142e", lw=2, label="Vein"))
    ax_tissue.legend(handles=legend_handles, loc="lower left",
                     framealpha=0.85, fontsize=8)

    # --- O2 panel
    im_o2 = ax_o2.imshow(model.env.oxygen.T, cmap="magma",
                         origin="lower", vmin=0, vmax=cfg["O2_VESSEL"])
    ax_o2.set_title("Oxygen field")
    ax_o2.set_xticks([]); ax_o2.set_yticks([])
    plt.colorbar(im_o2, ax=ax_o2, fraction=0.046, pad=0.04)

    # --- Population panel (placeholder)
    ax_pop.set_title("Population dynamics")
    ax_pop.set_xlabel("Step")
    ax_pop.set_ylabel("# cells")

    # --- Per-state density maps
    initial_maps = _density_maps(model)
    density_ims = {}
    for state, ax in density_axes.items():
        arr = _smooth(initial_maps[state].T, cfg["density_smooth"])
        density_ims[state] = ax.imshow(
            arr, cmap=STATE_CMAPS[state], origin="lower",
            vmin=0, vmax=max(1.0, arr.max()),
            interpolation="bilinear",
        )
        # Overlay vein outline so the maps are spatially comparable to tissue/O2
        ax.contour(model.env.veins.T, levels=[0.5],
                   colors="#bf142e", linewidths=0.6, alpha=0.7)
        ax.set_title(f"{state} density", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    def update(frame):
        model.step()
        o2_bg.set_array(model.env.oxygen.T)

        xs, ys, cs, ss = [], [], [], []
        for a in model.agents:
            if a.pos is None:
                continue
            xs.append(a.pos[0] + np.random.uniform(-0.25, 0.25))
            ys.append(a.pos[1] + np.random.uniform(-0.25, 0.25))
            cs.append(STATE_COLOR[a.state])
            ss.append(STATE_SIZE[a.state])
        if xs:
            cell_scatter.set_offsets(np.c_[xs, ys])
            cell_scatter.set_sizes(ss)
            cell_scatter.set_color(cs)
        else:
            cell_scatter.set_offsets(np.empty((0, 2)))

        necrotic_count = sum(1 for a in model.agents if a.state == "NECROTIC")
        ax_tissue.set_title(
            f"Tissue - step {frame+1}  |  cells: {len(model.agents)}  |  "
            f"necrotic: {necrotic_count}")

        im_o2.set_array(model.env.oxygen.T)

        # Update per-state density maps
        maps = _density_maps(model)
        for state, im in density_ims.items():
            arr = _smooth(maps[state].T, cfg["density_smooth"])
            im.set_array(arr)
            im.set_clim(0, max(1.0, arr.max()))

        df = model.datacollector.get_model_vars_dataframe()
        ax_pop.clear()
        ax_pop.set_title("Population dynamics")
        ax_pop.set_xlabel("Step")
        ax_pop.set_ylabel("# cells")
        if not df.empty:
            for label, color in STATE_COLOR.items():
                ax_pop.plot(df.index, df[label], color=color, label=label, lw=1.5)
            ax_pop.legend(fontsize=7, loc="upper left")
            ax_pop.grid(True, alpha=0.3)
        return []

    return fig, update


class _PDESubsteppingModel(TumorModel):
    """TumorModel subclass that honors CONFIG['pde_substeps']."""
    _pde_substeps = 3

    def step(self):
        self.datacollector.collect(self)
        if not self.agents:
            self.running = False
            return
        tumor, healthy = self._build_density_maps()
        for _ in range(self._pde_substeps):
            self.env.step(tumor, healthy)
        self.agents.shuffle_do("step")


def main(cfg=CONFIG):
    apply_config(cfg)
    _PDESubsteppingModel._pde_substeps = cfg["pde_substeps"]

    model = _PDESubsteppingModel(
        width=cfg["width"], height=cfg["height"],
        initial_tumor=cfg["initial_tumor"],
        healthy_density=cfg["healthy_density"],
        seed=cfg["seed"],
    )

    fig, update = build_figure(model, cfg)
    anim = animation.FuncAnimation(
        fig, update,
        frames=cfg["frames"],
        interval=cfg["interval_ms"],
        repeat=cfg["repeat"],
        blit=False,
    )

    if cfg["save_to"]:
        print(f"Saving animation to {cfg['save_to']} ...")
        anim.save(cfg["save_to"], fps=max(1, 1000 // cfg["interval_ms"]))
        print("Done.")
    else:
        plt.show()


if __name__ == "__main__":
    main()
