"""
Tumor MAS coupled to the oxygen PDE in oxygen_pde.py.

Focus: demonstrate cell necrosis driven by local hypoxia.

Biology represented:
  - Healthy tissue cells are *stationary*: they form a structured parenchyma
    and do not migrate. They divide only to fill empty neighboring space
    (contact-inhibited).
  - Tumor cells have phenotypic states:
        PROLIFERATIVE: divide when O2 is sufficient and space is free.
        QUIESCENT:     metabolically slowed under mild hypoxia. They stay
                       on the grid (no death) and resume proliferation if
                       O2 recovers.
        NECROTIC:      severe hypoxia -> dead. NECROTIC cells remain on the
                       grid as debris (they do not lyse).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import LinearSegmentedColormap

import mesa
from mesa import Model, Agent
from mesa.space import MultiGrid
from mesa.datacollection import DataCollector

from oxygen_pde import Microenvironment


# ------------------------------- Agents --------------------------------------

class CellAgent(Agent):
    """A single cell (HEALTHY or TUMOR). Stationary; no movement."""

    def __init__(self, model, ctype):
        super().__init__(model)
        self.ctype = ctype  # "HEALTHY" or "TUMOR"
        self.state = "HEALTHY" if ctype == "HEALTHY" else "PROLIFERATIVE"
        self.age = 0

    # -- thresholds & rates (shared, overridable from run_simulation.py)
    O_NECROSE = 2.0
    O_QUIESCENCE = 12.0
    TUMOR_DIV_PROB = 0.22       # base tumor proliferation (scaled by O2 Hill)
    HEALTHY_DIV_PROB = 0.005
    MUTATION_PROB = 0.001
    TUMOR_MOTILITY = 0.30       # prob. a non-quiescent tumor cell crawls to a
                                # free neighbor each step (healthy stay still)

    def step(self):
        if self.pos is None:
            return
        self.age += 1
        if self.state == "NECROTIC":
            # Necrotic cells remain on the grid as debris (no lysis, no death)
            return
        self.update_state()
        if self.state == "NECROTIC":
            return
        self.reproduce()
        # Tumor motility: PROLIFERATIVE tumor cells crawl up the O2 gradient,
        # which lets the tumor mass spread instead of staying in the middle.
        if self.ctype == "TUMOR" and self.state == "PROLIFERATIVE":
            self.migrate()

    def _local(self, field):
        return field[self.pos[0], self.pos[1]]

    def update_state(self):
        o2 = self._local(self.model.env.oxygen)

        if o2 < self.O_NECROSE:
            self.state = "NECROTIC"
            return

        if self.ctype == "HEALTHY":
            return  # healthy cells stay HEALTHY unless they hit necrosis O2

        # TUMOR phenotype switching (reversible between proliferative/quiescent)
        if o2 < self.O_QUIESCENCE:
            self.state = "QUIESCENT"
        else:
            self.state = "PROLIFERATIVE"

    def reproduce(self):
        if self.state not in ("PROLIFERATIVE", "HEALTHY"):
            return  # quiescent does NOT divide
        free = self._free_neighbor()
        if free is None:
            return  # contact inhibition

        if self.ctype == "TUMOR":
            o2 = self._local(self.model.env.oxygen)
            n, K = 2, 40.0
            fO = (o2 ** n) / (K ** n + o2 ** n)
            p_div = self.TUMOR_DIV_PROB * fO
            if self.random.random() < p_div:
                child = CellAgent(self.model, ctype="TUMOR")
                self.model.grid.place_agent(child, free)
        else:  # HEALTHY
            if self.random.random() < self.HEALTHY_DIV_PROB:
                if self.random.random() < self.MUTATION_PROB:
                    child = CellAgent(self.model, ctype="TUMOR")
                else:
                    child = CellAgent(self.model, ctype="HEALTHY")
                self.model.grid.place_agent(child, free)

    def migrate(self):
        """Tumor cells crawl toward higher O2 with probability TUMOR_MOTILITY."""
        if self.random.random() >= self.TUMOR_MOTILITY:
            return
        free = self._free_neighbor()
        if free is None:
            return
        # Bias toward the highest-O2 free neighbor (chemotaxis up O2 gradient)
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True,
                                                    include_center=False)
        env = self.model.env
        free_neighbors = [p for p in neighbors
                          if not env.veins[p[0], p[1]]
                          and not self.model.grid.get_cell_list_contents(p)]
        if not free_neighbors:
            return
        # 70% of the time go to the best O2 spot, 30% pick at random (noise)
        if self.random.random() < 0.7:
            best = max(free_neighbors, key=lambda p: env.oxygen[p[0], p[1]])
        else:
            best = self.random.choice(free_neighbors)
        self.model.grid.move_agent(self, best)

    def _free_neighbor(self):
        """Return an empty neighbor pixel (no veins, no cells), or None.

        Necrotic debris blocks the pixel — once a region necroses, the core
        stays a hole, which is biologically accurate.
        """
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True,
                                                    include_center=False)
        env = self.model.env
        candidates = [p for p in neighbors
                      if not env.veins[p[0], p[1]]
                      and not self.model.grid.get_cell_list_contents(p)]
        if not candidates:
            return None
        return self.random.choice(candidates)


# ------------------------------- Model ---------------------------------------

class TumorModel(Model):
    def __init__(self, width=80, height=80,
                 initial_tumor=30, healthy_density=0.55, seed=1):
        super().__init__()
        self.width, self.height = width, height
        self.grid = MultiGrid(width, height, torus=False)
        self.env = Microenvironment(width, height, seed=seed)

        # Seed a small tumor near the center, away from veins
        cx, cy = width // 2, height // 2
        placed = 0
        attempts = 0
        while placed < initial_tumor and attempts < initial_tumor * 50:
            attempts += 1
            x = int(np.clip(self.random.gauss(cx, 3), 0, width - 1))
            y = int(np.clip(self.random.gauss(cy, 3), 0, height - 1))
            if self.env.veins[x, y]:
                continue
            cell = CellAgent(self, ctype="TUMOR")
            self.grid.place_agent(cell, (x, y))
            placed += 1

        # Fill tissue with healthy cells (skip vessels)
        for x in range(width):
            for y in range(height):
                if self.env.veins[x, y]:
                    continue
                if self.grid.get_cell_list_contents((x, y)):
                    continue
                if self.random.random() < healthy_density:
                    cell = CellAgent(self, ctype="HEALTHY")
                    self.grid.place_agent(cell, (x, y))

        self.datacollector = DataCollector(model_reporters={
            "HEALTHY":       lambda m: m._count(ctype="HEALTHY", state="HEALTHY"),
            "PROLIFERATIVE": lambda m: m._count(state="PROLIFERATIVE"),
            "QUIESCENT":     lambda m: m._count(state="QUIESCENT"),
            "NECROTIC":      lambda m: m._count(state="NECROTIC"),
        })
        self.running = True

    def _count(self, ctype=None, state=None):
        n = 0
        for a in self.agents:
            if ctype is not None and a.ctype != ctype:
                continue
            if state is not None and a.state != state:
                continue
            n += 1
        return n

    def _build_density_maps(self):
        """Density maps of LIVING (non-necrotic) cells for the PDE consumption."""
        tumor = np.zeros((self.width, self.height))
        healthy = np.zeros((self.width, self.height))
        for a in self.agents:
            if a.pos is None or a.state == "NECROTIC":
                continue
            x, y = a.pos
            if a.ctype == "TUMOR":
                tumor[x, y] += 1
            else:
                healthy[x, y] += 1
        return tumor, healthy

    def step(self):
        self.datacollector.collect(self)
        if not self.agents:
            self.running = False
            return
        tumor, healthy = self._build_density_maps()
        for _ in range(3):
            self.env.step(tumor, healthy)
        self.agents.shuffle_do("step")


# ------------------------- Visualization (H&E-style) -------------------------

TISSUE_BG = LinearSegmentedColormap.from_list(
    "tissue", ["#fbe9ef", "#f3c4d2", "#e89bb4"])

STATE_COLOR = {
    "HEALTHY":       "#d97aa3",   # eosinophilic pink
    "PROLIFERATIVE": "#3a1b5a",   # dense basophilic (dark purple)
    "QUIESCENT":     "#6f4ea1",   # paler purple
    "NECROTIC":      "#3b3b3b",   # dark gray debris
}
STATE_SIZE = {
    "HEALTHY":       12,
    "PROLIFERATIVE": 22,
    "QUIESCENT":     20,
    "NECROTIC":      16,
}


def run_visualization():
    """Standalone runner with default params. Prefer run_simulation.py."""
    model = TumorModel(width=80, height=80,
                       initial_tumor=25, healthy_density=0.55, seed=3)

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(1, 3, width_ratios=[2, 1, 1])
    ax_tissue = fig.add_subplot(gs[0, 0])
    ax_o2 = fig.add_subplot(gs[0, 1])
    ax_pop = fig.add_subplot(gs[0, 2])

    o2_bg = ax_tissue.imshow(model.env.oxygen.T, cmap=TISSUE_BG,
                             origin="lower", vmin=0, vmax=100,
                             interpolation="bilinear")
    vein_rgba = np.zeros((*model.env.veins.shape, 4))
    vein_rgba[..., 0] = 0.75
    vein_rgba[..., 1] = 0.08
    vein_rgba[..., 2] = 0.18
    vein_rgba[..., 3] = model.env.veins.astype(float) * 0.95
    vein_im = ax_tissue.imshow(np.transpose(vein_rgba, (1, 0, 2)),
                               origin="lower", interpolation="nearest")
    cell_scatter = ax_tissue.scatter([], [], s=[], c=[], edgecolors="black",
                                     linewidths=0.3, alpha=0.9)
    ax_tissue.set_xlim(-0.5, model.width - 0.5)
    ax_tissue.set_ylim(-0.5, model.height - 0.5)
    ax_tissue.set_facecolor("#fbe9ef")
    ax_tissue.set_title("Tissue (H&E-like view)")

    im_o2 = ax_o2.imshow(model.env.oxygen.T, cmap="magma",
                         origin="lower", vmin=0, vmax=100)
    ax_o2.set_title("Oxygen field")
    plt.colorbar(im_o2, ax=ax_o2, fraction=0.046, pad=0.04)

    ax_pop.set_title("Population dynamics")
    ax_pop.set_xlabel("Step")
    ax_pop.set_ylabel("# cells")

    from matplotlib.lines import Line2D
    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='', markerfacecolor=c,
               markeredgecolor='black', markersize=7, label=lbl)
        for lbl, c in STATE_COLOR.items()
    ]
    legend_handles.append(Line2D([0], [0], color="#bf142e", lw=2, label="Vein"))
    ax_tissue.legend(handles=legend_handles, loc="lower left",
                     framealpha=0.85, fontsize=8)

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

        ax_tissue.set_title(
            f"Tissue - step {frame+1}  |  cells: {len(model.agents)}")

        im_o2.set_array(model.env.oxygen.T)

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

    anim = animation.FuncAnimation(fig, update, frames=600,
                                   interval=40, repeat=False, blit=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_visualization()
