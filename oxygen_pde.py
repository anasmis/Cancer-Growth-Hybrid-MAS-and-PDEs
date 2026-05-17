"""
Oxygen PDE module.

Reaction-diffusion field for the tumor MAS:
  - Oxygen (O2): supplied by blood vessels (veins) as Dirichlet sources,
    consumed by all living (non-necrotic) cells.

The vasculature is modeled as a *branching tree of vein segments* (line sources),
not isolated points, so the oxygen field looks like a real perfused tissue slice.

This module is imported by tumeurMAS.py. It can also be run standalone to
visualize the oxygen field alone (no agents).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ----------------------- Vasculature -----------------------------------------

def _rasterize_segment(mask, p0, p1):
    """Draw a line segment (Bresenham-like) into a boolean mask."""
    x0, y0 = p0
    x1, y1 = p1
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    xs = np.linspace(x0, x1, n).astype(int)
    ys = np.linspace(y0, y1, n).astype(int)
    h, w = mask.shape
    xs = np.clip(xs, 0, h - 1)
    ys = np.clip(ys, 0, w - 1)
    mask[xs, ys] = True


def generate_vein_network(width, height, rng=None, n_main=2, depth=4):
    """Generate a branching vascular tree as a boolean mask of vessel pixels.

    Main "arteries" cross the tissue; each recursively sprouts shorter
    branches at decreasing angles, mimicking a vascular bed.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    mask = np.zeros((width, height), dtype=bool)

    def grow(p, angle, length, depth_left):
        if depth_left == 0 or length < 2:
            return
        p2 = (p[0] + length * np.cos(angle), p[1] + length * np.sin(angle))
        _rasterize_segment(mask, (int(p[0]), int(p[1])),
                           (int(p2[0]), int(p2[1])))
        for sign in (-1, 1):
            child_angle = angle + sign * rng.uniform(0.3, 0.7)
            child_len = length * rng.uniform(0.45, 0.65)
            grow(p2, child_angle, child_len, depth_left - 1)

    for _ in range(n_main):
        side = rng.integers(0, 4)
        if side == 0:
            start = (0, rng.integers(height // 4, 3 * height // 4))
            angle = rng.uniform(-0.4, 0.4)
        elif side == 1:
            start = (width - 1, rng.integers(height // 4, 3 * height // 4))
            angle = np.pi + rng.uniform(-0.4, 0.4)
        elif side == 2:
            start = (rng.integers(width // 4, 3 * width // 4), 0)
            angle = np.pi / 2 + rng.uniform(-0.4, 0.4)
        else:
            start = (rng.integers(width // 4, 3 * width // 4), height - 1)
            angle = -np.pi / 2 + rng.uniform(-0.4, 0.4)
        grow(start, angle, length=max(width, height) * 0.5, depth_left=depth)
    return mask


# ----------------------- PDE field -------------------------------------------

class Microenvironment:
    """Holds the oxygen reaction-diffusion field and the vasculature."""

    # Field parameters (dimensionless, tuned for stability with dt=0.1, dx=1)
    D_O2 = 1.0
    O2_VESSEL = 100.0          # Dirichlet value on vein pixels

    # Consumption coefficients
    K_O2_TUMOR = 0.25
    K_O2_HEALTHY = 0.02

    HYPOXIA_THRESHOLD = 15.0   # below this, tumor goes quiescent

    def __init__(self, width, height, seed=0):
        self.width = width
        self.height = height
        self.dx = 1.0
        self.dt = 0.1
        self.rng = np.random.default_rng(seed)

        self.veins = generate_vein_network(width, height, rng=self.rng)

        self.oxygen = np.full((width, height), 40.0)
        self.oxygen[self.veins] = self.O2_VESSEL

    @staticmethod
    def _laplacian(f):
        return (np.roll(f, 1, axis=0) + np.roll(f, -1, axis=0)
                + np.roll(f, 1, axis=1) + np.roll(f, -1, axis=1)
                - 4.0 * f)

    def step(self, cells_tumor, cells_healthy):
        """Advance the O2 PDE one timestep.

        cells_tumor, cells_healthy: (W, H) arrays of living cell counts per pixel.
        """
        lap = self._laplacian(self.oxygen)
        consumption = (self.K_O2_TUMOR * cells_tumor
                       + self.K_O2_HEALTHY * cells_healthy) * self.oxygen
        self.oxygen += self.dt * (self.D_O2 * lap - consumption)
        # Dirichlet: veins held at O2_VESSEL
        self.oxygen[self.veins] = self.O2_VESSEL
        np.clip(self.oxygen, 0.0, self.O2_VESSEL, out=self.oxygen)


# ----------------------- Standalone preview ----------------------------------

if __name__ == "__main__":
    W, H = 80, 80
    env = Microenvironment(W, H, seed=3)
    tumor = np.zeros((W, H))
    tumor[W // 2 - 6: W // 2 + 6, H // 2 - 6: H // 2 + 6] = 1.0
    healthy = (np.random.rand(W, H) < 0.3).astype(float)

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(env.oxygen.T, cmap="magma", origin="lower", vmin=0, vmax=100)
    ax.contour(env.veins.T, levels=[0.5], colors="red", linewidths=0.8)
    ax.set_title("Oxygen field (veins in red)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    def update(frame):
        env.step(tumor, healthy)
        im.set_array(env.oxygen.T)
        return [im]

    ani = animation.FuncAnimation(fig, update, frames=300, interval=40, blit=False)
    plt.tight_layout()
    plt.show()
