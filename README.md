# Cancer Growth — Hybrid MAS and PDEs

Hybrid agent-based / PDE model of solid tumor growth, coupling a Mesa
multi-agent system for cells with a finite-difference reaction–diffusion
equation for oxygen.

Project for the **2A MIS** curriculum, supervised by **Pr. Salma Chabar**.

**Authors:** Anas Aït Ali · Mohammed Idriss Tahiri

## What it does

Each cell is an autonomous agent (`HEALTHY`, `PROLIFERATIVE`, `QUIESCENT`,
`NECROTIC`) on a 2D grid; oxygen is a continuous field $c(\mathbf{x},t)$
supplied by a generated vascular tree (Dirichlet sources) and consumed by
the cells. The two layers are coupled at every step: agents read the local
$O_2$ to decide their fate, and their density feeds back into the PDE
consumption term. The typical radial structure of a solid tumor —
necrotic core, quiescent ring, proliferative front — emerges from these
local rules.

## Layout

| File | Role |
|---|---|
| `oxygen_pde.py` | Vasculature generator + explicit finite-difference solver for the oxygen PDE |
| `tumeurMAS.py` | Mesa `Agent` / `Model` classes; cell rules |
| `run_simulation.py` | Central runner, `CONFIG` dict, matplotlib animation |
| `generate_report_assets.py` | Runs the full simulation and writes figures, frames, CSV, and the LaTeX numerical-summary table into `figures/` |
| `rapport.tex` / `rapport.pdf` | French report (mathematical theory, NetLogo prototypes, Mesa implementation, results) |
| `netlogo/` | Two earlier NetLogo prototypes (pure NetLogo, then NetLogo + Python coupling) |
| `Internet photos/` | Reference biological images used in the report |

## Quick start

```bash
# 1. Create a Python environment and install the dependencies
python -m venv mesaenv
mesaenv\Scripts\activate          # Windows (use: source mesaenv/bin/activate on Linux/macOS)
pip install -r requirements.txt

# 2. Run the live animation
python run_simulation.py

# 3. Or regenerate all the figures and numerical results used by the report
python generate_report_assets.py
```

Dependencies are pinned in [`requirements.txt`](requirements.txt) (Mesa,
numpy, matplotlib, scipy, pandas).

Tunable parameters (grid size, oxygen thresholds, division probabilities,
mutation rate, motility, …) live in the `CONFIG` dict at the top of
`run_simulation.py`.

## Report

The full write-up, including the mathematical model, the NetLogo and
Mesa implementations, and the numerical results, is in
[`rapport.pdf`](rapport.pdf). The embedded animations require a PDF
reader that supports JavaScript (Adobe Acrobat Reader or Okular) —
browser PDF viewers will ignore them.

To rebuild the report:
```bash
pdflatex rapport.tex
pdflatex rapport.tex   # second pass for cross-references
```
