"""
edp_module.py — Module chargé par NetLogo via l'extension py
============================================================
Ce fichier est importé UNE SEULE FOIS au setup par :
    py:run "exec(open('edp_module.py').read())"

Il définit la fonction solve() que NetLogo appelle à chaque tick.
Tout reste en mémoire — pas de fichiers CSV.
"""

import numpy as np


def solve(C_flat, S_flat, Q_flat, nx, ny, D=2.0, dx=1.0, dt=0.1, n_steps=10):
    """
    Résout l'EDP de diffusion-réaction :
        ∂C/∂t = D * ∇²C + S(x,y) - Q(x,y)

    Paramètres (tous reçus depuis NetLogo)
    ---------------------------------------
    C_flat : list[float]  — oxygène actuel, aplati (nx*ny valeurs)
    S_flat : list[float]  — terme source (vaisseaux), aplati
    Q_flat : list[float]  — consommation (cellules), aplati
    nx, ny : int          — dimensions de la grille
    D      : float        — coefficient de diffusion
    dx     : float        — pas spatial
    dt     : float        — pas de temps
    n_steps: int          — sous-itérations par tick NetLogo

    Retourne
    --------
    list[float] — nouvelle grille d'oxygène, aplatie (pour NetLogo)

    Pourquoi des listes aplaties ?
    ------------------------------
    L'extension py de NetLogo ne gère pas les arrays 2D numpy.
    On envoie donc des listes 1D (patch 0, patch 1, ..., patch N)
    et on les reshape en 2D côté Python.
    """

    # 1. Reshape des listes plates en grilles 2D
    C = np.array(C_flat, dtype=float).reshape((ny, nx))
    S = np.array(S_flat, dtype=float).reshape((ny, nx))
    Q = np.array(Q_flat, dtype=float).reshape((ny, nx))

    # 2. Facteurs d'échelle (adapter unités NetLogo → EDP)
    S_scaled = S * 0.1    # production par les vaisseaux
    Q_scaled = Q * 0.02   # consommation par les cellules

    # 3. Vérification de la condition CFL de stabilité
    dt_max = dx**2 / (4.0 * D)
    if dt > dt_max:
        dt = 0.9 * dt_max

    alpha = D * dt / dx**2

    # 4. Boucle de résolution (schéma FTCS explicite)
    for _ in range(n_steps):
        # Conditions aux limites de Neumann (flux nul aux bords)
        # np.pad('edge') duplique les valeurs des bords
        C_pad = np.pad(C, 1, mode='edge')

        # Laplacien discret (stencil à 5 points)
        laplacian = (
            C_pad[2:, 1:-1]      # voisin sud   (i+1, j)
            + C_pad[:-2, 1:-1]   # voisin nord  (i-1, j)
            + C_pad[1:-1, 2:]    # voisin est   (i, j+1)
            + C_pad[1:-1, :-2]   # voisin ouest (i, j-1)
            - 4.0 * C            # centre       (i, j)
        )

        # Mise à jour : diffusion + source - consommation
        C = C + alpha * laplacian + dt * S_scaled - dt * Q_scaled

        # Contraintes physiques : O₂ entre 0 et 100
        C = np.clip(C, 0.0, 100.0)

    # 5. Retour en liste plate pour NetLogo
    return C.flatten().tolist()
