; ============================================================
; MODÉLISATION HYBRIDE — Extension py (Méthode 1)
; NetLogo appelle Python pour résoudre l'EDP de diffusion
; ============================================================
; PRÉREQUIS :
;   1. NetLogo 6.2+ avec l'extension py installée
;   2. Python 3.x avec numpy (pip install numpy)
;   3. Placer edp_module.py dans le MÊME dossier que ce .nlogo
; ============================================================

extensions [py]

globals [
  world-dim
]

patches-own [
  oxygen
  oxygen-source
  consumption-rate
]

turtles-own [
  cell-type
  state
  mutation-risk
]

; ============================================================
; SETUP
; ============================================================
to setup
  clear-all
  reset-ticks

  set world-dim world-width

  ; --- Démarrer Python et charger le module EDP ---
  py:setup py:python
  py:run "import numpy as np"
  py:run "exec(open('edp_module.py').read())"

  ; --- Initialiser les patchs ---
  ask patches [
    set oxygen 100
    ifelse (distancexy 0 0 < 5)
        or (distancexy 12 8 < 4)
        or (distancexy -10 -7 < 3)
      [ set oxygen-source 20 ]
      [ set oxygen-source 0 ]
    set consumption-rate 0
    update-patch-color
  ]

  ; --- Cellules saines ---
  create-turtles 200 [
    set shape "circle"
    set size 0.6
    set cell-type "HEALTHY"
    set state "NORMAL"
    set color pink
    set mutation-risk 0
    setxy random-xcor random-ycor
  ]

  ; --- Foyer tumoral initial ---
  create-turtles 10 [
    set shape "circle"
    set size 0.8
    set cell-type "TUMOR"
    set state "PROLIFERATIVE"
    set color green
    set mutation-risk 1
    setxy (random 5 - 2) (random 5 - 2)
  ]
end

; ============================================================
; GO — Boucle principale
; ============================================================
to go
  if not any? turtles with [cell-type = "TUMOR"] and ticks > 0 [ stop ]

  ; Phase 1 : consommation locale
  compute-consumption

  ; Phase 2 : résolution EDP via Python
  solve-edp-python

  ; Phase 3 : comportement des agents
  ask turtles [
    ifelse cell-type = "TUMOR"
      [ tumor-behavior ]
      [ healthy-behavior ]
  ]

  ; Phase 4 : visuel
  ask patches [ update-patch-color ]
  tick
end

; ============================================================
; COUPLAGE NETLOGO → PYTHON → NETLOGO
; ============================================================
to compute-consumption
  ask patches [ set consumption-rate 0 ]
  ask turtles [
    let r 0
    if cell-type = "TUMOR" [
      if state = "PROLIFERATIVE" [ set r 3.0 ]
      if state = "QUIESCENT"     [ set r 1.0 ]
      if state = "NECROTIC"      [ set r 0 ]
    ]
    if cell-type = "HEALTHY" [ set r 0.5 ]
    ask patch-here [
      set consumption-rate consumption-rate + r
    ]
  ]
end

to solve-edp-python
  ; 1) Aplatir les grilles de patchs en listes
  let sorted-patches sort patches
  let oxygen-list      map [p -> [oxygen]           of p] sorted-patches
  let source-list      map [p -> [oxygen-source]    of p] sorted-patches
  let consumption-list map [p -> [consumption-rate] of p] sorted-patches

  ; 2) Envoyer à Python via py:set
  py:set "C_flat" oxygen-list
  py:set "S_flat" source-list
  py:set "Q_flat" consumption-list
  py:set "nx"     world-dim
  py:set "ny"     world-dim

  ; 3) Appeler solve() et récupérer le résultat
  let result py:runresult "solve(C_flat, S_flat, Q_flat, nx, ny, D=2.0, dx=1.0, dt=0.1, n_steps=10)"

  ; 4) Réécrire l'oxygène dans les patchs
  let i 0
  foreach sorted-patches [ p ->
    ask p [
      set oxygen item i result
    ]
    set i i + 1
  ]
end

; ============================================================
; CELLULES TUMORALES
; ============================================================
to tumor-behavior
  consume-oxygen-tumor
  update-tumor-state
  tumor-reproduce-and-die
  move-chemotaxis
end

to consume-oxygen-tumor
  let rate 2.0
  if state = "PROLIFERATIVE" [ set rate 3.0 ]
  if state = "QUIESCENT"     [ set rate 1.0 ]
  if state = "NECROTIC"      [ set rate 0 ]
  set oxygen max list 0 (oxygen - rate)
end

to update-tumor-state
  let O_necrose 25
  let O_quiescence 40
  let delta_O 5

  if oxygen < O_necrose [
    set state "NECROTIC"
    set color gray
    set size 0.5
  ]
  if state = "PROLIFERATIVE" and oxygen < O_quiescence [
    set state "QUIESCENT"
    set color yellow
  ]
  if state = "QUIESCENT" and oxygen > (O_quiescence + delta_O) [
    set state "PROLIFERATIVE"
    set color green
  ]
end

to tumor-reproduce-and-die
  let density count turtles-on neighbors

  if state = "PROLIFERATIVE" and density < 6 [
    let n 2
    let Ko 50
    let fO ((oxygen ^ n) / (Ko ^ n + oxygen ^ n))
    if random-float 100 < (5 * fO) [
      hatch 1 [
        rt random 360
        fd 0.5 + random-float 0.5
        set mutation-risk 1
      ]
    ]
  ]

  if random-float 1000 < 1 [ die ]

  if state = "NECROTIC" [
    if random-float 100 < 2 [ die ]
  ]
end

; ============================================================
; CELLULES SAINES
; ============================================================
to healthy-behavior
  consume-oxygen-healthy
  update-healthy-state
  check-mutation
end

to consume-oxygen-healthy
  set oxygen max list 0 (oxygen - 0.5)
end

to update-healthy-state
  ifelse oxygen < 20
    [ set state "STRESSED"  set color orange ]
    [ set state "NORMAL"    set color pink ]
end

to check-mutation
  let tumor-neighbors count turtles in-radius 2 with [cell-type = "TUMOR"]
  let proximity-factor tumor-neighbors / 10

  let hypoxia-factor 0
  if oxygen < 30 [
    set hypoxia-factor (30 - oxygen) / 30
  ]

  let base-rate 0.001
  set mutation-risk mutation-risk +
    base-rate * (1 + 5 * proximity-factor + 3 * hypoxia-factor)

  if mutation-risk > 1 [
    set cell-type "TUMOR"
    set state "PROLIFERATIVE"
    set color green
    set size 0.8
  ]
end

; ============================================================
; PROCÉDURES COMMUNES
; ============================================================
to move-chemotaxis
  if state != "NECROTIC" [
    let target max-one-of neighbors [oxygen]
    if target != nobody [
      face target
      fd 0.02
    ]
  ]
end

to update-patch-color
  set pcolor scale-color blue oxygen 0 100
end