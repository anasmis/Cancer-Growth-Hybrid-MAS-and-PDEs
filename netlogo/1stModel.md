patches-own [ oxygen ] 
turtles-own [ state ] 

to setup
  clear-all
  reset-ticks

 ;Initialisation de l'oxygène
    ask patches [
    set oxygen 100 
    update-visuals
  ]

  ;la colonie initiale 
  create-turtles 20 [
    set shape "circle"
    set state "PROLIFERATIVE"
    set color green
    setxy random-xcor random-ycor
  ]
end

to go
  ; Condition d'arrêt : plus de cellules vivantes
  if not any? turtles [ stop ]

  ; Diffusion de l'oxygène (Modèle EDP)
  diffuse oxygen 0.5

  ; Comportement des agents 
  ask turtles [
    consume-oxygen
    update-state
    reproduce-and-die
    move-chemotaxis
  ]

  ask patches [ update-visuals ]
  tick
end

to update-state
  let O_necrose 0.07
  let O_quiescence 0.5
  let delta_O 0.1 ; Seuil d'hystérésis pour la stabilité 

  if oxygen < O_necrose [
    set state "NECROTIC"
    set color gray
  ]

  ; Logique de transition avec hystérésis
  if state = "PROLIFERATIVE" and oxygen < O_quiescence [
    set state "QUIESCENT"
    set color yellow
  ]
  if state = "QUIESCENT" and oxygen > (O_quiescence + delta_O) [
    set state "PROLIFERATIVE"
    set color green
  ]
end

to reproduce-and-die
  ; Critère : Inhibition de contact (pression mécanique) 
  ; On vérifie s'il y a trop de voisins avant de se diviser
  let density count turtles in-radius 1

  if state = "PROLIFERATIVE" and density < 5 [ 
    let n 2
    let Ko 50
    let fO ((oxygen ^ n) / (Ko ^ n + oxygen ^ n)) ; Fonction de Hill
    if random-float 100 < (5 * fO) [
      hatch 1 [ rt random 360 fd 1 ]
    ]
  ]

  ; Critère : Apoptose (mort programmée) vs Nécrose
  ; L'apoptose peut arriver n'importe quand à un taux faible
  if random-float 1000 < 1 [ die ] 

  if state = "NECROTIC" [
    ; Lyse cellulaire lente (tause de retrait) 
    if random-float 100 < 2 [ die ]
  ]
end

to move-chemotaxis
  ; Migration vers les zones oxygénées 
  if state != "NECROTIC" [
    let target max-one-of neighbors [oxygen]
    if target != nobody [
      face target
      fd 0.1
    ]
  ]
end

to consume-oxygen
  ; Prélèvement local par la cellule
  set oxygen (oxygen - 1)
  if oxygen < 0 [ set oxygen 0 ]
end

to update-visuals
  ; Visualisation du gradient bleu (oxygène)
  set pcolor scale-color blue oxygen 0 100
end