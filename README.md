# Well Log Analysis & Reservoir Characterization Using Python

**Nanawendin Géry Marius OUEDRAOGO**, élève ingénieur en géophysique

Ce projet combine l’analyse pétrophysique et la classification lithologique supervisée sur les diagraphies FORCE 2020. Il détaille l’application au puits pilote 15/9-13 (Sleipner East).

## Résultats

- Une forêt aléatoire entraînée sur 94 puits atteint **73,5 % d’exactitude** et un **F1 macro de 0,466** sur 24 puits distincts.
- Sur 15/9-13, six intervalles gréseux candidats totalisent **47,42 m le long du puits**. Le plus épais s’étend de **2 406,16 à 2 433,82 m**.
- Dans cet intervalle, la saturation en eau médiane selon Archie vaut **47,1 %** pour `Rw = 0,10 Ω·m`, `a = 1` et `m = n = 2`. Cette estimation dépend des hypothèses, et la résistivité de l’eau reste à calibrer.

[Rapport technique (PDF)](Rapport_FORCE_2020_OUEDRAOGO.pdf) · [Résultats du modèle](resultats_lithologie.json) · [Intervalles candidats](intervalles_15_9-13.csv)

![Lithologies et intervalles candidats du puits 15/9-13](intervalles_15_9-13.png)

## Reproduire l’analyse

Télécharger et extraire l’archive LAS depuis le [jeu de données FORCE 2020](https://doi.org/10.5281/zenodo.4351156). Dans les commandes, remplacer `CHEMIN_LAS` par le dossier contenant les fichiers LAS, et exécuter les scripts depuis la racine du dépôt.

```console
python -m pip install -r requirements.txt
python analyser_puits.py "CHEMIN_LAS/15_9-13.las" --figure diagraphies_15_9-13.png
python estimer_vsh.py "CHEMIN_LAS/15_9-13.las"
python classifier_lithologie.py "CHEMIN_LAS" --pilot-output predictions_15_9-13.npz
python reperer_intervalles.py "CHEMIN_LAS/15_9-13.las" predictions_15_9-13.npz
python verifier_intervalles.py "CHEMIN_LAS/15_9-13.las" intervalles_15_9-13.csv
python tester_archie.py "CHEMIN_LAS/15_9-13.las" intervalles_15_9-13.csv
python examiner_reference_rw.py "CHEMIN_LAS/15_9-13.las" intervalles_15_9-13.csv
```

Les fichiers LAS et les prédictions intermédiaires sont générés ou récupérés localement. Les résultats présentés reposent sur un seul découpage des puits et les seuils pétrophysiques sont exploratoires.
