# Reconnaissance de gestes IMU sur ESP32

Un ESP32 relié à un MPU6050 (accéléromètre + gyroscope) reconnaît 6 gestes, seul, sans PC :
**bruit** (pas de geste), **cercle**, **eclair**, **expe**, **huit** et **triangle**.

Le modèle embarqué est un **GRU** de 14 214 paramètres, entraîné sur les données de 7 personnes. Trois architectures ont été comparées (voir le [benchmark](#benchmark--mlp-cnn-1d-et-gru)) : le CNN 1D obtient la meilleure précision, le GRU est le plus petit.

| | Précision sur le test (1175 répétitions) |
|---|---|
| GRU en float32 (PC) | **91,6 %** |
| GRU quantifié en int8 (ESP32) | **91,7 %** |

Sur l'ESP32, une prédiction prend 53 ms. Les poids int8 occupent 16,5 Ko.

## Dataset

Les données sont dans un dépôt séparé : **[Pacotiber/Dataset_mpu_movement](https://github.com/Pacotiber/Dataset_mpu_movement)**.
Elles viennent de 7 personnes (Paco, Romain, Maxime, Jolann, Aude, Oscar, Mahel) : 6052 répétitions, rangées par personne et par classe.

Pour s'en servir ici, clone-le dans `data/` :

```
git clone https://github.com/Pacotiber/Dataset_mpu_movement data/Dataset_mpu_movement
uv run python acquisition/make_repo_dataset.py
```

`make_repo_dataset.py` réunit les 7 personnes dans un seul dataset, dans `data/dataset/`. Les données n'ont pas toutes le même format, donc il les met d'abord dans un format commun :

- tout passe à **100 Hz** (les données à 300 Hz sont moyennées par 3) ;
- **une répétition = une fenêtre de 200 échantillons (2 s)**, recadrée au centre, ou complétée en répétant le dernier échantillon ;
- chaque axe est **normalisé en z-score sur la répétition elle-même**. Certaines personnes avaient déjà normalisé leurs fichiers, avec des statistiques inconnues : c'est la seule normalisation commune possible ;
- le split train/test (80/20) est tiré par classe. Une répétition synthétique reste du même côté que la répétition réelle dont elle vient.

Résultat : 4877 répétitions d'entraînement (dont 688 mises de côté pour la validation) et 1175 de test.

## Benchmark : MLP, CNN 1D et GRU

Les trois architectures de `nets.py` ont été entraînées sur **le même dataset, le même split et les mêmes réglages** : AdamW (lr 0,001, weight decay 0,01), dropout 0,5, bruit d'augmentation 0,3, batch 32, seed 0. L'arrêt est automatique après 60 époques sans progrès en validation.

| Modèle | Paramètres | Taille float32 | Test (1175 répétitions) | Meilleure validation |
|---|---|---|---|---|
| MLP 64 → 32 (fenêtre aplatie) | 79 142 | 309 Ko | 80,4 % | 84,6 % |
| **CNN 1D** 32 → 64 → 64 (200 pas) | 32 614 | 127 Ko | **93,8 %** | 97,4 % |
| GRU 64 (66 pas), **embarqué** | **14 214** | **56 Ko** | 91,6 % | 97,1 % |

Rappel par classe (part des répétitions de la classe bien reconnues) :

| | bruit | cercle | eclair | expe | huit | triangle |
|---|---|---|---|---|---|---|
| MLP | 77 % | 77 % | 88 % | 78 % | 78 % | 83 % |
| CNN 1D | 88 % | 94 % | 94 % | 91 % | 95 % | 97 % |
| GRU | 80 % | 94 % | 95 % | 86 % | 95 % | 93 % |

Précision de la classe bruit (part des « bruit » prédits qui en sont vraiment) : MLP 39 %, CNN 1D 92 %, GRU 75 %.

**Ce qu'on en retient :**

- **Les deux réseaux qui tiennent compte du temps battent nettement le MLP** (+11 à +13 points). Un geste est une suite de mouvements : le CNN y cherche des motifs courts, où qu'ils tombent dans la fenêtre, et le GRU lit la fenêtre pas à pas en gardant une mémoire. Le MLP voit les 1200 valeurs d'un coup, sans notion d'ordre. Un geste décalé de 0,3 s arrive donc sur d'autres entrées, et il apprend surtout par cœur.
- **Le CNN 1D est le plus précis** : 93,8 % contre 91,6 % pour le GRU, soit environ 26 répétitions de plus bien classées sur 1175. Il distingue surtout mieux le bruit d'un vrai geste. L'écart vient d'un seul entraînement (seed 0) : il faudrait plusieurs seeds pour savoir s'il est stable.
- **Le GRU est 2,3 fois plus petit** (14 214 paramètres). C'est lui qui tourne sur l'ESP32 : 16,5 Ko en int8, 53 ms par prédiction. `export_esp32.py` ne sait exporter que le GRU pour l'instant : porter le CNN demanderait un code C de convolution.

Les modèles sont dans `models/` : le GRU (`mlp.pt`, le modèle actif) et le CNN 1D (`models/cnn/`).

### Quantification

`export_esp32.py` quantifie les poids en **int8, avec une échelle par ligne** (w ≈ q × échelle). Les biais et les calculs restent en float.

- La précision ne baisse pas : 91,6 % en float, 91,7 % en int8. Les deux donnent la même prédiction sur 99,8 % du test.
- Le modèle passe de 55,5 Ko à 16,5 Ko.
- Le code C d'inférence (`esp32_gru/gru_infer.h`) est compilé avec gcc sur le PC et comparé au Python sur les 1175 fenêtres de test : mêmes prédictions, écart maximal de 8·10⁻⁵ sur les probabilités.

### Limites

- Avec le GRU, **bruit** est la classe la moins nette : 75 % de précision, c'est-à-dire que 25 % des répétitions prédites « bruit » sont en réalité un autre geste. Le z-score par répétition efface l'amplitude, donc un petit mouvement parasite ressemble à un vrai geste après normalisation.
- Toutes les mesures viennent de répétitions découpées à la main. En continu, une fenêtre peut tomber à cheval sur deux gestes.

## Sur l'ESP32

Le sketch `esp32_gru/esp32_gru.ino` fait deux choses en parallèle :

- **Cœur 1** : il lit le MPU6050 à 300 Hz et envoie chaque mesure sur le port série, au même format qu'avant (`ax:..,ay:..,az:..,gx:..,gy:..,gz:..`, à 921600 bauds). Les mesures sont moyennées par 3 (300 → 100 Hz) dans un tampon de 2 s.
- **Cœur 0** : toutes les 200 ms, il classe les 2 dernières secondes avec le GRU quantifié et écrit une ligne comme `pred:huit,conf:0.97`. Le résultat est moyenné sur les 3 dernières prédictions.

Au démarrage, un auto-test recalcule une fenêtre connue et compare aux probabilités attendues. Il affiche par exemple :
`Auto-test GRU : OK (ecart max 1.2e-07, bruit attendu), inference en 53 ms`.

Câblage : SDA sur GPIO 21, SCL sur GPIO 22. Le capteur est réglé à ±2 g et ±250 °/s, avec un filtre passe-bas à environ 95 Hz.

Pour mettre un nouveau modèle sur la carte :

```
uv run python MLP.py --data data/dataset --arch gru --hidden 64 --pool 3 --dropout 0.5 --noise 0.3 --seed 0
uv run python export_esp32.py            # écrit esp32_gru/gru_model.h et selftest.h (--check-c : compare le C au Python)
arduino-cli compile --fqbn esp32:esp32:esp32 esp32_gru
arduino-cli upload -p COM6 --fqbn esp32:esp32:esp32 esp32_gru
```

## Dashboard

```
uv run python acquisition/dashboard.py
```

Il s'ouvre sur http://localhost:8000. Ses quatre onglets suivent toute la chaîne :

| Onglet | Rôle |
|---|---|
| **Acquisition** | Connexion de l'ESP32 et courbes IMU en direct. Séances guidées (répétitions enchaînées avec décompte et bips) ou libres. Alerte quand le capteur est figé. |
| **Dataset** | Génération des CSV : **« Dataset du dépôt (7 personnes) »**, ou dataset à partir de ses propres séances. Normalisation de séances. |
| **Entraînement** | MLP, CNN 1D ou GRU, avec les courbes de perte et de précision en direct et la matrice de confusion du test. |
| **Test** | **Prédiction faite par l'ESP32** (carte « modèle embarqué »), test en direct du modèle sur le PC, évaluation sur des séances. |

Une seule tâche tourne à la fois : on ne peut pas enregistrer pendant un entraînement. L'option `--simulate` ajoute un capteur simulé pour tester sans ESP32.

Avant de connecter, ferme le Moniteur série de l'IDE Arduino : un seul programme à la fois peut ouvrir le port.

## En ligne de commande

| Commande | Rôle |
|---|---|
| `acquisition/make_repo_dataset.py` | Dataset des 7 personnes, à partir du dépôt cloné (`--exclude`, `--persons`, `--test-ratio`) |
| `acquisition/make_dataset.py` | Dataset en fenêtres glissantes à partir de ses propres séances (`data/raw/`) |
| `acquisition/import_json.py` | Import d'un dataset JSON (`imu-axis-zscore-300hz-v1`) comme une séance |
| `acquisition/normalize_sessions.py` | Copie normalisée (z-score par canal) de séances |
| `MLP.py` | Entraînement : `--arch mlp\|cnn\|gru`, `--eval-only` pour évaluer un modèle existant |
| `export_esp32.py` | Quantification int8 et export du GRU pour l'ESP32 |

## Structure

```
acquisition/          dashboard (serveur + page), création des datasets, inférence Python
esp32_gru/            sketch ESP32 avec le GRU quantifié (gru_model.h et selftest.h sont générés)
sketchrecupdata/      sketch d'acquisition seul, à 300 Hz
sketch_original_45Hz/ premier sketch, à 45 Hz
models/               GRU entraîné (mlp.pt, poids en JSON, rapport) ; models/cnn/ : le CNN 1D du benchmark
nets.py               les trois architectures (MLP, CNN 1D, GRU)
MLP.py                entraînement et évaluation
export_esp32.py       quantification et export vers l'ESP32
```

`models/mlp.pt` porte ce nom pour toutes les architectures : c'est ici le GRU.

## Installation

Il faut Python 3.13 et [uv](https://docs.astral.sh/uv/) :

```
uv sync
```

Pour l'ESP32 : l'IDE Arduino ou arduino-cli, avec le core `esp32:esp32` (testé en version 3.3.12).
