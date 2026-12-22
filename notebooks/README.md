# Notebooks : le CNN de classification des maladies

Ce dossier contient le modèle CNN écrit pour le projet, entraîné dans Google Colab, et la cheatsheet qui explique les notions utilisées.

| Fichier | Contenu |
|---|---|
| `imageClassifier.ipynb` | le notebook du modèle : chargement des données, construction du CNN, entraînement, évaluation avec les règles de la gate, test de robustesse, export de `my_cnn.keras` |
| `cheatsheet_cnn_keras.ipynb` | la cheatsheet : chaque couche Keras expliquée avec un exemple qui tourne, les réglages à modifier, les questions d'oral et les erreurs fréquentes |

## Lancer le notebook

1. Dans Colab : *Fichier → Importer un notebook*, puis `imageClassifier.ipynb`.
2. *Exécution → Modifier le type d'exécution → GPU (T4)*.
3. Lancer les cellules dans l'ordre. Quand la cellule le demande, envoyer `~/datasets/plantvillage/manifest.csv` (produit par `training/scripts/split_plantvillage.py`).
4. Sauter les trois cellules qui affichent `dataset['train']` : elles servaient à regarder les images, et la variable `dataset` n'existe plus.
5. À la fin, le notebook affiche un JSON de résultats et télécharge `my_cnn.keras`.

L'entraînement prend probablement 20 à 40 minutes sur un GPU T4. Il s'arrête seul quand la validation ne progresse plus.

## 1. Les données

**Source :** le dataset Hugging Face `GVJahnavi/PlantVillage_dataset`, avec sa version figée (`revision="b145ef8c…"`). Ses deux parties (train et test) sont réunies : 54 381 images, 38 classes (maladies et feuilles saines de 14 plantes).

**Les images de la plateforme ne sont jamais utilisées.** Le script de découpage de la pipeline a mis 30 % des images de côté pour la plateforme, c'est-à-dire pour les vrais agriculteurs. Le fichier `manifest.csv` dit, pour chaque image, si elle va dans la `pipeline` ou sur la `platform`.

Le notebook reconnaît chaque image à son **empreinte SHA-256**, calculée à partir de ses octets :
- La même image donne la même empreinte sur le Mac et dans Colab. Il suffit donc d'envoyer le petit fichier CSV, pas les 900 Mo d'images.
- Seules les images `pipeline` sont gardées : **37 865 images**. Si le modèle voyait une image de la plateforme, sa note serait faussée : il reconnaîtrait une photo déjà vue au lieu de diagnostiquer une feuille nouvelle. Cette erreur s'appelle une **fuite de données** (*data leakage*).
- Les copies exactes sont retirées, grâce à l'ensemble `seen`. Sans ça, une copie pourrait aller dans le train et l'autre dans le test.

**Le découpage**, stratifié (chaque maladie garde la même part dans chaque jeu), avec `random_state=42` pour qu'il soit identique à chaque lancement :

| Jeu | Part | Images | Sert à |
|---|---|---|---|
| train | 70 % | 26 505 | apprendre les poids |
| validation | 15 % | 5 680 | surveiller l'entraînement, et décider quand l'arrêter |
| test | 15 % | 5 680 | la note finale, sur des images jamais utilisées |

**La préparation des images** (`tf.data`) : décodage du JPEG, redimensionnement à **128×128**, lots de **32** images, mélange du train à chaque epoch, préparation du lot suivant pendant que le GPU calcule. Les pixels restent entre 0 et 255 : c'est le modèle qui les remet à l'échelle.

La taille de 128 px a été choisie plutôt que 255 :
- l'entraînement est environ 4 fois plus rapide ;
- les taches restent visibles à cette taille ;
- 128 se divise proprement par 2 à chaque pooling (128 → 64 → 32 → 16 → 8).

## 2. Le modèle

### Architecture

| # | Couche | Réglages | Sortie | Paramètres |
|---|---|---|---|---|
| 0 | `Input` | image RGB, pixels entre 0 et 255 | 128×128×3 | 0 |
| 1 | `RandomFlip` | `"horizontal"` | 128×128×3 | 0 |
| 2 | `RandomRotation` | `0.05` (±18°) | 128×128×3 | 0 |
| 3 | `RandomBrightness` | `0.1` | 128×128×3 | 0 |
| 4 | `Rescaling` | `1/255` | 128×128×3 | 0 |
| 5 | bloc 1 | 32 filtres | 64×64×32 | 992 |
| 6 | bloc 2 | 64 filtres | 32×32×64 | 18 688 |
| 7 | bloc 3 | 128 filtres | 16×16×128 | 74 240 |
| 8 | bloc 4 | 256 filtres | 8×8×256 | 295 936 |
| 9 | `GlobalAveragePooling2D` | — | 256 | 0 |
| 10 | `Dropout` | `0.3` | 256 | 0 |
| 11 | `Dense` nommée `"disease"` | 38 sorties, `softmax` | 38 | 9 766 |
| | **Total** | | | **399 622** |

**Un bloc** = `Conv2D(filtres, 3×3, padding="same", use_bias=False)` → `BatchNormalization` → `ReLU` → `MaxPooling2D(2)`.

### Le rôle de chaque couche

| Couche | Ce qu'elle fait | Pourquoi ici |
|---|---|---|
| **Augmentation** (`RandomFlip`, `RandomRotation`, `RandomBrightness`) | à chaque epoch, présente chaque feuille un peu retournée, tournée ou éclairée autrement | le modèle apprend que la maladie reste la même ; ça réduit le surapprentissage et prépare au test de rotation de l'agent QA. Ces couches **n'agissent que pendant l'entraînement** |
| **`Rescaling(1/255)`** | ramène les pixels entre 0 et 1 | les réseaux apprennent mal avec de grands nombres. Elle est **dans** le modèle, car la pipeline et l'API envoient des pixels bruts |
| **`Conv2D`** | fait glisser de petits filtres 3×3 appris sur l'image ; chaque filtre détecte un motif (bord, tache, couleur) partout dans l'image | les mêmes poids servent partout : peu de paramètres, et une tache est reconnue où qu'elle soit |
| **`BatchNormalization`** | recentre les valeurs de chaque filtre (moyenne 0, écart type 1) à chaque lot | apprentissage plus rapide et plus stable. Elle a son propre décalage, donc le biais de la convolution est inutile (`use_bias=False`) |
| **`ReLU`** | `max(0, x)` | sans fonction non linéaire, empiler des couches reviendrait à une seule opération linéaire |
| **`MaxPooling2D`** | garde le maximum de chaque carré 2×2 : taille divisée par 2 | moins de calcul, un peu de tolérance aux décalages, et les blocs suivants voient une zone plus large |
| **Filtres doublés** (32 → 64 → 128 → 256) | — | l'image rétrécit à chaque bloc ; on augmente les filtres pour combiner les motifs simples (bords) en motifs complexes (lésions) |
| **`GlobalAveragePooling2D`** | une moyenne par filtre : « ce motif est-il présent dans l'image ? » | 256 valeurs au lieu de 16 384 avec `Flatten` : la `Dense` finale a 9 766 paramètres au lieu de 622 630, d'où moins de surapprentissage |
| **`Dropout(0.3)`** | éteint au hasard 30 % des valeurs pendant l'entraînement | le réseau ne peut pas dépendre de quelques neurones |
| **`Dense(38, softmax)`** | 38 probabilités positives, de somme 1 | la plus haute devient la **confiance** utilisée par le moteur de décision du système. Le nom `"disease"` est celui de la couche de sortie des modèles de la pipeline |

**Softmax :** `p_i = e^(z_i) / Σ e^(z_j)`. Elle transforme les 38 scores de la dernière couche en probabilités, et accentue les écarts entre eux.

## 3. L'entraînement

| Réglage | Valeur | Explication |
|---|---|---|
| Optimiseur | `Adam(learning_rate=0.001)` | ajuste les poids dans la direction qui fait baisser la perte ; 0,001 est sa valeur de départ classique |
| Perte | `sparse_categorical_crossentropy` | `-log(probabilité donnée à la bonne classe)` : punit fortement une erreur faite avec assurance. *sparse* : les étiquettes sont des entiers (0 à 37). Un modèle qui répond au hasard a une perte de ln 38 ≈ 3,64 |
| Métrique | `accuracy` | affichée à chaque epoch pour suivre l'entraînement ; elle ne sert pas à apprendre |
| Epochs | 30 au maximum | `EarlyStopping` arrête avant |
| `class_weight` | total / (38 × images de la classe) | les classes sont déséquilibrées (environ 75 images en train pour Potato healthy, environ 3 800 pour Orange) : une erreur sur une petite classe compte plus |
| `EarlyStopping` | `val_loss`, patience 5, `restore_best_weights=True` | s'arrête quand la perte de validation ne baisse plus depuis 5 epochs, et garde les meilleurs poids vus |
| `ReduceLROnPlateau` | `val_loss`, facteur 0,5, patience 2, minimum 1e-5 | divise le learning rate par 2 quand la validation stagne : des pas plus fins pour finir |
| Graine | `keras.utils.set_random_seed(42)` | mêmes poids de départ à chaque lancement : résultats comparables d'un essai à l'autre |

### Lire les courbes

| Ce qu'on voit | Ce que ça veut dire |
|---|---|
| train et validation montent ensemble, puis se stabilisent, proches | bon modèle |
| la validation saute les premières epochs | normal avec BatchNormalization et l'augmentation |
| validation au-dessus du train | normal : l'augmentation et le Dropout rendent le train plus difficile, et ils sont coupés pendant la validation |
| le train monte, la validation stagne, écart de plus de 5 points | surapprentissage : Dropout plus fort, plus d'augmentation |
| les deux restent bas | sous-apprentissage : plus de filtres, plus d'epochs |

## 4. L'évaluation

Le notebook calcule sur le jeu de test les mêmes mesures que l'agent QA de la pipeline :

| Mesure | Question à laquelle elle répond |
|---|---|
| accuracy | quelle part des images est bien classée ? |
| macro F1 | la moyenne des F1 des 38 classes : chaque maladie compte autant, même les petites |
| top-3 | la bonne maladie est-elle parmi les 3 plus probables ? |
| rappel par classe | parmi les feuilles qui ont vraiment cette maladie, quelle part le modèle trouve-t-il ? |
| ECE (erreur de calibration) | la confiance dit-elle vrai ? Parmi les réponses données à 80 %, environ 80 % doivent être justes. On range les prédictions en 15 tranches de confiance, et on fait la moyenne des écarts |

Puis il applique les règles de la gate (`training/config/gate_rules.yaml`) :

| Règle | Condition | Si elle échoue |
|---|---|---|
| `min_accuracy` | accuracy ≥ 0,90 | modèle bloqué |
| `min_macro_f1` | macro F1 ≥ 0,88 | modèle bloqué |
| `no_weak_class` | rappel de la classe la plus faible ≥ 0,50 | modèle bloqué |
| `weak_class_review` | rappel de la classe la plus faible ≥ 0,75 | revue humaine |
| `calibrated` | ECE ≤ 0,10 | revue humaine |

Pour les 3 classes les plus faibles, il affiche aussi avec quelles maladies le modèle les confond.

**Pourquoi le rappel par classe :** le MobileNetV3 de la pipeline avait 95,1 % d'accuracy, mais il ne reconnaissait la Tomato Early blight que 58 % du temps. L'accuracy globale cachait le problème, et la gate l'a rejeté.

## 5. La robustesse

Comme l'agent QA, le notebook prend 256 images de test, les retourne (miroir) ou les tourne de 15° (un téléphone tenu de travers, bords remplis avec la couleur du coin), et mesure la part des prédictions qui **changent**. La limite est de **10 %**. Le MobileNet a été rejeté à 10,2 % sur la rotation.

## 6. Les résultats

La dernière cellule affiche un JSON : taille d'image, nombre de paramètres, epochs, durée, mesures de test, classes les plus faibles, robustesse et historique d'entraînement. Elle télécharge aussi `my_cnn.keras`, le modèle complet (architecture et poids appris).

Le fichier respecte le contrat des modèles de la pipeline :
- entrée en float32 entre 0 et 255, prétraitement inclus dans le modèle ;
- sortie de 38 probabilités ;
- format Keras standard.

Il se charge avec `agentops.shared.model_io.model_from_bytes` : c'est vérifié avec un modèle entraîné sur de fausses images.

**Résultats sur les vraies données :** à remplir après l'entraînement dans Colab.

| Mesure | Mon CNN | MobileNetV3 small (pipeline) |
|---|---|---|
| accuracy | — | 0,951 |
| macro F1 | — | 0,941 |
| rappel le plus faible | — | 0,58 (Tomato Early blight) |
| ECE | — | 0,022 |
| prédictions changées par une rotation de 15° | — | 10,2 % |
| paramètres | 399 622 | environ 1 million |
| décision de la gate | — | rejeté |

## 7. Mon CNN face au MobileNetV3 de la pipeline

| | Mon CNN | MobileNetV3 small |
|---|---|---|
| Départ | poids au hasard, appris de zéro | pré-entraîné sur ImageNet (1,2 million de photos), puis adapté : c'est du **transfert d'apprentissage** |
| Taille | ~400 000 paramètres, ~5 Mo | ~1 million de paramètres, 4,6 Mo |
| Avantage | simple, léger, chaque couche est comprise et justifiée | précis avec peu d'epochs |
| Limite | souvent un peu moins précis | ses millions de poids pré-appris sont difficiles à expliquer un par un |
