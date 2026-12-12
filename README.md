# Segmentation de fruits par K-means

Le projet compare la segmentation de **pommes, bananes et poivrons** par K-means en **RGB, HSV circulaire et Lab**, pour **K = 3 à 6**. Il évalue les masques, la stabilité entre graines et les règles de sélection du fond. Une extension facultative reconnaît les trois catégories à partir de couleur, forme et texture ; les piments y sont associés à `poivron`.

Les classifieurs sont entraînés sur les données locales du projet. Aucun outil supplémentaire, modèle préentraîné ou service distant n'est nécessaire.

- [Rapport et résultats](RAPPORT_PROJET.md)
- [Rapport PDF de synthèse — 3 pages](report/rapport_projet.pdf)
- [Source LaTeX du rapport](report/rapport_projet.tex) — compilation avec `make -C report`
- [Pipeline de l'étude K-means](PIPELINE_PROJET.md)
- [Données de reconnaissance](data/recognition/README.md)
- [Méthode de reconnaissance révisée](results/recognition/region_correction/README.md)
- [Protocole de généralisation par scènes](data/recognition_benchmark/README.md)

## Livrables du sujet

| Livrable demandé | Résultat disponible |
| --- | --- |
| Comparaison RGB, HSV et Lab pour K = 3 à 6 | Figures du rapport, interface Streamlit et comparaisons des nouvelles photos |
| Tableau d'évaluation des clusters | `results/tables/global_results.csv`, synthèses et `results/additional_comparison/all_metrics.csv` |
| Explication des différences | `RAPPORT_PROJET.md` et rapport PDF de trois pages |

L'étude demandée est réalisée. Elle comprend 612 configurations sur les 51 images initiales et 288 sur les 24 nouvelles photos, avec une étude de stabilité séparée. Les limites sont documentées : séparer des couleurs ne garantit pas d'isoler tous les fruits dans une scène complexe. La validation des autres propositions de masques et d'un futur test indépendant reste un complément à cette étude.

## Interface web Streamlit

Depuis la racine du projet, avec l'environnement virtuel activé :

```bash
python -m pip install -r requirements-web.txt
python -m streamlit run streamlit_app.py
```

Ouvrir **http://localhost:8501**. Importer une ou plusieurs photos JPG, PNG ou WebP, puis cliquer sur **Comparer les segmentations**. La page compare **RGB, HSV circulaire et Lab**, pour les valeurs de **K entre 3 et 6** sélectionnées dans la barre latérale. Par défaut, les douze configurations du sujet sont calculées. Trois exemples permettent aussi d'essayer la page sans importer de fichier.

Les onglets par K affichent les segmentations reconstruites avec les couleurs RGB moyennes des groupes. Les cartes de groupes sont consultables séparément. Le tableau compare l'inertie par pixel, la MSE RGB, la silhouette et le temps K-means. L'inertie s'interprète à l'intérieur d'un même espace ; la silhouette utilise au plus 2 000 pixels communs aux configurations. Les images sont préparées en sRGB avec un grand côté maximal de 512 pixels.

Les photos JPEG identifiées comme MPO par Pillow sont également acceptées : seule leur vue principale est analysée, avec correction de l'orientation EXIF. Les fichiers sources ne sont pas réencodés.

Sous les trois segmentations, l'option **Afficher les étiquettes prédites**, activée par défaut, ajoute une image avec les contours cyan des régions retenues et leurs catégories prédites (`pomme`, `banane`, `poivron`). Le choix par défaut **Indices équilibrés**, lorsqu'il est disponible, utilise `models/fruit_balanced.joblib` : les familles forme, couleur et texture contribuent à poids égal à la distance du SVM, après standardisation. Ce modèle a été sélectionné sur les scènes de validation, sans utiliser les captures de diagnostic pour son apprentissage. Aucune annotation n'est consultée pour prédire une photo importée. L'image annotée et les prédictions JSON sont téléchargeables séparément. Si le modèle est absent ou si la reconnaissance échoue, la comparaison K-means reste disponible.

Une catégorie prédite trop éloignée des supports d'apprentissage de sa classe est omise de l'image annotée. Le nombre de régions indéterminées est indiqué sous l'image ; le JSON conserve leur catégorie candidate et leur distance pour l'audit. La règle utilise le quantile 99 % des distances au plus proche autre support de même classe, calculé sur les supports d'apprentissage seulement. Cette abstention réduit les fausses étiquettes mais peut aussi écarter des fruits correctement classés ; elle ne répare pas les régions fusionnées et ne garantit pas la justesse des catégories acceptées. Les scores du classifieur restent expérimentaux.

La comparaison utilise directement les fonctions de K-means et de conversion couleur du projet. Les résultats sont conservés durant la session et invalidés lorsque les images, les valeurs de K, l'option de reconnaissance, le modèle ou le code de traitement changent. Le tableau CSV et une archive contenant les images de segmentation, les cartes `.npy`, les paramètres et les mesures sont téléchargeables. Aucune image importée n'est ajoutée au jeu de données. Limites d'import : dix images, 20 Mo et 24 millions de pixels maximum par image.

Les dépendances web sont séparées dans `requirements-web.txt` ; l'étude K-means peut fonctionner sans Streamlit. La configuration visuelle est dans `.streamlit/config.toml`. Documentation : [lancement d'une application Streamlit](https://docs.streamlit.io/develop/api-reference/cli/run).

Un candidat de reconnaissance entraîné sur des scènes distinctes est disponible dans la barre latérale sous **Modèle de reconnaissance → Par scènes (candidat)** lorsqu'il a été calculé. Le modèle historique reste proposé séparément. La page **Évaluation par scènes** présente la comparaison de validation, les mesures du test figé, les références comparées aux prédictions et la file de vérification des annotations. Les résultats réels et ceux des compositions contrôlées sont distingués ; un score sur des compositions ne démontre pas une détection fiable sur des photos naturelles quelconques.

L'évaluation historique du modèle équilibré présente aussi les résultats avant et après abstention. Sur le test contrôlé, le F1 macro passe de 0,422 sans abstention à 0,256 avec abstention : le rejet privilégie la prudence et réduit le rappel. Sur l'ensemble de ce test, les faux positifs passent de 16 à 2. Ce protocole ne comporte que quatre références réelles complètes sur des fonds simples. Les nouvelles références naturelles du candidat à fond appris font l'objet d'une comparaison distincte. La reconnaissance générale des trois catégories reste insuffisante. Voir [les mesures et limites du modèle équilibré](results/recognition/balanced_cues/README.md).

Le protocole réutilise les données existantes. Il entraîne de nouveaux poids, vérifie les scènes et doublons entre partitions, apprend à rejeter les fragments et les fusions, et sélectionne sa configuration sur le domaine de validation le plus faible. Les anciennes photos de diagnostic ne servent pas à cette sélection. Les références non exhaustives des 24 photos supplémentaires sont préparées pour revue, sans être déclarées automatiquement valides par objet. Les détails figurent dans [le protocole](data/recognition_benchmark/README.md).

```bash
python scripts/run_recognition_benchmark.py all
python scripts/render_recognition_benchmark.py
```

Pour reproduire la sélection du modèle équilibré puis son évaluation, après le calcul du protocole parent :

```bash
python scripts/compare_balanced_recognition.py
python scripts/evaluate_balanced_recognition.py
```

La variante **Objets complets (candidat)** ajoute des propositions fondées sur les noyaux chromatiques et la forme. Son apprentissage comprend 22 régions revues sur huit photos supplémentaires déjà présentes ; ces photos sont signalées comme utilisées pour l'apprentissage dans `data/evaluation_external/candidates.csv`. Les autres régions de ces photos ne sont pas déclarées négatives et les annotations ne sont pas déclarées exhaustives. Trois photos d'une séance commune avec `img051` de validation sont exclues de cet enrichissement.

Cette variante reste un candidat, sans remplacement automatique du modèle par défaut. Après sélection, une version séparée est réentraînée sur apprentissage et validation, avec le test exclu de l'ajustement. Les résultats restent insuffisants pour reconnaître les trois catégories sur des images externes quelconques. Le [bilan des objets complets](results/recognition/complete_objects/README.md) distingue les modèles et leurs mesures ; les tests du code ne prouvent pas la précision des fruits reconnus.

```bash
python scripts/train_object_recognition.py
python scripts/train_object_recognition.py --refit-train-validation
```

Le nouveau **Fond appris (candidat)** apprend un masque cible/non-cible avec 30 mesures locales de couleur et texture. Il construit des régions spatiales, peut séparer les contacts par watershed, puis classe chaque région avec une catégorie de rejet `autre`. Une seule procédure traite toutes les images à un grand côté maximal de 384 pixels. Aucun nom de fichier, type de photo ni annotation n'intervient dans la prédiction. Une variante conservant d'abord les objets non cibles au premier plan a aussi été testée ; elle ne fait pas mieux sur la validation et n'est pas retenue.

Les [références par instance de neuf photos existantes](data/recognition_stage2/README.md) corrigent les lobes comptés comme des objets et regroupent les fragments d'un même fruit. Huit photos ont des cibles complètement revues et une reste partielle ; les pixels non annotés de cette dernière sont exclus de l'apprentissage fruit/fond. Les scènes et jours de capture restent séparés entre apprentissage, validation et test. Les polygones sont approximatifs et les trois nouvelles photos naturelles de test appartiennent à une seule séance déjà consultée pendant le développement.

Choisir **Fond appris (candidat)** dans la barre latérale pour tester ce moteur. La page **Évaluation par scènes** compare les deux pipelines sur les mêmes images, avec références et prédictions. Le [bilan détaillé](results/recognition/recommendations/README.md) distingue les photos simples, naturelles et les compositions contrôlées. Le modèle équilibré reste le choix par défaut ; ces diagnostics ne démontrent pas une reconnaissance fiable sur toute image.

```bash
python scripts/train_learned_recognition.py
python scripts/evaluate_learned_recognition.py
python scripts/summarize_learned_recognition.py
python scripts/predict_learned_recognition.py chemin/photo.jpg
```

Le modèle est enregistré dans `models/fruit_learned.joblib`. L'apprentissage de sa forêt de pixels est sauvegardé par lots et reprend les lots compatibles déjà calculés ; les caches régénérables restent exclus de Git. `--evaluate-only` avec le script d'apprentissage recalcule seulement les diagnostics du candidat figé.

Les tests des imports, des douze configurations et des exports fonctionnent sans Streamlit. Les tests du parcours de la page nécessitent `requirements-web.txt` ; ils sont ignorés lorsque Streamlit n'est pas installé. Après installation, la commande `python -m unittest discover -s tests -v` les exécute également.

## Comparer les 24 nouvelles photos par lot

```bash
python scripts/compare_additional_images.py
```

La commande compare les trois espaces pour K = 3 à 6 sur chaque photo de `data/evaluation_external/candidates.csv`. Les exports Streamlit compatibles sont vérifiés et réutilisés ; les configurations manquantes sont calculées. Les anciennes données et la configuration figée restent conservées. Les mesures internes regroupées, les synthèses et une figure par photo sont enregistrées dans `results/additional_comparison/`. Les archives de cartes, régénérables, restent dans `results/labels/` et sont exclues de Git.

Les scores IoU/Dice utilisent uniquement les annotations acceptées visuellement, avec la même règle initiale de fond majoritaire au contour de 2 %. Les propositions en attente restent exclues de ces scores. Cette comparaison est exploratoire : les contours sont approximatifs et l'indépendance des scènes n'est pas certifiée. Elle n'ajuste pas la configuration figée.

Dans Streamlit, choisir **« Bilan des nouvelles images »** dans la barre latérale pour consulter la synthèse, sélectionner une photo et télécharger les mesures regroupées. Les scores et les comparaisons de masques ne sont affichés que pour les références acceptées. Pour actualiser le rapport après le calcul : `python scripts/summarize_additional_comparison.py`, `python scripts/sync_current_report.py`, puis `make -C report`. La synchronisation vérifie les empreintes et lit les exports existants ; elle ne réentraîne pas les modèles. L’option `--as-of YYYY-MM-DD` permet de fixer la date documentaire.

## Étude de stabilité et amélioration du fond

Depuis la racine du projet, avec l'environnement virtuel existant activé :

```bash
python src/robustness_study.py
python src/robustness_visualization.py
python scripts/update_robustness_report.py
make -C report
```

L'étude compare **600 partitions** et **1 800 masques** : dix images de mise au point, trois espaces, quatre valeurs de K, cinq graines et trois règles de fond. Les mêmes paramètres K-means sont utilisés partout. Les partitions compatibles sont réutilisées ; les scores de chaque graine sont d'abord moyennés par image.

La configuration retenue est **Lab, K = 4**, avec plusieurs groupes de fond neutres reliés au bord : **IoU moyenne 0,8200**, contre **0,6714** avec un seul groupe de fond, à espace, K, références et graines identiques. Lab, K = 3 reste très proche (0,8189). Ces valeurs sont des résultats de mise au point, sans garantie sur de nouvelles scènes. La végétation reste difficile.

La référence complémentaire de `img051` couvre les pommes et les parties visibles des bananes. Ses 44 polygones, son masque et son approbation sont conservés dans `data/segmentation_annotations/`. Les références initiales de `data/masks/` et leurs tableaux historiques sont préservés, ainsi que les données de l'extension de reconnaissance.

Les résultats figurent dans `results/robustness/` : mesures par graine et par image, comparaisons par fond, ARI, figures et configuration figée. Les cartes mises en cache dans `results/labels/robustness/` sont exclues de Git. L'étude peut les recalculer après clonage, sans les anciens fichiers `.npy`.

## Segmenter une photo avec la configuration figée

```bash
python src/segment_image.py chemin/photo.jpg
```

Cette commande produit un masque fruit/fond, une reconstruction en K couleurs, une carte de groupes et une figure dans `results/segmentation_predictions/`. Elle utilise uniquement la photo et la configuration de `results/robustness/frozen_protocol.json`, sans référence manuelle. Les masques sont alignés sur l'image préparée, dont le grand côté est au plus 512 pixels ; les dimensions sont enregistrées dans le JSON. Cette segmentation ne donne pas le nom du fruit.

## Évaluer de futures images indépendantes

**Aucune nouvelle photo indépendante n'est disponible actuellement.** Les cinq anciennes références sont réévaluées séparément, avec la mention « rétrospective ». Les deux photos de `data/test/` ont déjà servi au développement de la reconnaissance.

Pour un futur test, placer de nouvelles photos dans `data/evaluation_external/images/`, leurs annotations LabelMe dans `data/evaluation_external/annotations/`, puis renseigner `data/evaluation_external/manifest.csv` :

| Champ | Contenu |
| --- | --- |
| `image_id` | Nouvel identifiant unique |
| `filename` | Chemin de la photo, relatif à `data/evaluation_external/` |
| `annotation` | Chemin du JSON, relatif au même dossier |
| `scene_id` | Identifiant d'une scène absente du développement |
| `background`, `lighting`, `source` | Description du fond, de l'éclairage et de la provenance |
| `independence_confirmed` | `oui`, après vérification de l'absence de participation au développement |

Les polygones doivent couvrir les parties visibles de tous les produits cibles, avec le label `fruit`, sur la photo dans son orientation correcte. Le masque est ensuite réduit par plus proche voisin pour correspondre au prétraitement.

```bash
python src/evaluate_external_segmentation.py
```

Le programme contrôle les annotations, la configuration figée et les doublons exacts. Ces contrôles ne détectent pas toutes les vues proches : l'indépendance des scènes doit être assurée lors de la collecte. Il n'ajuste pas les seuils sur ce jeu. Avec le manifeste vide, il enregistre seulement le statut d'attente, sans inventer de score.

## Extension facultative : reconnaître les produits d'une image

Depuis la racine du projet, avec l'environnement virtuel existant activé :

```bash
python src/recognize.py data/test/test_img001.png
python src/recognize.py data/test/test_img002.png
```

Pour une autre photo :

```bash
python src/recognize.py chemin/photo.jpg --output-dir results/recognition/predictions
```

Le programme utilise la photo et `models/fruit_classifier.joblib`. Il ne consulte ni ses catégories de référence ni les annotations ni le nom du fichier pour prédire.

Sur fond uniforme, chaque composante est analysée, quelle que soit sa proportion dans la photo. Le contraste chromatique avec le bord fournit un noyau moins sensible aux ombres neutres. Seuls les petits trous sont remplis : une grande poche de fond entourée par plusieurs objets reste du fond. Si ce noyau conserve au moins la moitié de la composante, il sert à rechercher des objets distincts. Un watershed sur la distance intérieure sépare les étranglements fins ; les sommets d'un même objet courbe sont réunis lorsque le passage entre eux reste large. Des regroupements K-means des couleurs Lab cherchent aussi des séparations lorsque le contact est plus large. Les nuances voisines et les partitions sans étranglement sont réunies pour limiter le découpage des fruits multicolores. Les fragments trop petits ou trop périphériques ne servent pas de marqueurs. Les régions séparées sont nettoyées par une ouverture dont le rayon vaut 10 % du rayon intérieur maximal, à condition de conserver au moins 90 % de leur surface. Cette opération retire notamment les traînées fines de fond qui faussent la forme mesurée. Une composante sans séparation acceptée conserve son masque initial. Le nombre de régions n'est pas fixé à trois et ne dépend pas du nom de fichier.

En scène complexe, des groupes K-means Lab et leurs teintes voisines proposent des régions ; un watershed sépare certaines composantes reliées. Un descripteur décrit la forme, les couleurs et la texture intérieure à taille normalisée. Le SVM reconnaît les trois catégories. Les propositions issues d'une séparation, comme celles des scènes complexes, passent aussi par la forêt de rejet du fond. Le score de catégorie, le score de premier plan et leur produit doivent atteindre leurs seuils respectifs. Une région rejetée avant nettoyage ne peut pas être récupérée par la régularisation de sa forme ; une région nettoyée est aussi contrôlée à nouveau. Ce produit était déjà utilisé pour classer les propositions lors de la suppression des doublons ; il ne constitue pas une probabilité calibrée. Les doublons sont désormais comparés sur leurs masques afin de conserver deux objets distincts dont les rectangles se chevauchent.

Trois fichiers sont enregistrés : l'image avec boîtes et catégories, un masque des régions retenues et le JSON contenant coordonnées, contours individuels, scores, propositions rejetées et empreinte du modèle. Les coordonnées concernent la photo orientée à sa résolution originale. L'interface web trace les contours individuels afin de conserver les frontières entre régions adjacentes. Les scores n'ont pas été validés comme probabilités de réussite sur de nouvelles scènes.

**Limites :** la reconnaissance reste exploratoire. Des pommes et poivrons peuvent être confondus ; des produits inconnus ou du décor peuvent recevoir une catégorie cible. Les objets partiellement cachés et ceux de même couleur qui se touchent restent difficiles. La présence des trois catégories ne garantit pas la justesse de chaque boîte.

La correction de localisation `uniform_shadow_and_instance_split_v4` conserve les poids du classifieur existant. La révision, l'empreinte du code, les paramètres effectifs et les motifs de rejet sont enregistrés dans le JSON de prédiction. L'application signale un moteur chargé devenu obsolète et demande de redémarrer Streamlit. Les résultats de reconnaissance déjà enregistrés correspondent au code qui les a produits ; ils ne constituent pas une validation de cette correction sur de nouvelles photos. Les régressions automatiques couvrent plusieurs tailles et éclairages, des ombres reliant les objets, des contacts de même couleur, des fruits bicolores, des formes courbes, les grandes poches de fond et les contours de régions adjacentes. Ces cas contrôlés vérifient le comportement du code ; ils ne mesurent pas sa précision sur toutes les scènes réelles. Des fruits fortement superposés, de très petits fruits ou un décor de couleur proche peuvent encore poser problème.

Une régression facultative vérifie le parcours web complet sur la photo externe contenant une banane et une pomme. Elle utilise le fichier original conservé hors du dépôt et hors de l'apprentissage : `FRUIT_REGRESSION_PHOTO=/chemin/photo_banane_pomme.jpg python -m unittest discover -s tests -v`. Sans cette variable, ce seul test privé est ignoré. Les autres tests restent autonomes.

## Reproduire l'apprentissage et les essais

```bash
python scripts/prepare_recognition_dataset.py
python src/train_recognition.py
python scripts/demo_recognition.py
python src/evaluate_recognition.py
```

L'inventaire `data/recognition/dataset.csv` contient **41 images d'apprentissage et 2 photos externes de diagnostic**. Parmi les images d'apprentissage, 36 fournissent 100 régions positives. Sept images possèdent des zones de fond annotées, dont cinq nouvelles sources négatives. Les coins des images simples complètent les exemples de fond. Le fichier `data/metadata.csv` et les résultats de segmentation restent inchangés.

Le prototype utilise le SVM avec `C=1`. Cette variante a été retenue après les diagnostics sur les deux photos externes. Leurs pixels ne servent pas à entraîner les classifieurs, mais ces photos ont participé aux décisions de développement : elles ne constituent donc pas un test indépendant. `--classifier auto` permet de retenir uniquement le meilleur F1 de validation entre scènes, qui peut fournir une autre variante.

Les nouveaux tableaux figurent dans `results/recognition/region_correction/`, les deux images annotées dans `results/recognition/user_tests/`. Le modèle et les sorties du prototype initial sont conservés dans `results/recognition/before_region_correction/`.

## Étude comparative K-means

Le jeu initial contient **51 images** : 35 pour la mise au point et 16 pour l'évaluation. Quinze images disposent de masques manuels. Les trois représentations et K = 3 à 6 donnent **612 configurations**.

```bash
python src/preprocessing.py
python src/create_masks.py
python src/segmentation.py
python src/evaluation.py
python src/visualization.py
```

`evaluation.py` et `visualization.py` réutilisent les cartes existantes sans relancer K-means. Les sorties restent dans `results/labels`, `results/tables` et `results/figures`. Les scores IoU/Dice évaluent le masque fruit/fond ; ils ne mesurent pas la reconnaissance des catégories.

Les six figures de synthèse du rapport sont conservées. Les 1 224 figures de détail et les CSV par image ont été supprimés lors du nettoyage : les 612 configurations restent disponibles dans `global_results.csv` et leurs cartes `.npy`. Ces exports de détail peuvent être régénérés par `segmentation.py`.

Les cartes `.npy`, l'environnement Python, les caches, les sauvegardes `data/history/` et les prédictions libres sont exclus de Git. Après un clonage, exécuter `python src/segmentation.py` pour générer les cartes avant de relancer `evaluation.py` ou `visualization.py`. Les tableaux de synthèse, les figures du rapport, les données du projet et les modèles locaux sont conservés dans le dépôt.

## Environnement et vérifications

Les bibliothèques sont celles du projet : Pillow, NumPy, pandas, scikit-image, scikit-learn, Matplotlib, SciPy et joblib. Labelme sert à l'annotation initiale. Les versions du modèle sont enregistrées dans son JSON ; la borne scikit-learn de `requirements.txt` conserve l'API probabiliste du SVM utilisée par ce prototype.

```bash
python -m unittest discover -s tests -v
```

Les tests couvrent les règles de fond, l'ARI et les numéros de groupes, l'approbation des annotations, le gel du protocole avant l'évaluation et le rejet des doublons. Ils vérifient aussi l'exclusion des photos de diagnostic de l'apprentissage de reconnaissance, la séparation des scènes, le rejet du fond, les propositions multiples, l'alignement des formes inclinées, l'extraction de texture et les coordonnées des boîtes.

## Sources et organisation des données

Les 48 images Fruits-360 et trois ajouts Kaggle du jeu initial sont documentés dans l'inventaire. Les licences non renseignées et changements de domaine sont signalés dans le rapport.

- [Préparation initiale](data/README.md)
- [Organisation des images](data/ORGANISATION.md)
- [Inventaire de segmentation](data/metadata.csv)
- [Inventaire de reconnaissance](data/recognition/dataset.csv)

Les scripts historiques de téléchargement ne sont pas nécessaires pour utiliser les données et modèles locaux existants.
