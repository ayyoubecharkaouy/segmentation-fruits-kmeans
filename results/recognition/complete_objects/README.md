# Reconnaissance à partir de régions complètes

Cette variante traite la localisation des objets avant leur classification. Un groupe de couleurs K-means peut correspondre à une ombre ou à un reflet ; il ne constitue pas automatiquement un fruit.

## Méthode

Le moteur calcule des noyaux chromatiques, puis utilise la distance au contour et les couleurs Lab pour séparer les objets en contact. Les mêmes calculs s'appliquent à chaque photo. Deux familles de propositions sont comparées sur la validation : les régions complètes seules, ou ces régions accompagnées des propositions K-means historiques. Les décisions ne consultent ni le nom du fichier, ni les annotations des images importées.

La classification compare une forêt compacte de forme et couleur, une forêt incluant aussi la texture et des SVM linéaires ou à noyau RBF. Pour les SVM, les mesures standardisées sont bornées entre −4 et +4, puis les trois familles reçoivent un poids égal dans la distance. Une mesure presque constante dans le petit apprentissage ne peut donc plus produire une distance arbitrairement grande sur une nouvelle image. Les seuils ne dépendent d'aucune photo particulière.

Le modèle de région complète apprend à rejeter les fragments et les fusions de plusieurs objets. Les références d'apprentissage et leurs variations fournissent les positifs. Une proposition est positive à partir de 0,70 d'IoU avec une référence, négative jusqu'à 0,35 ou si elle couvre plusieurs références ; les cas intermédiaires sont exclus de cet apprentissage. Les zones de fond explicitement annotées complètent les négatifs.

La sélection compare les seuils de région complète 0,4 et 0,6, les deux familles de propositions et deux règles de classement des doublons. La seconde règle favorise les régions plus grandes à scores comparables ; en cas d'égalité des mesures de validation, elle est préférée. Les masques individuels servent à détecter les doublons, afin de conserver deux fruits dont seuls les rectangles se chevauchent.

## Données et validation

Les partitions par scène du protocole parent restent inchangées. La sélection utilise 1 072 exemples positifs augmentés provenant de l'apprentissage ; ce nombre compte des variations d'objets existants, pas 1 072 nouvelles photos. Il inclut 22 régions revues sur huit photos supplémentaires. Dix régions dont le contour visible a été vérifié contribuent aussi aux positifs du modèle de région complète ; les autres ne servent qu'à la catégorie. Les augmentations modifient l'éclairage, la saturation, le flou et légèrement le contour. Chaque image puis chaque catégorie est équilibrée dans les poids d'apprentissage.

La revue positive est enregistrée dans `data/recognition_benchmark/training_positive_reviews.json`, avec l'acteur de revue, les groupes sélectionnés et les empreintes des fichiers. Elle ne valide pas l'exhaustivité des images. Les photos `ext012`, `ext015` et `ext016` sont exclues : leur séance du 15 juin 2026 est partagée avec `img051` de validation. Les copies identiques, les modifications d'annotations et les conflits de séance sont contrôlés avant l'ajustement. Les huit photos utilisées sont signalées comme apprentissage dans l'inventaire externe.

Le choix exige d'abord au moins une détection correcte de chacune des trois catégories sur les références réelles de validation. Cette condition évite qu'une moyenne favorable masque l'échec complet d'une catégorie. Parmi les configurations satisfaisant cette condition, il maximise le F1 macro du domaine de validation le plus faible, puis réduit les faux positifs. Les captures de diagnostic ne fournissent ni exemples d'apprentissage ni paramètres particuliers. Les résultats détaillés figurent dans `validation_comparison.csv`, `selection.json` et `test/precision_recall_f1.csv`.

Les scènes réservées ont déjà servi à des diagnostics de développement : leurs résultats sont un bilan de diagnostic, pas un nouveau test indépendant. Les compositions contrôlées réutilisent uniquement les sources de leur partition et ne remplacent pas des scènes naturelles complexes. Aucune référence naturelle complexe exhaustive n'est validée dans ce protocole. Les annotations partielles restent exclues du comptage des faux positifs.

La reconnaissance demeure expérimentale. Les objets fortement superposés, les fruits bicolores et les décors colorés peuvent produire des régions incorrectes. Des illustrations ou dessins diffèrent aussi des photos d'apprentissage. Un score élevé ne garantit pas une catégorie correcte et plusieurs bananes accolées peuvent rester une seule région ; les nombres de régions ne constituent pas un comptage fiable des fruits individuels.

## Résultats et décision d'intégration

| Version | Configuration | F1 macro, compositions de diagnostic | F1 macro, références réelles simples |
|---|---|---:|---:|
| Avant enrichissement, condition des trois catégories | Forêt avec texture, régions complètes | 0,044 | 0,000 |
| Après enrichissement, sélection sur validation | SVM équilibré, propositions hybrides | 0,333 | 0,333 |
| Après réentraînement sur apprentissage et validation | Même configuration SVM | 0,327 | 0,333 |

Le modèle sélectionné obtient 0,633 sur le domaine de validation le plus faible et au moins une détection correcte de chacune des trois catégories sur les références réelles de validation. Cela ne se traduit pas par une reconnaissance fiable sur les scènes réservées. Ces dernières contiennent neuf compositions contrôlées et quatre images réelles simples ; aucun test naturel complexe exhaustif n'est disponible.

Un contrôle sur l'ancienne photo externe propre avec une pomme et une banane montre encore une erreur : la pomme est reconnue, la banane reçoit une étiquette poivron. Les captures d'illustrations restent également incorrectes. Le candidat n'est donc pas activé par défaut. L'enrichissement et les tests de fonctionnement ne constituent pas une résolution complète du problème de généralisation.

Le dossier `before_enrichment` conserve le modèle et ses mesures précédents. Le modèle sélectionné est `models/fruit_objects.joblib`. La version réentraînée, `models/fruit_objects_refit.joblib`, utilise 1 560 régions augmentées issues d'apprentissage et validation ; le test n'est pas utilisé pour ajuster ses poids. Ses mesures sont dans `refit/test`, avec une traçabilité séparée dans `refit/audit.json`. Les scores de validation de la sélection ne mesurent pas cette version réentraînée.

Les scores SVM internes et les catégories prédites peuvent également diverger, comme le précise la [documentation de SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC). Cette limite de calibration explique certaines divergences observées, mais pas toutes les erreurs de catégorie ou de localisation.

## Reproduction

Depuis la racine du projet, avec l'environnement Python existant :

```bash
python scripts/train_object_recognition.py
python scripts/train_object_recognition.py --refit-train-validation
python -m streamlit run streamlit_app.py
```

La page propose « Objets complets (candidat) » lorsque le modèle est présent. Elle utilise la version réentraînée si celle-ci existe, sinon le modèle sélectionné. Aucun détecteur préentraîné ni nouvelle bibliothèque n'est nécessaire.

Pour exporter une prédiction en ligne de commande :

```bash
python src/recognize.py chemin/photo.jpg --model models/fruit_objects_refit.joblib
```
