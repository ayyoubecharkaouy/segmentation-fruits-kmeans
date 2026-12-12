# Évaluation de la reconnaissance par scènes

Le modèle est entraîné de zéro sur la partition train. Ses seuils et son classifieur sont choisis sur la validation, puis figés avant le calcul du test.

Configuration retenue : `svm_probability_c0.3_objects_0.4`. La sélection maximise le plus faible F1 macro des domaines de validation.

Le test contient 4 photos réelles avec références complètes, 9 compositions contrôlées et 0 scène réelle complexe entièrement annotée.

**Portée :** les scènes sont distinctes entre partitions, mais le corpus et les méthodes ont déjà été examinés pendant le développement. Les compositions ne sont pas des photos naturelles indépendantes. Ces résultats ne démontrent pas une reconnaissance fiable sur toute image.

| Domaine | Catégorie | Précision | Rappel | F1 | TP | FP | FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| controlled_composite | banane | 1.000 | 0.111 | 0.200 | 1 | 0 | 8 |
| controlled_composite | poivron | 0.062 | 0.500 | 0.111 | 1 | 15 | 1 |
| controlled_composite | pomme | 0.800 | 0.500 | 0.615 | 4 | 1 | 4 |
| real_complete | banane | 0.000 | 0.000 | 0.000 | 0 | 0 | 1 |
| real_complete | poivron | 0.000 | 0.000 | 0.000 | 0 | 4 | 2 |
| real_complete | pomme | 1.000 | 1.000 | 1.000 | 1 | 0 | 0 |

Les références réelles non exhaustives sont exclues des mesures de faux positifs. Les brouillons typés des 24 photos supplémentaires et la file de revue sont dans `data/recognition_benchmark/`.

Les compositions avec zéro cible évaluent aussi les fausses détections. Les colonnes `proposal_recall`, `fp` et `fn` de `test/images.csv` permettent de distinguer un défaut de proposition de régions et un défaut de classification.

Le modèle historique reste disponible ; le candidat est proposé séparément dans Streamlit. Aucune solution de détection préentraînée n’est utilisée.

Reproduction : `python scripts/run_recognition_benchmark.py all`, puis `python scripts/render_recognition_benchmark.py`.
