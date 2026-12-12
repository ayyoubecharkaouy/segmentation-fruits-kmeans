# Reconnaissance avec indices équilibrés et abstention

Le SVM à noyau RBF peut attribuer un score élevé à une région très éloignée des exemples appris. Le score seul ne prouve donc pas qu'une région est un poivron, une pomme ou une banane.

La correction équilibre les distances entre les trois familles de caractéristiques après standardisation : forme (25 mesures), couleur (84) et texture (80). Chaque famille reçoit un tiers du poids total dans la configuration retenue. Les autres variantes sont conservées dans `validation_comparison.csv`. Les propositions K-means, le modèle de région complète et ses seuils restent ceux du candidat parent.

Les six variantes utilisent uniquement les exemples d'apprentissage du protocole par scènes. La sélection utilise le plus faible F1 macro parmi les domaines de validation, puis le nombre de faux positifs en cas d'égalité. La variante équilibrée avec C = 1 obtient 0,634 contre 0,562 pour le parent. Cette amélioration de validation concerne le classifieur sans abstention.

L'application applique ensuite une abstention commune à toutes les photos : pour chaque catégorie, le quantile 99 % des distances au plus proche autre support de même catégorie définit une enveloppe d'apprentissage. Une région prédite hors de cette enveloppe reste « non reconnu ». Le calcul utilise les supports d'apprentissage seulement. La règle ne dépend ni du nom de fichier, ni d'un type de fond, ni d'une image de diagnostic. Elle constitue une heuristique de prudence, pas une probabilité calibrée ni une garantie de détection des images inconnues.

| Partition et domaine | Images | F1 sans abstention | F1 avec abstention |
|---|---:|---:|---:|
| Validation, compositions contrôlées | 9 | 0,634 | 0,399 |
| Validation, références réelles simples | 3 | 1,000 | 0,667 |
| Test, compositions contrôlées | 9 | 0,422 | 0,256 |
| Test, références réelles simples | 4 | 0,333 | 0,333 |

Sur la validation, les faux positifs passent de 5 à 0. Sur le test, ils passent de 16 à 2. L'abstention écarte respectivement 12 et 18 régions, y compris des fruits correctement classés. Le rappel des bananes et des poivrons reste insuffisant : l'amélioration ne permet pas d'affirmer que les trois catégories sont reconnues sur toute image.

Les compositions sont générées avec des objets provenant uniquement de leur partition. Elles ne remplacent pas une évaluation sur des photos naturelles complexes. Aucun exemple complexe réel ne dispose encore d'une annotation exhaustive acceptée dans ce protocole. Les captures contenant déjà contours et texte ne constituent pas des images originales de test ; leur analyse ne mesure pas la précision de reconnaissance.

Deux diagnostics de développement illustrent cette limite. Sur la capture annotée représentant une pomme et des bananes, les cinq propositions initialement classées poivron deviennent non reconnues. Cela supprime ces fausses étiquettes, sans identifier correctement les fruits. Sur l'ancienne photo externe propre contenant une pomme et une banane, le modèle équilibré conserve encore une fausse étiquette poivron et rejette une autre région. Le prototype historique reconnaît les deux catégories sur cette photo. Le nouveau modèle ne constitue donc pas une amélioration sur chaque image et l'abstention ne résout pas toutes les erreurs. Ces diagnostics ne participent ni à l'apprentissage ni à la sélection des poids et ne sont pas présentés comme un test indépendant.

Les dossiers `validation/raw`, `validation/guarded`, `test/raw` et `test/guarded` contiennent précision, rappel et F1 par catégorie. `evaluation_audit.json` identifie le modèle, le protocole et la règle d'abstention par leurs empreintes. Les résultats du candidat parent restent séparés dans `../generalization/` et ne comprennent pas cette abstention.

Reproduction depuis la racine du projet, avec l'environnement Python existant activé :

```bash
python scripts/compare_balanced_recognition.py
python scripts/evaluate_balanced_recognition.py
```

La première commande sélectionne sur la validation ; la seconde mesure le candidat figé et sa règle d'abstention sans les ajuster sur le test. Les mesures du test restent un diagnostic de ce corpus limité.
