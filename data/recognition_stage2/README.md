# Références du candidat à fond appris

Cette étape réutilise les photos déjà téléchargées. Elle ne modifie ni le protocole initial ni les annotations historiques. Les nouveaux polygones ont été inspectés visuellement par l'assistant ; leurs frontières sont approximatives et restent révisables. Les planches `reference_review_01.png` à `03.png` montrent les contours et identifiants retenus.

| Photo | Partition | Cibles visibles retenues | Exhaustivité des cibles |
| --- | --- | --- | --- |
| ext011 | apprentissage | 1 banane | complète |
| ext019 | apprentissage | 1 poivron | complète |
| ext021 | apprentissage | 2 poivrons | complète |
| ext018 | apprentissage | 5 poivrons explicitement identifiés | partielle |
| ext012 | validation | 1 banane | complète |
| ext015 | validation | 1 banane, fragments regroupés | complète |
| ext006 | test diagnostique | 2 pommes | complète |
| ext008 | test diagnostique | 2 pommes | complète |
| ext013 | test diagnostique | 3 bananes, fragments regroupés | complète |

Un `group_id` désigne un objet visible. Les fragments du même objet partagent cet identifiant, même s'ils ne se touchent pas. Les trois lobes de `ext019` appartiennent ainsi à **un seul poivron**. La catégorie `autre` désigne des régions non cibles explicitement dessinées : coings, concombres, tomates, grenade ou raisin. Elle ne signifie pas qu'on dispose d'un inventaire de tous les objets non cibles.

Dans une photo complètement revue, les pixels hors cibles peuvent servir de négatifs pour la segmentation fruit/non-fruit. Dans une photo partiellement annotée, les pixels sans référence restent **inconnus** et sont exclus de cet apprentissage ; seuls les polygones négatifs explicites sont utilisables. Une cible a priorité sur un polygone négatif approximatif qui la recouvre.

La variante `--foreground-objects` conserve aussi les objets `autre` explicitement dessinés dans le premier plan : leur rejet intervient après la formation des régions. Les anciens rectangles de fond portent `is_background=True` et restent négatifs. Les pixels non annotés d'une photo partielle restent inconnus dans les deux variantes. La référence complète porte sur les cibles ; l'inventaire des objets non cibles n'est pas supposé exhaustif. Le F1 de détection évalue toujours uniquement pomme, banane et poivron.

`reviews.json` conserve les empreintes des sources, pixels et annotations. `protocol.json` regroupe les alias de scènes et les jours de capture avant l'apprentissage. Les partitions du protocole parent sont conservées. `ext012`, `ext015` et l'ancienne `img051` restent en validation ; `ext006`, `ext008` et `ext013`, prises le même jour, restent ensemble en test. Les copies préparées dans `images/` sont régénérables par `src/learned_recognition_data.py` depuis les JPG bruts et exclues de Git.

Les trois nouvelles photos naturelles de test appartiennent à **une seule séance**. Le corpus a déjà été consulté pendant le développement : cette partition constitue un diagnostic réservé, **pas un nouveau test indépendant**. Les compositions contrôlées et les photos simples sont évaluées séparément. Aucun résultat de ce petit corpus ne démontre une reconnaissance sur n'importe quelle image.

Sources originales et licences : [manifeste du jeu supplémentaire](../evaluation_external/manifest.csv), [sources des photos initiales](../README.md).
