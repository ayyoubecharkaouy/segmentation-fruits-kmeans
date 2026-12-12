# Protocole de reconnaissance par scènes

Ce protocole est séparé de l’étude comparative K-means et du prototype historique. Il utilise les images déjà présentes ; aucune nouvelle photo n’est nécessaire pour l’exécuter.

Une [source publique annotée pour élargir le corpus](PUBLIC_DATA.md) est documentée séparément. Ses images ne sont pas incluses dans les scores actuels.

`protocol.json` fige les scènes, les partitions, les empreintes des fichiers et des pixels décodés, et la portée des références. `scene_manifest.csv` fournit une vue tabulaire. Les scènes et doublons exacts ne peuvent pas traverser train, validation et test. Les anciennes photos de diagnostic sont exclues de ces trois partitions. Les poids du prototype historique, entraînés sur davantage de scènes, ne sont pas réutilisés.

La première version contient 24 images d’apprentissage, 8 de validation et 9 de test. Onze références simples existantes ont été contrôlées visuellement comme complètes. Les masques partiels des scènes complexes ne permettent pas de déclarer les autres détections fausses : ils restent des exemples positifs ou des annotations à revoir. Les crops `img011` et `img017`, dont l’unité d’objet est ambiguë, sont exclus des exemples positifs utilisés.

Des compositions contrôlées complètent l’apprentissage et l’évaluation : rotations, changements d’éclairage, objets se touchant ou se masquant, fonds variés et scènes sans cible. Chaque composition utilise uniquement les fruits de sa partition. Les catégories et les images sources sont échantillonnées de façon équilibrée. Les pixels et masques sont déterministes pour la graine 42. Les références décrivent les instances rendues ; elles ne remplacent pas des annotations exhaustives de photographies naturelles.

Le classifieur et le rejet des régions sont appris uniquement sur train. Le second distingue un objet visible suffisamment complet d’un fragment ou d’une fusion, y compris quand tous les pixels du fragment appartiennent à un fruit. Les exemples de fond photographique proviennent uniquement des rectangles explicitement annotés dans les scènes train. La configuration est choisie sur la validation en privilégiant le domaine le plus faible. Son modèle, ses seuils, ses partitions et son code sont figés avant le test.

```bash
python scripts/run_recognition_benchmark.py prepare
python scripts/run_recognition_benchmark.py train
python scripts/run_recognition_benchmark.py test
python scripts/render_recognition_benchmark.py
python scripts/analyze_recognition_benchmark.py
```

Les résultats sont dans `results/recognition/generalization/`, le candidat dans `models/fruit_generalization.joblib`. Les mesures distinguent précision, rappel, F1, faux positifs, oublis et rappel des propositions. Les résultats réels et les compositions contrôlées sont présentés séparément. `test/error_cause_summary.csv` vérifie aussi la classification et le rejet sur les masques de référence pour identifier les erreurs restantes ; il ne s'agit pas d'une performance de détection. La généralisation aux scènes naturelles complexes n’est pas démontrée tant que leurs références restent partielles.

## Compléter les annotations existantes

`annotation_review_queue.csv` recense les références manquantes ou non exhaustives. Les copies de travail des 24 photos supplémentaires sont préparées dans `review_images/` et leurs polygones typés dans `review_annotations/`. Les fichiers initiaux ne sont pas modifiés. Les images préparées, régénérables, sont exclues de Git.

```bash
labelme data/recognition_benchmark/review_images --output data/recognition_benchmark/review_annotations --labels pomme,banane,poivron,autre
```

Vérifier chaque objet cible visible, sa catégorie et les produits oubliés. Plusieurs morceaux visibles d’un même fruit partagent le même `group_id` ; deux fruits distincts ont des identifiants distincts. La catégorie `autre` décrit les produits non cibles. Une image sans fruit cible peut aussi être une référence complète négative. Deux prises du même étal, du même arbre ou du même plateau doivent partager le même `scene_id`, même si elles ont des noms différents.

`scene_review_suggestions.csv` propose un regroupement conservateur des photos externes par date de prise de vue EXIF. Il permet notamment de repérer les vues du même plateau ou de la même séance ; une vérification visuelle reste nécessaire. Ces suggestions ne changent pas automatiquement les partitions. Elles se régénèrent avec `python scripts/audit_external_recognition_scenes.py`.

Une revue complète s’enregistre explicitement, par exemple :

```bash
python scripts/review_recognition_annotations.py ext010 --scene-id plateau_coings --reviewer nom_du_responsable --complete
```

Cette commande ne prédit pas les catégories et ne valide pas automatiquement un brouillon. Elle enregistre la déclaration de revue et les empreintes de la version contrôlée. Pour intégrer les nouvelles références, archiver l’ancien protocole puis reconstruire et réentraîner :

```bash
python scripts/review_recognition_annotations.py --rebuild-protocol
python scripts/run_recognition_benchmark.py all
python scripts/render_recognition_benchmark.py
```

Un ancien modèle ou un ancien bilan ne peut pas servir à évaluer silencieusement un protocole modifié. Un jeu plus représentatif et des références vérifiées améliorent la solidité de l’évaluation ; ils ne garantissent pas un bon résultat sur toute photo possible.
