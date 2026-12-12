# Candidat : fond appris et instances spatiales

Le diagnostic avec les masques de référence confirme deux causes distinctes : des objets fusionnés ou fragmentés avant classification, et des fruits correctement classés mais rejetés par le modèle de région complète. Les résultats par étape sont dans [oracle_summary.csv](oracle_summary.csv) ; ils ne mesurent pas une détection automatique. Le modèle historique a appris certaines images du protocole récent et ne constitue pas une référence indépendante.

Le candidat apprend directement un masque cible/non-cible. Le masque est appris avec une forêt aléatoire sur **30 mesures de couleur et texture locale**, sans coordonnées absolues. Le grand côté est limité à **384 pixels** pour toutes les photos. Les composantes spatiales sont nettoyées légèrement, puis éventuellement séparées par distance, couleur et watershed. Chaque région est classée en `pomme`, `banane`, `poivron` ou `autre`. Le précédent rejet fondé sur la forme de région complète ne participe pas à ce moteur.

Le classifieur retenu est **svm_c3** ; seuil de pixel **0.7**, séparation des contacts **True**, seuil de catégorie **0.4**. L’apprentissage utilise **174,600 pixels échantillonnés, augmentations comprises**, et **1,184 régions augmentées**. Les pixels inconnus des annotations partielles sont exclus. La configuration maximise le F1 micro du domaine de validation le plus faible, puis la moyenne des domaines, puis minimise les faux positifs. Chaque variante de masque compare 36 configurations : trois classifieurs, trois seuils de pixel, deux options de séparation et deux seuils de catégorie, soit 72 configurations archivées. La décision entre les variantes utilise seulement leurs résultats de validation. Les scènes test déjà consultées pendant le développement restent des diagnostics.

**La validation naturelle reste en échec dans les deux variantes** (F1 micro nul sur deux photos de la même séance). La variante qui conserve les objets non cibles au premier plan ne fait pas mieux. Le masque cible/non-cible est conservé sur la validation : moyenne des domaines 0,473, contre 0,446 pour la variante objets. Les essais intermédiaires sont archivés dans `target_pixel_attempt/` et `object_pixel_attempt/`, avec les sources d’apprentissage utilisées. Ce constat ne démontre pas une amélioration des scènes naturelles.

Les scores SVM utilisent les sorties `predict_proba`, comme la sélection ; ces scores ne sont pas une garantie de justesse.

Les [neuf photos revues](../../../data/recognition_stage2/README.md) comprennent huit références de cibles complètes et une référence partielle. Les polygones sont approximatifs. Les trois nouvelles photos naturelles de test proviennent d’une même séance ; ce diagnostic de développement ne constitue pas un nouveau test indépendant. Les scènes, jours de capture et doublons ne traversent pas les partitions. Aucune annotation ni nom de fichier n’est consulté pendant la prédiction.

| Domaine du diagnostic test | Modèle | TP | FP | FN | F1 micro | F1 macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Photos simples (4) | Équilibré + abstention | 1 | 1 | 3 | 0.333 | 0.333 |
| Photos simples (4) | Fond appris | 1 | 1 | 3 | 0.333 | 0.333 |
| Photos naturelles (3) | Équilibré + abstention | 1 | 2 | 6 | 0.200 | 0.133 |
| Photos naturelles (3) | Fond appris | 0 | 13 | 7 | 0.000 | 0.000 |
| Compositions contrôlées (9) | Équilibré + abstention | 7 | 1 | 18 | 0.424 | 0.311 |
| Compositions contrôlées (9) | Fond appris | 8 | 5 | 17 | 0.421 | 0.404 |

Les appariements exigent la catégorie correcte et une IoU de boîte ≥ 0,5. Le F1 micro cumule les détections ; le F1 macro donne le même poids aux trois catégories, y compris celles sans référence dans un domaine. Le masque fruit/fond, le rappel des propositions et la classification avec contours de référence sont aussi exportés séparément. Le modèle équilibré est exécuté à son échelle habituelle de 256 pixels ; le candidat utilise 384 pixels. La comparaison porte donc sur les deux pipelines complets.

**Le modèle par défaut reste inchangé.** Le candidat se sélectionne explicitement dans Streamlit sous **Modèle de reconnaissance → Fond appris (candidat)**. Les erreurs de séparation, les fruits partiellement cachés et le faible nombre de scènes naturelles limitent toujours la reconnaissance et le comptage. Aucun résultat ne démontre une détection fiable sur toutes les images.

Figures : [banane simple](figures/test_img020_comparison.jpg), [pommes en scène naturelle](figures/test_ext006_comparison.jpg), [bananes occultées](figures/test_ext013_comparison.jpg). Toutes les scènes test sont exportées dans `figures/`.

```bash
python scripts/train_learned_recognition.py
python scripts/evaluate_learned_recognition.py
python scripts/summarize_learned_recognition.py
python scripts/predict_learned_recognition.py chemin/photo.jpg
```

Modèle : `models/fruit_learned.joblib`. Références : `data/recognition_stage2/`. Les modèles historiques et l’étude K-means restent conservés. Aucun modèle préentraîné, service distant ou paquet supplémentaire n’a été ajouté.

Références méthodologiques : [segmentation par mesures locales et forêt aléatoire](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_trainable_segmentation.html), [watershed par distance](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html), [limites des probabilités de SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html). Les mesures locales, la préparation des références, les partitions et la décision sont implémentées dans le projet.
