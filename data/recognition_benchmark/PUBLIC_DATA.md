# Source annotée pour élargir le corpus

La version 1.0 de [Duhok-FruitVeg16 (DFV16)](https://zenodo.org/records/22783222), publiée le 16 septembre 2026, fournit 3 017 photographies et 12 985 objets annotés par boîtes. Les scènes comprennent plusieurs produits, des chevauchements et des variations de prise de vue. Les catégories comprennent Apple Red, Apple Yellow, Banana et Pepper Green, qui correspondent aux trois catégories principales du projet après regroupement des deux types de pommes.

L'archive d'images et de boîtes est [DFV16_v1.0_YOLO_Detection.zip](https://zenodo.org/records/22783222/files/DFV16_v1.0_YOLO_Detection.zip?download=1), annoncée à environ 7,8 Go. Son MD5 publié est `9469e193fa705cb465bbb1c3efa638b4`. Les archives de crops de classification ne remplacent pas les photographies complètes pour évaluer les détections multiples.

Le terme YOLO désigne ici le format des fichiers d'annotation. Ces données peuvent être utilisées avec une méthode classique ; elles n'imposent aucun détecteur préentraîné.

La licence annoncée est CC BY 4.0. Attribution : Batool Abdulsatar Abdulghani, Duhok-FruitVeg16 Dataset, version 1.0, DOI [10.5281/zenodo.22783222](https://doi.org/10.5281/zenodo.22783222).

Avant intégration, les noms et indices des catégories doivent être lus dans les métadonnées de l'archive. Les autres produits restent des distracteurs, sans devenir des pommes, bananes ou poivrons. Une boîte n'est pas un masque de segmentation : elle sert à évaluer la localisation ; un masque rempli rectangulaire ne doit pas être présenté comme une vérité terrain pixel à pixel.

Le découpage fourni est effectué par photographie d'origine. Pour le protocole du projet, les photographies apparentées d'une même séance doivent aussi rester ensemble. Une inspection des annotations et des quasi-doublons reste nécessaire. Le corpus ne contient qu'une catégorie Pepper Green et ne suffit donc pas, à lui seul, à démontrer une reconnaissance de tous les poivrons et piments.

Les données de cette source ne sont pas encore intégrées au modèle ni aux scores publiés dans ce dépôt. L'accès réseau depuis le terminal d'exécution a échoué à la résolution DNS ; aucun téléchargement de cette archive volumineuse n'a été réalisé. Les images existantes, leurs annotations et les poids historiques restent conservés.
