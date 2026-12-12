"""Synchroniser le bilan du candidat depuis ses résultats appariés vérifiés."""
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from learned_recognition import MODEL, source_hash
from recognition_protocol import digest

FOLDER = ROOT/'results/recognition/recommendations'
START, END = '<!-- LEARNED_RECOGNITION_START -->','<!-- LEARNED_RECOGNITION_END -->'


def main():
    audit=json.loads((FOLDER/'paired_audit.json').read_text())
    if audit['model_sha256']!=digest(MODEL) or audit['source_sha256']!=source_hash():
        raise ValueError('Le modèle ou le moteur ne correspond plus au bilan.')
    if audit['protocol_sha256']!=digest(ROOT/'data/recognition_stage2/protocol.json'):
        raise ValueError('Les références ne correspondent plus au bilan.')
    selection=json.loads((FOLDER/'learned_selection.json').read_text())
    if selection['model_sha256']!=audit['model_sha256']:
        raise ValueError('La sélection ne correspond pas au modèle évalué.')
    training=json.loads((FOLDER/'learned_training_audit.json').read_text())
    summary=pd.read_csv(FOLDER/'paired_summary.csv')
    per_class=pd.read_csv(FOLDER/'paired_per_class.csv')
    images=pd.read_csv(FOLDER/'paired_images.csv')
    names=dict(real_isolated='Photos simples',real_natural='Photos naturelles',controlled_composite='Compositions contrôlées')
    chosen=selection['selected']
    object_first=selection.get('pixel_foreground')=='visible_objects'
    rows=[]
    for domain in ('real_isolated','real_natural','controlled_composite'):
        for model in ('equilibre_avec_abstention','fond_appris'):
            row=summary[(summary.model==model)&(summary.split=='test')&(summary.domain==domain)].iloc[0]
            count=len(images[(images.model==model)&(images.split=='test')&(images.domain==domain)])
            label='Équilibré + abstention' if model.startswith('equilibre') else 'Fond appris'
            rows.append(f'| {names[domain]} ({count}) | {label} | {int(row.tp)} | {int(row.fp)} | {int(row.fn)} | {row.micro_f1:.3f} | {row.macro_f1:.3f} |')
    lines=[
        '# Candidat : fond appris et instances spatiales','',
        'Le diagnostic avec les masques de référence confirme deux causes distinctes : des objets fusionnés ou fragmentés avant classification, '
        'et des fruits correctement classés mais rejetés par le modèle de région complète. Les résultats par étape sont dans '
        '[oracle_summary.csv](oracle_summary.csv) ; ils ne mesurent pas une détection automatique. Le modèle historique a appris certaines '
        'images du protocole récent et ne constitue pas une référence indépendante.','',
        ('Le candidat conserve d’abord les cibles et les objets non cibles explicitement annotés au premier plan, puis rejette les non-cibles à la classification. '
         if object_first else 'Le candidat apprend directement un masque cible/non-cible. ') +
        'Le masque est appris avec une forêt aléatoire sur **30 mesures de couleur et texture locale**, '
        'sans coordonnées absolues. Le grand côté est limité à **384 pixels** pour toutes les photos. Les composantes spatiales sont '
        'nettoyées légèrement, puis éventuellement séparées par distance, couleur et watershed. Chaque région est classée en '
        '`pomme`, `banane`, `poivron` ou `autre`. Le précédent rejet fondé sur la forme de région complète ne participe pas à ce moteur.','',
        f'Le classifieur retenu est **{chosen["classifier"]}** ; seuil de pixel **{chosen["pixel_threshold"]}**, '
        f'séparation des contacts **{chosen["split_instances"]}**, seuil de catégorie **{chosen["min_score"]}**. '
        f'L’apprentissage utilise **{sum(r["n_pixels"] for r in training["pixel_samples"]):,} pixels échantillonnés, augmentations comprises**, '
        f'et **{len(training["regions"]):,} régions augmentées**. Les pixels inconnus des annotations partielles sont exclus. '
        'La configuration maximise le F1 micro du domaine de validation le plus faible, puis la moyenne des domaines, '
        'puis minimise les faux positifs. Chaque variante de masque compare 36 configurations : trois classifieurs, trois seuils de pixel, '
        f'deux options de séparation et deux seuils de catégorie, soit {len(selection["candidates"])} configurations archivées. '
        'La décision entre les variantes utilise seulement leurs résultats de validation. '
        'Les scènes test déjà consultées pendant le développement restent des diagnostics.','',
        '**La validation naturelle reste en échec dans les deux variantes** (F1 micro nul sur deux photos de la même séance). '
        'La variante qui conserve les objets non cibles au premier plan ne fait pas mieux. Le masque cible/non-cible est conservé '
        'sur la validation : moyenne des domaines 0,473, contre 0,446 pour la variante objets. '
        'Les essais intermédiaires sont archivés dans `target_pixel_attempt/` et `object_pixel_attempt/`, avec les sources '
        'd’apprentissage utilisées. Ce constat ne démontre pas une amélioration des scènes naturelles.','',
        'Les scores SVM utilisent '
        'les sorties `predict_proba`, comme la sélection ; ces scores ne sont pas une garantie de justesse.','',
        'Les [neuf photos revues](../../../data/recognition_stage2/README.md) comprennent huit références de cibles complètes '
        'et une référence partielle. Les polygones sont approximatifs. Les trois nouvelles photos naturelles de test proviennent '
        'd’une même séance ; ce diagnostic de développement ne constitue pas un nouveau test indépendant. '
        'Les scènes, jours de capture et doublons ne traversent pas les partitions. Aucune annotation ni nom de fichier '
        'n’est consulté pendant la prédiction.','',
        '| Domaine du diagnostic test | Modèle | TP | FP | FN | F1 micro | F1 macro |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |',*rows,'',
        'Les appariements exigent la catégorie correcte et une IoU de boîte ≥ 0,5. Le F1 micro cumule les détections ; '
        'le F1 macro donne le même poids aux trois catégories, y compris celles sans référence dans un domaine. '
        'Le masque fruit/fond, le rappel des propositions et la classification avec contours de référence sont aussi exportés séparément. '
        'Le modèle équilibré est exécuté à son échelle habituelle de 256 pixels ; le candidat utilise 384 pixels. '
        'La comparaison porte donc sur les deux pipelines complets.','',
        '**Le modèle par défaut reste inchangé.** Le candidat se sélectionne explicitement dans Streamlit sous '
        '**Modèle de reconnaissance → Fond appris (candidat)**. Les erreurs de séparation, les fruits partiellement cachés et '
        'le faible nombre de scènes naturelles limitent toujours la reconnaissance et le comptage. Aucun résultat ne démontre '
        'une détection fiable sur toutes les images.','',
        'Figures : [banane simple](figures/test_img020_comparison.jpg), '
        '[pommes en scène naturelle](figures/test_ext006_comparison.jpg), '
        '[bananes occultées](figures/test_ext013_comparison.jpg). Toutes les scènes test sont exportées dans `figures/`.','',
        '```bash','python scripts/train_learned_recognition.py'+(' --foreground-objects' if object_first else ''),
        'python scripts/evaluate_learned_recognition.py','python scripts/summarize_learned_recognition.py',
        'python scripts/predict_learned_recognition.py chemin/photo.jpg','```','',
        'Modèle : `models/fruit_learned.joblib`. Références : `data/recognition_stage2/`. '
        'Les modèles historiques et l’étude K-means restent conservés. Aucun modèle préentraîné, service distant '
        'ou paquet supplémentaire n’a été ajouté.','',
        'Références méthodologiques : [segmentation par mesures locales et forêt aléatoire](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_trainable_segmentation.html), '
        '[watershed par distance](https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html), '
        '[limites des probabilités de SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html). '
        'Les mesures locales, la préparation des références, les partitions et la décision sont implémentées dans le projet.','']
    # Les chemins du README sont locaux à ce dossier ; l’annexe emploie ceux de la racine.
    text='\n'.join(lines)
    (FOLDER/'README.md').write_text(text)
    annexe=text.replace('# Candidat : fond appris et instances spatiales','## Annexe D. Fond appris et instances spatiales')
    annexe=annexe.replace('(oracle_summary.csv)','(results/recognition/recommendations/oracle_summary.csv)')
    annexe=annexe.replace('(../../../data/','(data/').replace('(figures/','(results/recognition/recommendations/figures/')
    block=START+'\n'+annexe+END
    path=ROOT/'RAPPORT_PROJET.md'; report=path.read_text()
    if START in report:
        before,rest=report.split(START,1);_,after=rest.split(END,1)
        report=before+block+after
    else:
        report=report.rstrip()+'\n\n'+block+'\n'
    path.write_text(report)
    print(FOLDER/'README.md')


if __name__=='__main__':
    main()
