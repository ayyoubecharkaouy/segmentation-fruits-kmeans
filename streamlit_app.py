"""Interface de comparaison K-means dans les trois espaces couleur du sujet."""

import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from web_inference import SPACES, analyse_image
from recognition import DEFAULT_MODEL, load_classifier
from web_recognition import predict_uploaded_photo
import region_recognition as recognition_engine
from general_recognition import DEFAULT_MODEL as SCENE_MODEL
import general_recognition as scene_engine
import balanced_recognition as balanced_engine
import recognition_support as support_engine
import object_recognition as object_engine
import learned_recognition as learned_engine
LEARNED_IMPORTED_SOURCE = learned_engine.source_hash()

OBJECTS_REFIT_MODEL = ROOT / 'models/fruit_objects_refit.joblib'

st.set_page_config(page_title='Segmentation de fruits · K-means', page_icon='🍎', layout='wide')


@st.cache_resource(show_spinner=False)
def get_recognition_model(model_path, fingerprint):
    if Path(model_path) == learned_engine.MODEL:
        return learned_engine.load_learned_classifier(model_path)
    if Path(model_path) in (object_engine.MODEL, OBJECTS_REFIT_MODEL):
        return object_engine.load_object_classifier(model_path)
    return load_classifier(model_path)


def display_recognition(payload):
    prediction = payload.get('recognition')
    if prediction is None:
        if payload.get('recognition_error'):
            st.warning(payload['recognition_error'])
        return
    st.subheader('Reconnaissance des fruits — extension expérimentale')
    st.image(prediction['image'], caption='Contours cyan des régions retenues et catégories prédites.', width='stretch')
    labels = prediction['result']['classes_presentes']
    if labels:
        st.write('**Catégories prédites :** ' + ', '.join(labels) + '.')
    else:
        st.info('Aucune catégorie cible retenue par le modèle pour cette photo.')
    unknown = prediction['result'].get('unrecognized_regions', 0)
    if unknown:
        st.info(f'{unknown} région(s) sans catégorie suffisamment soutenue par les exemples appris. '
                'Elles sont conservées dans le JSON et omises de l’image annotée ; ce nombre ne compte pas des fruits reconnus.')
    st.caption('Les étiquettes proviennent du classifieur local utilisant couleur, forme et texture. '
               'Les scores ne garantissent pas la justesse des catégories. Les méthodes utilisent leurs critères de rejet pour écarter des régions incertaines ; '
               'des erreurs et des fruits manquants restent possibles.')
    stem = Path(prediction['result']['image']).stem
    left, right = st.columns(2)
    with left:
        st.download_button('Télécharger les contours et étiquettes', prediction['image'],
                           file_name=f'{stem}_reconnaissance.png', mime='image/png', width='stretch')
    with right:
        st.download_button('Télécharger les prédictions JSON', prediction['json'],
                           file_name=f'{stem}_reconnaissance.json', mime='application/json', width='stretch')


def display_result(payload):
    result = payload['result']
    st.subheader(result['image'])
    width, height = result['processing_size']
    st.image(payload['original'], caption=f'Image préparée · {width} × {height} pixels', width=420)
    ks = result['parameters']['ks']
    tabs = st.tabs([f'K = {k}' for k in ks])
    for tab, k in zip(tabs, ks):
        with tab:
            current = {item['color_space']: item for item in payload['configurations'] if item['k'] == k}
            for column, space in zip(st.columns(3), SPACES):
                with column:
                    st.markdown(f'**{space.replace("_", " ")}**')
                    st.image(current[space]['reconstruction'], caption='Segmentation en couleurs moyennes RGB', width='stretch')
            with st.expander('Afficher les cartes de groupes'):
                for column, space in zip(st.columns(3), SPACES):
                    with column:
                        st.image(current[space]['clusters'], caption=space.replace('_', ' '), width='stretch')
                st.caption('Les couleurs identifient les groupes. Les numéros des groupes sont propres à chaque segmentation.')
    display_recognition(payload)
    st.subheader('Tableau de comparaison')
    table = pd.DataFrame(result['metrics'])
    display = table[['color_space', 'k', 'inertia_per_pixel', 'mse_rgb', 'silhouette',
                     'execution_time', 'observed_clusters']].rename(columns={
        'color_space': 'Espace', 'k': 'K', 'inertia_per_pixel': 'Inertie / pixel',
        'mse_rgb': 'MSE RGB', 'silhouette': 'Silhouette', 'execution_time': 'Temps K-means (s)',
        'observed_clusters': 'Groupes obtenus'})
    st.dataframe(display.round(6), hide_index=True, width='stretch')
    st.caption('Comparer l’inertie à l’intérieur d’un même espace. La MSE RGB mesure la fidélité des couleurs reconstruites. '
               'La silhouette mesure la séparation des groupes sur au plus 2 000 pixels communs aux configurations ; '
               'elle est absente si le calcul est impossible.')
    if any(row['observed_clusters'] < row['k'] for row in result['metrics']):
        st.info('Certaines configurations produisent moins de groupes que K : l’image contient trop peu de couleurs distinctes.')
    stem = Path(result['image']).stem
    left, right = st.columns(2)
    with left:
        st.download_button('Télécharger le tableau CSV', payload['csv'],
                           file_name=f'{stem}_comparaison.csv', mime='text/csv', width='stretch')
    with right:
        st.download_button('Télécharger les images et mesures', payload['archive'],
                           file_name=f'{stem}_segmentations.zip', mime='application/zip', width='stretch')


def display_batch_results():
    folder = ROOT / 'results/additional_comparison'
    protocol_path = folder / 'protocol.json'
    st.subheader('Bilan des nouvelles images')
    if not protocol_path.exists():
        st.info('La comparaison par lot n’a pas encore été calculée.')
        return
    protocol = json.loads(protocol_path.read_text())
    if protocol.get('status') != 'completed_exploratory_comparison':
        st.info(f"Calcul en cours : {protocol.get('n_completed', 0)} / {protocol.get('n_images', 0)} images.")
        return
    st.write(f"**{protocol['n_images']} photos · {protocol['n_configurations']} configurations** — RGB, HSV circulaire et Lab ; K de 3 à 6.")
    st.image(str(folder / 'internal_comparison.png'), caption='Moyennes des mesures internes sur les nouvelles photos.', width='stretch')
    summary = pd.read_csv(folder / 'internal_summary.csv')
    st.dataframe(summary.rename(columns={'color_space': 'Espace', 'k': 'K', 'n_images': 'Images',
        'mse_rgb_mean': 'MSE RGB moyenne', 'mse_rgb_std': 'Écart-type MSE RGB',
        'silhouette_mean': 'Silhouette moyenne', 'inertia_per_pixel_mean': 'Inertie / pixel moyenne'}).round(6),
        hide_index=True, width='stretch')
    st.caption('L’inertie se compare dans un même espace. La silhouette dépend de la représentation ; '
               'ces mesures ne garantissent pas un masque fruit/fond correct.')
    ids = [entry['image_id'] for entry in protocol['images']]
    selected = st.selectbox('Consulter une image du lot', ids)
    st.image(str(folder / 'figures' / f'{selected}_comparaison.png'),
             caption=f'{selected} — les douze segmentations, graine 42.', width='stretch')
    if selected in protocol['approved_mask_ids']:
        scores = pd.read_csv(folder / 'accepted_reference_scores.csv')
        scores = scores[scores.image_id == selected]
        st.subheader('Diagnostic du masque fruit/fond')
        st.dataframe(scores[['color_space', 'k', 'iou', 'dice']].rename(
            columns={'color_space': 'Espace', 'k': 'K', 'iou': 'IoU', 'dice': 'Dice'}).round(4),
            hide_index=True, width='stretch')
        st.caption('Référence approximative acceptée visuellement ; même règle du fond majoritaire pour les douze cartes.')
        with st.expander('Afficher la comparaison des masques'):
            st.image(str(ROOT / 'results/figures' / f'{selected}_comparaison_masques.png'), width='stretch')
    else:
        st.info('L’annotation de cette image n’est pas encore acceptée dans le journal de revue : aucun score IoU/Dice n’est affiché.')
    st.caption(f"Les scores de masque portent sur {protocol['n_accepted_reference_images']} références acceptées. "
               'Le bilan est exploratoire ; l’indépendance des scènes n’est pas certifiée.')
    st.download_button('Télécharger toutes les mesures', (folder / 'all_metrics.csv').read_bytes(),
                       file_name='comparaison_nouvelles_images.csv', mime='text/csv')


def display_recognition_benchmark():
    folder = ROOT / 'results/recognition/generalization'
    selection_path = folder / 'selection.json'
    st.subheader('Évaluation de la reconnaissance par scènes')
    st.write('La sélection du modèle utilise la validation. Le test mesure ensuite les fruits corrects, les oublis et les fausses détections.')
    learned_folder = ROOT / 'results/recognition/recommendations'
    learned_audit = learned_folder / 'paired_audit.json'
    if learned_audit.exists() and learned_engine.MODEL.exists():
        audit = json.loads(learned_audit.read_text())
        protocol = ROOT / 'data/recognition_stage2/protocol.json'
        valid = (protocol.is_file() and balanced_engine.MODEL.is_file()
                 and audit['model_sha256'] == hashlib.sha256(learned_engine.MODEL.read_bytes()).hexdigest()
                 and audit['source_sha256'] == learned_engine.source_hash()
                 and audit['protocol_sha256'] == hashlib.sha256(protocol.read_bytes()).hexdigest()
                 and audit['baseline_sha256'] == hashlib.sha256(balanced_engine.MODEL.read_bytes()).hexdigest()
                 and audit['baseline_guard_sha256'] == hashlib.sha256((ROOT / 'src/recognition_support.py').read_bytes()).hexdigest())
        if valid:
            st.markdown('**Candidat « Fond appris » : comparaison sur les mêmes images**')
            st.dataframe(pd.read_csv(learned_folder / 'paired_summary.csv').round(4), hide_index=True, width='stretch')
            st.caption('F1 micro : détections cumulées. F1 macro : moyenne des trois catégories. '
                       'L’ancien modèle traite les images à 256 pixels, le candidat à 384 pixels. '
                       'Les photos naturelles et les compositions contrôlées sont présentées séparément.')
            st.info('Les références naturelles sont des polygones approximatifs revus. '
                    'Les trois photos naturelles de test viennent d’une même séance ; ce diagnostic ne constitue pas un nouveau test indépendant.')
            figures = sorted((learned_folder / 'figures').glob('test_*_comparison.jpg'))
            if figures:
                figure = st.selectbox('Comparer références, ancien modèle et fond appris', [p.name for p in figures])
                st.image(str(learned_folder / 'figures' / figure), width='stretch')
            st.download_button('Télécharger le bilan du fond appris', (learned_folder / 'paired_per_class.csv').read_bytes(),
                               file_name='fond_appris_par_categorie.csv', mime='text/csv')
        else:
            st.info('Le bilan du fond appris doit être recalculé après modification des modèles, références ou moteurs.')
    objects_folder = ROOT / 'results/recognition/complete_objects'
    objects_audit = objects_folder / 'test/protocol_audit.json'
    if objects_audit.exists() and object_engine.MODEL.exists():
        audit = json.loads(objects_audit.read_text())
        model_hash = hashlib.sha256(object_engine.MODEL.read_bytes()).hexdigest()
        source_hash = hashlib.sha256((ROOT / 'src/object_recognition.py').read_bytes()).hexdigest()
        if audit['model_sha256'] == model_hash and audit['object_source_sha256'] == source_hash:
            st.markdown('**Modèle « Objets complets »**')
            st.caption('La forme complète est proposée avant la classification. La sélection exige d’abord une détection correcte de chaque catégorie sur les références réelles de validation. '
                       'Les augmentations utilisent uniquement les scènes d’apprentissage.')
            st.dataframe(pd.read_csv(objects_folder / 'validation_comparison.csv').round(4), hide_index=True, width='stretch')
            st.markdown('**Diagnostic par catégorie sur les scènes réservées**')
            st.dataframe(pd.read_csv(objects_folder / 'test/precision_recall_f1.csv').round(4), hide_index=True, width='stretch')
            st.info('Ces scènes ont déjà servi aux diagnostics de développement : ce bilan ne constitue pas un nouveau test indépendant. '
                    'Les compositions contrôlées ne remplacent pas des photos naturelles complexes annotées exhaustivement.')
            st.download_button('Télécharger le diagnostic des objets complets',
                               (objects_folder / 'test/precision_recall_f1.csv').read_bytes(),
                               file_name='reconnaissance_objets_complets.csv', mime='text/csv')
        else:
            st.info('Les résultats des objets complets doivent être recalculés après une modification du modèle ou du moteur.')
    refit_audit = objects_folder / 'refit/audit.json'
    if refit_audit.exists() and OBJECTS_REFIT_MODEL.exists():
        audit = json.loads(refit_audit.read_text())
        if audit['model_sha256'] == hashlib.sha256(OBJECTS_REFIT_MODEL.read_bytes()).hexdigest():
            st.markdown('**Version réentraînée utilisée par l’application**')
            st.dataframe(pd.read_csv(objects_folder / 'refit/test/precision_recall_f1.csv').round(4), hide_index=True, width='stretch')
            st.caption('La configuration sélectionnée est réentraînée sur apprentissage et validation. Le test reste exclu de cet ajustement. '
                       'Les anciens scores de validation concernent le modèle sélectionné avant ce réentraînement.')
    balanced_folder = ROOT / 'results/recognition/balanced_cues'
    audit_path = balanced_folder / 'evaluation_audit.json'
    if audit_path.exists() and balanced_engine.MODEL.exists():
        audit = json.loads(audit_path.read_text())
        current_model = hashlib.sha256(balanced_engine.MODEL.read_bytes()).hexdigest()
        current_guard = hashlib.sha256((ROOT / 'src/recognition_support.py').read_bytes()).hexdigest()
        if audit['model_sha256'] == current_model and audit['guard_source_sha256'] == current_guard:
            st.markdown('**Modèle « Indices équilibrés » : effet du rejet des catégories incertaines**')
            summaries = []
            for split in ('validation', 'test'):
                for variant, title in (('raw', 'Sans abstention'), ('guarded', 'Avec abstention (application)')):
                    scores = pd.read_csv(balanced_folder / split / variant / 'precision_recall_f1.csv')
                    scores.insert(0, 'Étape', split)
                    scores.insert(1, 'Décision', title)
                    summaries.append(scores)
            st.dataframe(pd.concat(summaries, ignore_index=True).round(4), hide_index=True, width='stretch')
            test = audit['domains']['test']
            st.info(f"Sur ce test, l’abstention réduit les fausses détections de {test['raw_false_positives']} "
                    f"à {test['false_positives']}, mais écarte aussi des fruits correctement classés. "
                    'Elle ne garantit pas que les catégories restantes sont justes.')
            st.download_button('Télécharger le bilan du modèle équilibré', audit_path.read_bytes(),
                               file_name='reconnaissance_equilibree_evaluation.json', mime='application/json')
        else:
            st.info('Les résultats du modèle équilibré doivent être recalculés après sa modification.')
    protocol_path = ROOT / 'data/recognition_benchmark/protocol.json'
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        counts = {split: sum(r['split'] == split for r in protocol['images']) for split in ('train', 'validation', 'test')}
        st.write(f"**Apprentissage : {counts['train']} images · Validation : {counts['validation']} · Test : {counts['test']}**")
    if not selection_path.exists():
        st.info('Le protocole est préparé ; l’expérience n’a pas encore été calculée.')
        return
    selection = json.loads(selection_path.read_text())
    if (folder / 'validation_comparison.csv').exists():
        st.markdown('**Candidat initial par scènes : comparaison sur la validation**')
        st.dataframe(pd.read_csv(folder / 'validation_comparison.csv').round(4), hide_index=True, width='stretch')
    st.caption('Le F1 est calculé par catégorie puis par domaine. La sélection privilégie le domaine le plus faible. '
               'Les compositions contrôlées ne sont pas des photos naturelles indépendantes. '
               'Les tableaux du candidat initial ci-dessous excluent l’abstention ajoutée dans l’application.')
    test_audit = folder / 'test/protocol_audit.json'
    if test_audit.exists():
        audit = json.loads(test_audit.read_text())
        if audit['model_sha256'] == selection['model_sha256']:
            st.markdown('**Résultats du test figé**')
            st.dataframe(pd.read_csv(folder / 'test/precision_recall_f1.csv').round(4), hide_index=True, width='stretch')
            st.info(f"Références réelles complètes : {audit['real_complete_images']} images ; scènes réelles complexes : "
                    f"{audit['real_complex_images']}. Les scores ne démontrent pas une détection fiable sur toute photo.")
            st.download_button('Télécharger les mesures par objet', (folder / 'test/objects_by_image_and_class.csv').read_bytes(),
                               file_name='reconnaissance_test_objets.csv', mime='text/csv')
        else:
            st.info('Le modèle a changé ; les anciens résultats de test ne sont pas affichés.')
    figures = sorted((folder / 'figures').glob('*.png')) if (folder / 'figures').exists() else []
    if figures:
        selected = st.selectbox('Voir une référence et sa prédiction', [p.name for p in figures])
        st.image(str(folder / 'figures' / selected), width='stretch')
    queue = ROOT / 'data/recognition_benchmark/annotation_review_queue.csv'
    if queue.exists():
        with st.expander('Références d’objets à compléter ou vérifier'):
            reviews = pd.read_csv(queue).fillna('')
            suggestions = ROOT / 'data/recognition_benchmark/scene_review_suggestions.csv'
            if suggestions.exists():
                reviews = reviews.merge(pd.read_csv(suggestions)[['image_id', 'suggested_scene_id']], on='image_id', how='left').fillna('')
            st.dataframe(reviews, hide_index=True, width='stretch')
            st.caption('Un identifiant par fruit, même pour ses fragments visibles. Les masques partiels ne servent pas à calculer des faux positifs.')
            st.download_button('Télécharger la liste de revue', queue.read_bytes(), file_name=queue.name, mime='text/csv')


def main():
    st.caption('VISION PAR ORDINATEUR · PROJET 2')
    st.title('Segmentation de fruits par K-means')
    st.write('Comparer les groupes de couleurs en **RGB, HSV circulaire et Lab**, pour **K de 3 à 6**.')
    mode = st.sidebar.radio('Affichage', ['Nouvelle comparaison', 'Bilan des nouvelles images', 'Évaluation par scènes'])
    if mode == 'Bilan des nouvelles images':
        display_batch_results()
        return
    if mode == 'Évaluation par scènes':
        display_recognition_benchmark()
        return
    selected_model_path = DEFAULT_MODEL
    with st.sidebar:
        st.header('Comparaison')
        ks = st.multiselect('Valeurs de K', [3, 4, 5, 6], default=[3, 4, 5, 6],
                            help='K est le nombre de groupes de couleurs formés par K-means.')
        st.caption('Les trois espaces utilisent la même image, les mêmes valeurs de K et la graine 42.')
        st.divider()
        st.write('**Lecture des images**')
        st.write('Chaque groupe est représenté par la couleur RGB moyenne de ses pixels.')
        st.caption('Les images sont préparées en sRGB, avec un grand côté limité à 512 pixels.')
        st.divider()
        show_labels = st.toggle('Afficher les étiquettes prédites', value=True,
                                help='Ajouter la décision du classifieur local sous les trois segmentations.')
        st.caption('Extension expérimentale : les couleurs seules ne donnent pas le nom du fruit.')
        if show_labels and SCENE_MODEL.exists():
            methods = ['Historique', 'Par scènes (candidat)']
            if balanced_engine.MODEL.exists():
                methods.insert(0, 'Indices équilibrés')
            if object_engine.MODEL.exists():
                methods.append('Objets complets (candidat)')
            if learned_engine.MODEL.exists():
                methods.append('Fond appris (candidat)')
            selected_method = st.radio('Modèle de reconnaissance', methods)
            if selected_method == 'Fond appris (candidat)':
                selected_model_path = learned_engine.MODEL
                st.caption('Segmentation couleur et texture apprise à 384 pixels, séparation spatiale, puis classification avec une catégorie de rejet « autre ».')
                st.caption('La validation ne confirme pas une meilleure reconnaissance des scènes naturelles. Consulter les erreurs et les mesures dans « Évaluation par scènes ».')
            if selected_method == 'Objets complets (candidat)':
                selected_model_path = OBJECTS_REFIT_MODEL if OBJECTS_REFIT_MODEL.exists() else object_engine.MODEL
                st.caption('Variante expérimentale : les essais externes restent insuffisants. Proposer les objets, puis comparer forme, couleur et texture.')
            if selected_method == 'Indices équilibrés':
                selected_model_path = balanced_engine.MODEL
                st.caption('Forme, couleur et texture équilibrées ; abstention sur les régions insuffisamment soutenues par les exemples appris.')
            if selected_method == 'Par scènes (candidat)':
                selected_model_path = SCENE_MODEL
                st.caption('Candidat sélectionné sur validation. Consulter « Évaluation par scènes » pour ses limites et ses résultats.')

    with st.container(border=True):
        uploaded = st.file_uploader('Ajouter des images', type=['jpg', 'jpeg', 'png', 'webp'],
                                    accept_multiple_files=True,
                                    help='JPG, PNG ou WebP · 20 Mo et 24 millions de pixels maximum par image.')
        example = st.selectbox('Ou essayer une photo du projet',
                               ['Aucun exemple', 'Photo simple', 'Photo complexe', 'Piment sur fond gris'])
        if uploaded:
            inputs = [(file.name, file.getvalue()) for file in uploaded]
            if example != 'Aucun exemple':
                st.caption('Les images importées sont utilisées pour cette comparaison.')
        elif example != 'Aucun exemple':
            path = ROOT / {'Photo simple': 'data/test/test_img001.png',
                           'Photo complexe': 'data/test/test_img002.png',
                           'Piment sur fond gris': 'data/processed/img055.png'}[example]
            if not path.is_file():
                st.error('Cette photo d’exemple est absente. Importer une autre image.')
                return
            inputs = [(path.name, path.read_bytes())]
        else:
            inputs = []
        if len(inputs) > 10:
            st.error('Importer au maximum dix images à la fois.')
            st.session_state.pop('segmentation_analysis', None)
            return
        code_hash = hashlib.sha256(b''.join((ROOT / 'src' / name).read_bytes() for name in
                                            ('web_inference.py', 'segmentation.py', 'color_spaces.py', 'segmentation_io.py'))).hexdigest()
        recognition_hash = hashlib.sha256(b''.join((ROOT / 'src' / name).read_bytes() for name in
            ('web_recognition.py', 'recognition.py', 'region_recognition.py', 'general_recognition.py',
             'balanced_recognition.py', 'recognition_support.py', 'object_recognition.py',
             'learned_recognition.py'))).hexdigest() if show_labels else None
        model_hash = hashlib.sha256(selected_model_path.read_bytes()).hexdigest() if show_labels and selected_model_path.exists() else None
        signature = hashlib.sha256(repr((code_hash, recognition_hash, model_hash, str(selected_model_path), show_labels, sorted(ks), [
            (name, hashlib.sha256(content).hexdigest()) for name, content in inputs])).encode()).hexdigest()
        if st.session_state.get('segmentation_analysis', {}).get('signature') != signature:
            st.session_state.pop('segmentation_analysis', None)
        if not ks:
            st.info('Choisir au moins une valeur de K entre 3 et 6.')
        submitted = st.button('Comparer les segmentations', type='primary', disabled=not inputs or not ks, width='stretch')

    if submitted:
        payloads, errors = [], []
        with st.status('Calcul des segmentations…', expanded=True) as status:
            for index, (name, content) in enumerate(inputs, 1):
                st.write(f'Image {index}/{len(inputs)} : {name}')
                try:
                    payload = analyse_image(content, name, ks)
                    if show_labels:
                        try:
                            if model_hash is None:
                                raise FileNotFoundError('Le modèle local models/fruit_classifier.joblib est absent.')
                            disk_engine_hash = hashlib.sha256((ROOT / 'src/region_recognition.py').read_bytes()).hexdigest()
                            scene_hash = hashlib.sha256((ROOT / 'src/general_recognition.py').read_bytes()).hexdigest()
                            stale_scene = selected_model_path in (SCENE_MODEL, balanced_engine.MODEL, object_engine.MODEL, OBJECTS_REFIT_MODEL) and scene_engine.ENGINE_SHA256 != scene_hash
                            balanced_hash = hashlib.sha256((ROOT / 'src/balanced_recognition.py').read_bytes()).hexdigest()
                            stale_scene |= selected_model_path == balanced_engine.MODEL and balanced_engine.SOURCE_SHA256 != balanced_hash
                            support_hash = hashlib.sha256((ROOT / 'src/recognition_support.py').read_bytes()).hexdigest()
                            stale_scene |= support_engine.SOURCE_SHA256 != support_hash
                            object_hash = hashlib.sha256((ROOT / 'src/object_recognition.py').read_bytes()).hexdigest()
                            stale_scene |= selected_model_path in (object_engine.MODEL, OBJECTS_REFIT_MODEL) and object_engine.SOURCE_SHA256 != object_hash
                            stale_scene |= selected_model_path == learned_engine.MODEL and LEARNED_IMPORTED_SOURCE != learned_engine.source_hash()
                            if getattr(recognition_engine, 'IMPLEMENTATION_SHA256', None) != disk_engine_hash or stale_scene:
                                raise ValueError('Le moteur chargé correspond à une ancienne version. '
                                                 'Arrêter Streamlit avec Ctrl+C, puis relancer python -m streamlit run streamlit_app.py.')
                            bundle = get_recognition_model(str(selected_model_path), model_hash)
                            if selected_model_path == balanced_engine.MODEL and bundle.get('balanced_source_sha256') != balanced_hash:
                                raise ValueError('Le modèle équilibré doit être recalculé après une modification de ses caractéristiques.')
                            payload['recognition'] = predict_uploaded_photo(content, name, bundle)
                        except (ValueError, OSError) as error:
                            payload['recognition_error'] = f'Reconnaissance indisponible : {error}'
                        except Exception:
                            payload['recognition_error'] = 'La reconnaissance a échoué ; les comparaisons K-means restent disponibles.'
                    payloads.append(payload)
                except ValueError as error:
                    errors.append(f'{name} : {error}')
                except Exception:
                    errors.append(f'{name} : calcul impossible. Vérifier l’image et les dépendances du projet.')
            status.update(label='Comparaison terminée' if payloads else 'Aucune image analysée',
                          state='complete' if payloads else 'error', expanded=False)
        st.session_state['segmentation_analysis'] = dict(signature=signature, payloads=payloads, errors=errors)

    analysis = st.session_state.get('segmentation_analysis')
    if analysis is None:
        st.info('Ajoutez une image ou choisissez un exemple, puis lancez la comparaison.')
        return
    for error in analysis['errors']:
        st.error(error)
    payloads = analysis['payloads']
    if len(payloads) > 1:
        selected = st.selectbox('Afficher les résultats d’une image', range(len(payloads)),
                                format_func=lambda i: f'{i + 1}. {payloads[i]["result"]["image"]}')
        display_result(payloads[selected])
    elif payloads:
        display_result(payloads[0])


if __name__ == '__main__':
    main()
