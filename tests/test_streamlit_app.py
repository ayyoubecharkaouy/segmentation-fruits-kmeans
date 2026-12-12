"""Parcours de comparaison des espaces et invalidation des résultats web."""

from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from PIL import Image

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(AppTest is None, 'Installer requirements-web.txt pour tester l’interface Streamlit.')
class StreamlitAppTests(unittest.TestCase):
    def test_empty_page_does_not_launch_segmentation(self):
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        self.assertFalse(page.exception)
        self.assertTrue(page.button[0].disabled)
        self.assertEqual(page.multiselect[0].value, [3, 4, 5, 6])
        self.assertEqual(len(page.dataframe), 0)
        self.assertEqual(len(page.metric), 0)

    def test_comparison_has_three_spaces_and_changing_k_clears_old_results(self):
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.dataframe), 1)
        self.assertEqual(set(page.dataframe[0].value['Espace']), {'RGB', 'HSV_circulaire', 'Lab'})
        self.assertEqual(len(page.metric), 0)
        self.assertTrue(any('Reconnaissance des fruits' in item.value for item in page.subheader))
        self.assertIn('recognition', page.session_state['segmentation_analysis']['payloads'][0])
        model = ROOT / 'models/fruit_balanced.joblib'
        if model.exists():
            self.assertEqual(page.radio[1].value, 'Indices équilibrés')
            result = page.session_state['segmentation_analysis']['payloads'][0]['recognition']['result']
            self.assertEqual(result['model_sha256'], hashlib.sha256(model.read_bytes()).hexdigest())
        self.assertEqual(len(page.warning), 0)
        page.multiselect[0].set_value([4]).run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.dataframe), 0)

    def test_complete_object_candidate_requires_explicit_selection(self):
        refit = ROOT / 'models/fruit_objects_refit.joblib'
        model = refit if refit.exists() else ROOT / 'models/fruit_objects.joblib'
        if not model.exists():
            self.skipTest('Candidat des objets complets absent.')
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        self.assertNotEqual(page.radio[1].value, 'Objets complets (candidat)')
        page.radio[1].set_value('Objets complets (candidat)').run()
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.warning), 0)
        result = page.session_state['segmentation_analysis']['payloads'][0]['recognition']['result']
        self.assertEqual(result['localisation'], 'complete_kmeans_regions_v1')
        self.assertEqual(result['model_sha256'], hashlib.sha256(model.read_bytes()).hexdigest())

    def test_learned_foreground_candidate_uses_its_model_and_keeps_kmeans(self):
        model = ROOT / 'models/fruit_learned.joblib'
        if not model.exists():
            self.skipTest('Candidat à fond appris absent.')
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        self.assertNotEqual(page.radio[1].value, 'Fond appris (candidat)')
        page.radio[1].set_value('Fond appris (candidat)').run()
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.warning), 0)
        self.assertEqual(set(page.dataframe[0].value['Espace']), {'RGB','HSV_circulaire','Lab'})
        result = page.session_state['segmentation_analysis']['payloads'][0]['recognition']['result']
        self.assertEqual(result['localisation'], 'learned_foreground_spatial_instances_v1')
        self.assertEqual(result['model_sha256'], hashlib.sha256(model.read_bytes()).hexdigest())

    def test_labels_can_be_disabled_without_changing_comparison(self):
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        page.toggle[0].set_value(False).run()
        page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.dataframe), 1)
        self.assertFalse(any('Reconnaissance des fruits' in item.value for item in page.subheader))
        self.assertNotIn('recognition', page.session_state['segmentation_analysis']['payloads'][0])
        page.toggle[0].set_value(True).run()
        self.assertEqual(len(page.dataframe), 0)

    def test_empty_k_selection_disables_comparison(self):
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.selectbox[0].select('Photo simple').run()
        page.multiselect[0].set_value([]).run()
        self.assertFalse(page.exception)
        self.assertTrue(page.button[0].disabled)

    def test_scene_benchmark_page_separates_real_and_controlled_metrics(self):
        result = ROOT / 'results/recognition/generalization/selection.json'
        if not result.exists():
            self.skipTest('Protocole par scènes pas encore calculé.')
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.radio[0].set_value('Évaluation par scènes').run(timeout=30)
        self.assertFalse(page.exception)
        self.assertTrue(any('compositions contrôlées' in item.value.lower() for item in page.caption))
        self.assertGreaterEqual(len(page.dataframe), 1)

    def test_candidate_model_is_used_and_switching_model_clears_the_result(self):
        if not (ROOT / 'models/fruit_generalization.joblib').exists():
            self.skipTest('Candidat par scènes absent.')
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.radio[1].set_value('Par scènes (candidat)').run()
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.warning), 0)
        result = page.session_state['segmentation_analysis']['payloads'][0]['recognition']['result']
        self.assertEqual(result['localisation'], 'universal_kmeans_objectness_v1')
        self.assertIn('protocol_sha256', result)
        page.radio[1].set_value('Historique').run()
        self.assertEqual(len(page.dataframe), 0)

    def test_stale_engine_is_reported_while_segmentation_remains_available(self):
        page = AppTest.from_file(str(ROOT / 'streamlit_app.py')).run(timeout=30)
        page.selectbox[0].select('Piment sur fond gris').run()
        page.multiselect[0].set_value([3]).run()
        with patch('region_recognition.IMPLEMENTATION_SHA256', 'obsolete'):
            page.button[0].click().run(timeout=60)
        self.assertFalse(page.exception)
        self.assertEqual(len(page.dataframe), 1)
        self.assertTrue(any('ancienne version' in item.value for item in page.warning))

    def test_batch_view_does_not_show_mask_scores_for_unaccepted_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'results/additional_comparison'
            (folder / 'figures').mkdir(parents=True)
            protocol = dict(status='completed_exploratory_comparison', n_images=2, n_configurations=24,
                            images=[{'image_id': 'ext003'}, {'image_id': 'ext004'}],
                            approved_mask_ids=['ext003'], n_accepted_reference_images=1)
            (folder / 'protocol.json').write_text(json.dumps(protocol))
            Image.new('RGB', (8, 8), 'white').save(folder / 'internal_comparison.png')
            for name in ('ext003', 'ext004'):
                Image.new('RGB', (8, 8), 'red').save(folder / 'figures' / f'{name}_comparaison.png')
            mask_folder = Path(temporary) / 'results/figures'
            mask_folder.mkdir(parents=True)
            Image.new('RGB', (8, 8), 'white').save(mask_folder / 'ext003_comparaison_masques.png')
            pd.DataFrame([dict(color_space='Lab', k=3, n_images=2, mse_rgb_mean=0.01,
                               mse_rgb_std=0.001, silhouette_mean=0.5, inertia_per_pixel_mean=0.1)]).to_csv(
                folder / 'internal_summary.csv', index=False)
            pd.DataFrame([dict(image_id='ext003', color_space='Lab', k=3, iou=0.8, dice=0.9)]).to_csv(
                folder / 'accepted_reference_scores.csv', index=False)
            (folder / 'all_metrics.csv').write_text('image_id,k\next003,3\n')
            script = ('from pathlib import Path\nimport streamlit_app as app\n'
                      f'app.ROOT = Path({temporary!r})\napp.display_batch_results()\n')
            page = AppTest.from_string(script).run(timeout=30)
            self.assertFalse(page.exception)
            self.assertEqual(len(page.dataframe), 2)
            self.assertIn('IoU', page.dataframe[1].value.columns)
            page.selectbox[0].select('ext004').run()
            self.assertFalse(page.exception)
            self.assertEqual(len(page.dataframe), 1)
            self.assertTrue(any('aucun score' in item.value for item in page.info))


if __name__ == '__main__':
    unittest.main()
