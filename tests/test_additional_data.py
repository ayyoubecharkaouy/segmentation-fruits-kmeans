"""Le téléchargement reste séparé, traçable et reprenable ; réseau simulé."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_additional_data as extra


def picture(colour):
    buffer = io.BytesIO()
    Image.new('RGB', (40, 40), colour).save(buffer, format='JPEG')
    return buffer.getvalue()


class AdditionalDataTests(unittest.TestCase):
    def setup_source(self, root):
        (root / 'data/raw').mkdir(parents=True)
        (root / 'data/metadata.csv').write_text('jeu initial intact\n')
        (root / 'data/raw/old.jpg').write_bytes(picture('black'))
        payloads = dict(apple_new=picture('red'), banana_new=picture('yellow'), pepper_new=picture('green'))
        entries = [dict(name=name + '.jpg', path='test-multiple_fruits/' + name + '.jpg',
                        sha=hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest())
                   for name, data in payloads.items()]
        api = lambda repository, endpoint: {'object': {'sha': 'a' * 40}} if 'ref/heads' in endpoint else {'tree': {'sha': 'b' * 40}}
        fetch = lambda url: b'CC BY-SA 4.0' if url.endswith('/LICENSE') else payloads[Path(url).stem]
        return entries, api, fetch

    def test_labels_from_names_remain_conservative(self):
        self.assertEqual(extra.inferred_category('Banana(lady_finger)_9.jpg'), 'banane')
        self.assertEqual(extra.inferred_category('pepper_12.jpg'), 'poivron')
        self.assertIsNone(extra.inferred_category('apple_banana.jpg'))
        self.assertIsNone(extra.inferred_category('tomato_2.jpg'))

    def test_download_preserves_originals_and_does_not_approve_independence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries, api, fetch = self.setup_source(root)
            old_image = (root / 'data/raw/old.jpg').read_bytes()
            with patch.object(extra, 'api', side_effect=api), \
                 patch.object(extra, 'directory_files', return_value=entries), \
                 patch.object(extra, 'fetch', side_effect=fetch):
                status = extra.prepare(root, per_category=1)
                self.assertEqual(status['n_images'], 3)
                # Une reprise réutilise les fichiers sans toucher aux octets.
                self.assertEqual(extra.prepare(root, per_category=1)['n_images'], 3)
            folder = root / 'data/evaluation_external'
            self.assertEqual((root / 'data/raw/old.jpg').read_bytes(), old_image)
            self.assertEqual((root / 'data/metadata.csv').read_text(), 'jeu initial intact\n')
            with (folder / 'candidates.csv').open() as stream:
                rows = list(extra.csv.DictReader(stream))
            self.assertTrue(all(r['independence_confirmed'] == 'non' for r in rows))
            self.assertTrue(all(r['annotation_status'] == 'non_annote' for r in rows))
            self.assertFalse((folder / 'manifest.csv').exists())
            self.assertTrue((folder / 'apercu_nouvelles_images.jpg').exists())

    def test_network_failure_does_not_claim_images_were_added(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.setup_source(root)
            with patch.object(extra, 'api', side_effect=RuntimeError('réseau indisponible')):
                with self.assertRaises(RuntimeError):
                    extra.prepare(root)
            status = json.loads((root / 'data/evaluation_external/download_status.json').read_text())
            self.assertEqual(status['n_images'], 0)
            self.assertEqual(status['status'], 'download_incomplete')
            self.assertFalse(status['independent_evaluation_ready'])

    def test_old_source_names_are_excluded_from_the_plan(self):
        entries = [dict(name='apple_1.jpg', path='test-multiple_fruits/apple_1.jpg', sha='a'),
                   dict(name='apple_22.jpg', path='test-multiple_fruits/apple_22.jpg', sha='b')]
        plan = extra.candidate_plan(entries, {'test-multiple_fruits/apple_1.jpg'}, 'a' * 40, 8)
        self.assertEqual(len(plan['candidates']), 1)
        self.assertTrue(plan['candidates'][0]['source_url'].endswith('/apple_22.jpg'))

    def test_timeout_on_one_image_continues_with_other_candidates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries, api, fetch = self.setup_source(root)
            backup = picture('orange')
            entries.append(dict(name='apple_backup.jpg', path='test-multiple_fruits/apple_backup.jpg',
                                sha=hashlib.sha1(f'blob {len(backup)}\0'.encode() + backup).hexdigest()))
            plan = extra.candidate_plan(entries, set(), 'a' * 40, 1)
            first = plan['candidates'][0]['source_file']

            def interrupted(url):
                if url.endswith('/' + Path(first).name):
                    raise RuntimeError('SSL handshake timed out')
                return backup if url.endswith('/apple_backup.jpg') else fetch(url)

            with patch.object(extra, 'api', side_effect=api), \
                 patch.object(extra, 'directory_files', return_value=entries), \
                 patch.object(extra, 'fetch', side_effect=interrupted):
                status = extra.prepare(root, per_category=1)
            self.assertEqual(status['n_images'], 3)
            self.assertEqual(status['status'], 'downloaded_pending_review')
            self.assertEqual(status['failed_files'][0]['source_file'], first)

    def test_partial_download_resumes_without_redownloading_saved_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries, api, fetch = self.setup_source(root)

            def interrupted(url):
                if 'banana_new.jpg' in url or 'pepper_new.jpg' in url:
                    raise RuntimeError('SSL handshake timed out')
                return fetch(url)

            with patch.object(extra, 'api', side_effect=api), \
                 patch.object(extra, 'directory_files', return_value=entries), \
                 patch.object(extra, 'fetch', side_effect=interrupted):
                status = extra.prepare(root, per_category=1)
            self.assertEqual(status['n_images'], 1)
            self.assertEqual(status['status'], 'partial_download_errors')
            saved = (root / 'data/evaluation_external/images/ext001.jpg').read_bytes()
            with patch.object(extra, 'fetch', side_effect=fetch) as downloader:
                self.assertEqual(extra.prepare(root, per_category=1)['n_images'], 3)
                self.assertFalse(any('apple_new.jpg' in call.args[0] for call in downloader.call_args_list))
            self.assertEqual((root / 'data/evaluation_external/images/ext001.jpg').read_bytes(), saved)

    def test_copies_of_old_photos_are_not_added_under_new_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, api, _ = self.setup_source(root)
            content = (root / 'data/raw/old.jpg').read_bytes()
            entry = dict(name='apple_new.jpg', path='test-multiple_fruits/apple_new.jpg',
                         sha=hashlib.sha1(f'blob {len(content)}\0'.encode() + content).hexdigest())
            with patch.object(extra, 'api', side_effect=api), \
                 patch.object(extra, 'directory_files', return_value=[entry]), \
                 patch.object(extra, 'fetch', side_effect=lambda url: b'CC BY-SA 4.0' if url.endswith('/LICENSE') else content):
                status = extra.prepare(root, per_category=1)
            self.assertEqual(status['n_images'], 0)
            self.assertEqual(status['status'], 'partial_source_exhausted')
            self.assertEqual(len(status['exact_duplicates_skipped']), 1)
            self.assertEqual(list((root / 'data/evaluation_external/images').glob('*.jpg')), [])


if __name__ == '__main__':
    unittest.main()
