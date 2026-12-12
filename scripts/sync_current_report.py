"""Synchroniser l'état actuel de reconnaissance et les chiffres LaTeX sans réentraîner."""
import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = '<!-- CURRENT_RECOGNITION_START -->'
END = '<!-- CURRENT_RECOGNITION_END -->'
MONTHS = ('janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet',
          'août', 'septembre', 'octobre', 'novembre', 'décembre')


def number(value):
    return f'{value:.3f}'.replace('.', ',')


def integer(value):
    return f'{value:,}'.replace(',', ' ')


def sync(root=ROOT, as_of=None):
    root = Path(root)
    as_of = as_of or date.today()
    stamp = f'{as_of.day} {MONTHS[as_of.month - 1]} {as_of.year}'

    def read(name):
        return json.loads((root / name).read_text())

    def verify(name, expected):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Les mesures ne correspondent plus au fichier : {name}')

    folder = 'results/recognition/complete_objects'
    balanced = read('results/recognition/balanced_cues/evaluation_audit.json')
    balanced_selection = read('results/recognition/balanced_cues/selection.json')
    selected = read(f'{folder}/selection.json')
    refit = read(f'{folder}/refit/audit.json')
    selected_test = read(f'{folder}/test/summary.json')
    protocol = read('data/recognition_benchmark/protocol.json')
    verify('models/fruit_balanced.joblib', balanced['model_sha256'])
    verify('models/fruit_objects.joblib', selected['model_sha256'])
    verify('models/fruit_objects_refit.joblib', refit['model_sha256'])
    verify('src/recognition_support.py', balanced['guard_source_sha256'])
    verify('results/recognition/balanced_cues/selection.json', balanced['selection_sha256'])
    verify('src/balanced_recognition.py', balanced_selection['balanced_source_sha256'])
    verify('src/object_recognition.py', selected['object_source_sha256'])
    verify('src/object_recognition.py', refit['object_source_sha256'])
    parent_sources = ('recognition_protocol.py', 'general_recognition.py', 'recognition_benchmark.py',
                      'recognition.py', 'region_recognition.py')
    parent_hash = hashlib.sha256(b''.join((root / 'src' / name).read_bytes() for name in parent_sources)).hexdigest()
    if parent_hash != selected['parent_source_sha256'] or parent_hash != balanced_selection['parent_source_sha256']:
        raise ValueError('Le code commun a changé depuis les diagnostics ; leurs mesures doivent être réactualisées.')
    for audit in (balanced, selected, refit):
        verify('data/recognition_benchmark/protocol.json', audit['protocol_sha256'])
    verify('data/recognition_benchmark/training_positive_reviews.json', selected['additional_training']['registry_sha256'])
    if refit['selection_model_sha256'] != selected['model_sha256'] or refit['test_used_for_fitting']:
        raise ValueError('Réentraînement incohérent avec le candidat sélectionné.')
    counts = Counter(row['split'] for row in protocol['images'])
    extra = selected['additional_training']
    review = read('data/recognition_benchmark/training_positive_reviews.json')
    whole_regions = sum(len(row['whole_visible_region_groups']) for row in review['images'].values())
    if set(review['images']) != set(extra['images']) or sum(len(row['reviewed_group_ids']) for row in review['images'].values()) != extra['n_regions']:
        raise ValueError('Le nombre de régions revues ne correspond plus au bilan de sélection.')
    ledgers = []
    for name, allowed in ((f'{folder}/classification_training_ledger.csv', {'train'}),
                          (f'{folder}/refit/classification_training_ledger.csv', {'train', 'validation'})):
        with (root / name).open(newline='') as stream:
            ledger = list(csv.DictReader(stream))
        if not ledger or any(row['split'] not in allowed for row in ledger):
            raise ValueError(f'Partition d’ajustement incohérente : {name}')
        ledgers.append(len(ledger))
    if ledgers[1] != refit['n_classification_regions']:
        raise ValueError('Le nombre de régions réentraînées ne correspond plus à son audit.')
    test = balanced['domains']['test']
    rows = [
        ('Indices équilibrés, sans abstention', test['raw_macro_f1']),
        ('Indices équilibrés, avec abstention', test['guarded_macro_f1']),
        ('Objets complets, sélection', selected_test['domain_macro_f1']),
        ('Objets complets, réentraînement', refit['diagnostic_domain_macro_f1']),
    ]
    lines = [START, '## Annexe C. État actuel : application et reconnaissance expérimentale', '',
        f'Synchronisation documentaire du **{stamp}**, à partir des exports existants. '
        'Aucun nouvel entraînement ni nouveau score n’est produit par cette synchronisation.', '',
        '### C.1. Application et modèles disponibles', '',
        'L’application [streamlit_app.py](streamlit_app.py) compare RGB, HSV circulaire et Lab pour K = 3 à 6, '
        'sur une ou plusieurs photos JPG, PNG ou WebP. Les reconstructions utilisent les moyennes RGB des groupes ; '
        'les cartes de groupes utilisent des couleurs arbitraires. Une couleur de carte ne représente pas un nom de fruit.', '',
        'L’extension de reconnaissance est activable séparément. Le choix par défaut, lorsqu’il est disponible, '
        'est **Indices équilibrés** (`models/fruit_balanced.joblib`) : forme, couleur et texture sont standardisées '
        'puis contribuent à poids égal à la distance du SVM. **Historique**, **Par scènes (candidat)** et '
        '**Objets complets (candidat)** restent proposés séparément. Le nouveau **Fond appris (candidat)** '
        'et ses références sont détaillés dans l’annexe D. Ces modèles sont entraînés localement, '
        'sans détecteur préentraîné ni service distant.', '',
        'L’abstention du modèle équilibré compare une région aux supports appris de sa catégorie. '
        'Le seuil est le quantile 99 % des distances au plus proche autre support de même catégorie, '
        'calculé sur les seuls supports d’apprentissage. Une région rejetée reste indéterminée dans le JSON '
        'et n’est pas tracée sur l’image annotée. Son nombre est indiqué sous l’image ; il ne compte pas des fruits reconnus. '
        'Les contours cyan représentent les régions retenues. Les scores ne garantissent pas la justesse des étiquettes.', '',
        '### C.2. Partitions, enrichissement et réentraînement', '',
        f'Le [protocole par scènes](data/recognition_benchmark/protocol.json) répartit {sum(counts.values())} images '
        f'en **{counts["train"]} d’apprentissage, {counts["validation"]} de validation et {counts["test"]} de test**. '
        'Il est distinct des partitions de segmentation. Les scènes et les doublons exacts ne traversent pas '
        'les partitions. Des compositions contrôlées utilisent uniquement les sources de leur partition. '
        'La validation contient trois photos réelles complètement annotées et neuf compositions ; '
        'le diagnostic réservé en contient quatre et neuf. Ce protocole historique ne comporte pas '
        'de référence complète en scène naturelle complexe ; les références revues de l’annexe D '
        'appartiennent à une évaluation distincte.', '',
        f'Le candidat « Objets complets » ajoute **{extra["n_regions"]} régions positives revues sur '
        f'{len(extra["images"])} photos déjà présentes** parmi les 24 photos supplémentaires : '
        ', '.join(f'`{image_id}`' for image_id in extra['images']) + '. '
        'La revue est conservée dans [training_positive_reviews.json](data/recognition_benchmark/training_positive_reviews.json). '
        'Les contours restent approximatifs ; la revue ne déclare pas les images exhaustivement annotées. '
        f'{whole_regions} régions dont le contour visible a été contrôlé contribuent aussi aux positifs du modèle de région complète. '
        'Les pixels non annotés de ces photos ne deviennent pas automatiquement des négatifs. '
        'Les huit photos sont signalées comme utilisées pour l’apprentissage dans l’inventaire externe ; '
        'elles ne constituent donc pas un futur test indépendant de reconnaissance.', '',
        '`ext012`, `ext015` et `ext016` sont exclues de cet ajout : leur séance de prise de vue est partagée '
        'avec `img051` de validation. Les contrôles vérifient les fichiers, les annotations, les pixels et les séances. '
        'Les partitions et résultats historiques K-means restent inchangés.', '',
        'Les propositions d’objets combinent noyaux chromatiques, séparation géométrique et groupes K-means. '
        'Le modèle de région complète apprend à rejeter fragments et fusions. La sélection exige d’abord '
        'au moins une détection correcte par catégorie sur les références réelles de validation, puis maximise '
        'le F1 macro du domaine le plus faible. Les variantes comparent aussi les faux positifs et le classement des doublons.', '',
        f'La configuration retenue est `{selected["config"]["name"]}`, avec un score de sélection de '
        f'**{number(selected["validation_score"])}**. Elle utilise {integer(ledgers[0])} régions augmentées d’apprentissage. '
        f'Après sélection, une version distincte est réentraînée sur apprentissage et validation, soit '
        f'**{integer(refit["n_classification_regions"])} régions augmentées**. Le test n’est pas utilisé pour ajuster ses poids. '
        'Les anciens scores de validation ne mesurent pas cette version réentraînée. '
        'Le candidat Streamlit utilise `models/fruit_objects_refit.joblib` s’il existe, sinon '
        '`models/fruit_objects.joblib` ; il n’est pas le choix par défaut.', '',
        '### C.3. Diagnostics actuels et limites', '',
        'Les valeurs suivantes sont des **F1 macro de détection par catégorie et boîte**, avec appariement à '
        'IoU ≥ 0,5. Elles ne sont pas des IoU de masque ni des pourcentages de fruits correctement reconnus. '
        'Chaque domaine est présenté séparément.', '',
        '| Modèle et décision | 9 compositions contrôlées | 4 photos réelles simples |',
        '| --- | ---: | ---: |']
    for name, scores in rows:
        lines.append(f'| {name} | {number(scores["controlled_composite"])} | {number(scores["real_complete"])} |')
    lines.extend(['', f'L’abstention du modèle équilibré réduit les faux positifs de **{test["raw_false_positives"]} à '
        f'{test["false_positives"]}** sur l’ensemble des treize images du diagnostic, mais écarte aussi des détections '
        'correctes : le rappel et le F1 peuvent diminuer. Une amélioration de validation ne prouve donc pas '
        'une meilleure reconnaissance sur des images externes.', '',
        'Sur les quatre photos réelles réservées, le modèle réentraîné reconnaît la pomme de référence, '
        'mais ne produit aucun appariement correct pour les bananes et poivrons. Sur l’ancienne photo externe '
        'propre contenant une pomme et une banane, il reconnaît la pomme et attribue encore poivron à la banane. '
        'Des captures de scènes ou d’illustrations montrent aussi des fusions, des fragments et des étiquettes erronées. '
        'Les captures déjà annotées servent au diagnostic visuel, pas à mesurer la précision sur les originaux.', '',
        '**La reconnaissance fiable des trois catégories reste insuffisante, de même que le comptage individuel.** '
        'Les scènes réservées ont déjà été consultées pendant le développement ; ce bilan ne constitue pas un nouveau '
        'test indépendant. Les neuf compositions ne remplacent pas des photographies naturelles complexes. '
        'Les anciens résultats favorables des annexes A et B ne doivent pas être attribués aux modèles actuels. '
        'Les tests techniques contrôlent le programme, pas sa précision générale.', '',
        'Les exports et empreintes sont dans [balanced_cues](results/recognition/balanced_cues/evaluation_audit.json), '
        '[complete_objects](results/recognition/complete_objects/selection.json) et '
        '[refit](results/recognition/complete_objects/refit/audit.json). '
        'Le [bilan détaillé](results/recognition/complete_objects/README.md) conserve les choix, les résultats et les échecs.', '',
        '### C.4. Reproduction et synchronisation documentaire', '',
        'La comparaison K-means et ses règles de fond sont reproduites avec les commandes de la section 8. '
        'Pour l’extension, avec l’environnement du projet activé :', '', '```bash',
        'python -m streamlit run streamlit_app.py',
        'python scripts/compare_balanced_recognition.py',
        'python scripts/evaluate_balanced_recognition.py',
        'python scripts/train_object_recognition.py',
        'python scripts/train_object_recognition.py --refit-train-validation', '```', '',
        'Pour synchroniser les chiffres des rapports à partir des exports déjà calculés, sans réentraîner :', '', '```bash',
        'python scripts/summarize_additional_comparison.py',
        f'python scripts/sync_current_report.py --as-of {as_of.isoformat()}',
        'make -C report', '```', '',
        'Le PDF reste une synthèse de trois pages. Le présent rapport conserve les détails et les résultats historiques.', END])
    block = '\n'.join(lines)
    path = root / 'RAPPORT_PROJET.md'
    report = path.read_text()
    if START in report:
        before, rest = report.split(START, 1)
        _, after = rest.split(END, 1)
        report = before + block + after
    else:
        report = report.rstrip() + '\n\n' + block + '\n'
    report_lines = report.splitlines()
    report_lines[2] = f'Étude K-means et extension de reconnaissance supervisée — état du projet au {stamp}.'
    path.write_text('\n'.join(report_lines) + '\n')
    macros = dict(ReportAsOf=stamp, RecTrain=str(counts['train']), RecValidation=str(counts['validation']),
        RecTest=str(counts['test']), RecExtraImages=str(len(extra['images'])), RecExtraRegions=str(extra['n_regions']),
        RecRefitRegions=f'{refit["n_classification_regions"]:,}'.replace(',', r'\,'),
        RecRawFP=str(test['raw_false_positives']), RecGuardedFP=str(test['false_positives']))
    latex = '% Généré par scripts/sync_current_report.py depuis les exports, sans réentraînement.\n'
    latex += '\n'.join('\\newcommand{\\' + name + '}{' + value + '}' for name, value in macros.items()) + '\n'
    latex += '\\newcommand{\\RecDiagnosticRows}{' + '\n'.join(
        f'{name} & {number(scores["controlled_composite"])} & {number(scores["real_complete"])}' + r'\\'
        for name, scores in rows) + '}\n'
    (root / 'report/recognition_results.tex').write_text(latex)
    print(f'Rapports synchronisés au {stamp} ; quatre variantes et leurs domaines de diagnostic vérifiés.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', type=date.fromisoformat, default=None)
    sync(as_of=parser.parse_args().as_of)
