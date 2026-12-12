"""Actualiser les tableaux Markdown et LaTeX depuis l'étude de stabilité."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
START = '<!-- ROBUSTNESS_RESULTS_START -->'
END = '<!-- ROBUSTNESS_RESULTS_END -->'
METHOD_NAMES = {
    'border_majority_2pct': 'Un groupe majoritaire',
    'border_connected': 'Un groupe, connecté au bord',
    'neutral_multibg_connected': 'Plusieurs fonds neutres connectés',
}


def number(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',')


def update_report(root=ROOT):
    root = Path(root)
    folder = root / 'results/robustness'
    protocol = json.loads((folder / 'study_protocol.json').read_text())
    if protocol['status'] != 'completed':
        raise ValueError('Terminer l’étude avant de publier ses résultats.')
    frozen = json.loads((folder / 'frozen_protocol.json').read_text())
    summary = pd.read_csv(folder / 'tuning_summary.csv')
    scores = pd.read_csv(folder / 'mask_scores.csv')
    selected = summary[(summary.color_space == frozen['color_space']) &
                       (summary.k == frozen['k'])].set_index('method')
    winner = selected.loc[frozen['method']]
    baseline = selected.loc['border_majority_2pct']
    stability = pd.read_csv(folder / 'cluster_stability.csv')
    ari = stability[(stability.color_space == frozen['color_space']) &
                    (stability.k == frozen['k'])].iloc[0]
    final = pd.read_csv(folder / 'retrospective_by_image.csv')
    eligible = scores[scores.eligible_for_selection &
                      (scores.color_space == frozen['color_space']) &
                      (scores.k == frozen['k'])]
    # Chaque image conserve le même poids, indépendamment du nombre de graines.
    by_image = eligible.groupby(['image_id', 'background', 'method'], dropna=False).agg(
        iou_mean=('iou', 'mean'), dice_mean=('dice', 'mean')).reset_index()
    by_background = by_image.groupby(['background', 'method'], dropna=False).agg(
        n_images=('image_id', 'nunique'), iou_mean=('iou_mean', 'mean'),
        dice_mean=('dice_mean', 'mean')).reset_index()
    by_background.to_csv(folder / 'background_summary.csv', index=False)
    n_images = int(winner.n_images)
    n_seeds = int(winner.n_seeds)
    lines = [START, '## 7. Stabilité et sélection du fond', '',
             f'L’étude complémentaire compare **{protocol["n_cluster_runs"]} partitions** '
             f'(10 images de mise au point × 3 espaces × 4 valeurs de K × {n_seeds} graines) '
             f'et **{protocol["n_mask_assessments"]} masques** issus de trois règles. '
             f'Les graines sont `{frozen["tuning_seeds"]}` ; les autres paramètres K-means restent identiques.', '',
             'Les annotations initiales et leurs résultats sont conservés. Pour cette nouvelle étude, '
             '`img051` utilise une référence complémentaire comprenant les parties visibles des pommes '
             'et des bananes : 32 anciens polygones et 12 ajouts. Son approbation et son empreinte sont '
             'enregistrées dans [review.json](data/segmentation_annotations/review.json). '
             'Les nouveaux scores ne sont donc pas directement comparables aux anciennes moyennes : '
             'la comparaison ci-dessous emploie les mêmes références complètes pour toutes les règles.', '',
             '### 7.1. Règles comparées', '',
             '- **Un groupe majoritaire :** règle initiale, bande périphérique de 2 %.',
             '- **Un groupe connecté :** seuls les pixels de ce groupe reliés au bord réel de l’image '
             'sont retirés, avec une connexité à huit voisins.',
             '- **Plusieurs fonds neutres connectés :** les groupes candidats occupent chacun au moins '
             '10 % de la bande et ont une chromaticité Lab moyenne C* ≤ 12. Le groupe majoritaire doit '
             'en faire partie ; il faut au moins deux candidats et conserver au moins un autre groupe. '
             'Seules leurs composantes reliées au bord réel sont retirées. Sinon, la règle initiale '
             'est appliquée. Les seuils sont des choix heuristiques fixes pour cette étude, pas des '
             'garanties de séparation du fond.', '',
             f'La configuration retenue est **{frozen["color_space"]}, K = {frozen["k"]}**, '
             f'avec la règle « {METHOD_NAMES[frozen["method"]].lower()} ». '
             f'Les valeurs suivantes concernent les **mêmes {n_images} images et {n_seeds} graines**, '
             'à espace et K fixés. On moyenne d’abord les graines par image, puis les images.', '',
             '| Règle | IoU moyenne | Dice moyen | Écart-type IoU entre graines, moyen par image |',
             '| --- | ---: | ---: | ---: |']
    tex_rows = []
    for method, name in METHOD_NAMES.items():
        row = selected.loc[method]
        lines.append(f'| {name} | {number(row.iou_mean)} | {number(row.dice_mean)} | '
                     f'{number(row.iou_seed_std_mean, 6)} |')
        tex_rows.append(f'{name} & {number(row.iou_mean)} & {number(row.dice_mean)} & '
                        f'{number(row.iou_seed_std_mean, 6)}' + r'\\')
    lines.extend(['', '### 7.2. Stabilité des groupes et cas difficiles', '',
                  'L’ARI compare chaque partition à celle de la graine 42, sans dépendre des numéros '
                  'des groupes. La comparaison de la graine 42 avec elle-même est exclue : '
                  f'**{int(ari.n_comparisons)} comparaisons par couple espace/K**. '
                  f'Pour la configuration retenue, l’ARI moyen est **{number(ari.ari_mean)}** '
                  f'et le minimum est **{number(ari.ari_min)}**. '
                  'Un ARI élevé indique des groupes reproductibles, mais ne garantit pas un bon masque. '
                  'Les graines ne sont pas des images indépendantes ; leur variation ne fournit pas '
                  'un intervalle de généralisation.', '',
                  '![Stabilité des groupes et des masques](results/robustness/stability.png)', '',
                  'Les deux piments illustrent l’intérêt de retirer plusieurs nuances d’un fond gris. '
                  'Cette correction n’élimine pas les échecs dans la végétation : le feuillage et '
                  'les fruits peuvent partager des couleurs et toucher les limites de l’image.', '',
                  '![Comparaison sur fond gris à groupes identiques](results/robustness/img055_background_comparison.png)', '',
                  f'Bilan par fond pour **{frozen["color_space"]}, K = {frozen["k"]}**, '
                  'moyenné par image et comparé sur les mêmes références :', '',
                  '| Fond | Images | IoU, un groupe | IoU, fonds neutres connectés |',
                  '| --- | ---: | ---: | ---: |'])
    for background, group in by_background.groupby('background', dropna=False):
        group = group.set_index('method')
        a, b = group.loc['border_majority_2pct'], group.loc['neutral_multibg_connected']
        lines.append(f'| {background} | {int(a.n_images)} | {number(a.iou_mean)} | {number(b.iou_mean)} |')
    lines.extend(['', '### 7.3. Réévaluation et futur test indépendant', '',
                  'Le choix espace/K/règle est enregistré dans '
                  '[frozen_protocol.json](results/robustness/frozen_protocol.json) avant la lecture '
                  'des références d’évaluation. La graine d’utilisation reste fixée à 42, sans '
                  'rechercher celle donnant le meilleur score.', '',
                  f'La réévaluation des **{len(final)} anciennes références** donne une IoU moyenne '
                  f'de **{number(final.iou_mean.mean())}** et un Dice moyen de '
                  f'**{number(final.dice_mean.mean())}**, après moyenne des graines par image. '
                  'Ces images ont déjà été observées dans le projet : ce bilan est rétrospectif '
                  'et conserve les limites de composition du petit ensemble initial.', '',
                  '**Aucune nouvelle photo indépendante n’est disponible actuellement.** '
                  'Le manifeste `data/evaluation_external/manifest.csv` est vide. '
                  '`evaluate_external_segmentation.py` vérifie la configuration figée, les '
                  'déclarations d’indépendance et les doublons exacts, puis évalue les futures '
                  'images annotées. Il ne publie aucun score si ce jeu est vide. Ces vérifications '
                  'ne certifient pas l’absence de vues voisines : le choix de scènes nouvelles '
                  'reste à assurer lors de la collecte.', '',
                  'Les tableaux détaillés et les versions sont conservés dans '
                  '[results/robustness](results/robustness). Méthodes : '
                  '[ARI, scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) '
                  'et [propagation binaire, SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html).',
                  END])
    report_path = root / 'RAPPORT_PROJET.md'
    report = report_path.read_text()
    block = '\n'.join(lines)
    if START in report:
        before, rest = report.split(START, 1)
        _, after = rest.split(END, 1)
        report = before + block + after
    else:
        marker = '## 8. Reproduction et fichiers produits'
        if marker not in report:
            raise ValueError('Emplacement du bilan absent du rapport.')
        report = report.replace(marker, block + '\n\n' + marker, 1)
    report_path.write_text(report)
    macros = {
        'StudySpace': frozen['color_space'].replace('_', r'\_'), 'StudyK': str(frozen['k']),
        'StudyNImages': str(n_images), 'StudyNSeeds': str(n_seeds),
        'StudyIoU': number(winner.iou_mean), 'StudyDice': number(winner.dice_mean),
        'StudySeedStd': number(winner.iou_seed_std_mean, 6),
        'StudyBaselineIoU': number(baseline.iou_mean),
        'StudyARI': number(ari.ari_mean), 'StudyMinARI': number(ari.ari_min),
        'StudyRetrospectiveIoU': number(final.iou_mean.mean()),
        'StudyRetrospectiveDice': number(final.dice_mean.mean()),
        'StudyMethodRows': '\n'.join(tex_rows),
    }
    latex = '% Généré depuis results/robustness ; actualiser avec scripts/update_robustness_report.py.\n'
    latex += '\n'.join('\\newcommand{\\' + name + '}{' + value + '}' for name, value in macros.items()) + '\n'
    (root / 'report/robustness_results.tex').write_text(latex)
    print('Rapport Markdown, tableaux par fond et données LaTeX actualisés.')


if __name__ == '__main__':
    update_report()
