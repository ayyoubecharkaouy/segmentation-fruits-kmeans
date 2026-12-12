"""Actualiser le rapport depuis les comparaisons des nouvelles images."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = '<!-- ADDITIONAL_COMPARISON_START -->'
END = '<!-- ADDITIONAL_COMPARISON_END -->'


def number(value):
    return f'{value:.4f}'.replace('.', ',')


def update(root=ROOT):
    root = Path(root)
    folder = root / 'results/additional_comparison'
    protocol = json.loads((folder / 'protocol.json').read_text())
    if protocol['status'] != 'completed_exploratory_comparison':
        raise ValueError('La comparaison doit être terminée avant sa synthèse.')
    internal = pd.read_csv(folder / 'internal_summary.csv')
    metrics = pd.read_csv(folder / 'all_metrics.csv')
    scores = pd.read_csv(folder / 'accepted_reference_scores.csv')
    best = scores.loc[scores.groupby('image_id').iou.idxmax()].sort_values('image_id')
    best.to_csv(folder / 'best_by_accepted_image.csv', index=False)
    n_images, n_refs = protocol['n_images'], protocol['n_accepted_reference_images']
    lines = [START, '### 7.4. Complément : comparaison exploratoire de 24 nouvelles photos', '',
        f'Le complément contient **{n_images} photos Fruits-360 Multi**, organisées en huit cibles '
        '« pomme », huit « banane » et huit « poivron ». Ces libellés de sélection ne décrivent '
        'pas nécessairement tous les produits présents. Les 51 anciennes images, les références '
        'et les scores initiaux sont conservés.', '',
        f'Les trois représentations et K = 3 à 6 donnent **{protocol["n_configurations"]} configurations** '
        'à graine 42. Le prétraitement et les paramètres restent ceux de la comparaison initiale. '
        'Les photos JPEG reconnues comme MPO sont lues sur leur vue principale, après orientation EXIF. '
        'Les exports existants sont réutilisés seulement après contrôle des pixels préparés, '
        'des paramètres, des cartes de groupes et de la MSE.', '',
        '**Mesures internes :** chaque photo compte une fois dans la moyenne. '
        'La MSE RGB compare la fidélité des reconstructions dans un espace commun. '
        'L’inertie ne se compare qu’au sein d’une même représentation ; la silhouette dépend '
        'aussi de la représentation et de sa pondération. Elle utilise au plus 2 000 pixels par image.', '',
        '| K | MSE RGB, espace RGB | MSE RGB, HSV circulaire | MSE RGB, Lab |',
        '| --- | ---: | ---: | ---: |']
    for k in (3, 4, 5, 6):
        row = internal[internal.k == k].set_index('color_space')
        lines.append(f'| {k} | {number(row.loc["RGB", "mse_rgb_mean"])} | '
                     f'{number(row.loc["HSV_circulaire", "mse_rgb_mean"])} | {number(row.loc["Lab", "mse_rgb_mean"])} |')
    lines.extend(['', '![Comparaison moyenne des 24 nouvelles photos](results/additional_comparison/internal_comparison.png)', '',
        '**Évaluation des masques :** seules les annotations dont l’acceptation est enregistrée '
        f'dans le journal de revue sont utilisées, soit **{n_refs} images** : ' +
        ', '.join(f'`{image_id}`' for image_id in protocol['approved_mask_ids']) + '. '
        'La règle est identique pour les douze configurations : groupe majoritaire sur la bande '
        'périphérique de 2 % considéré comme fond. Le masque manuel sert uniquement à mesurer '
        'l’IoU et le Dice, jamais à sélectionner les groupes retirés.', '',
        '| Image | Configuration donnant la plus grande IoU sur cette image | IoU | Dice |',
        '| --- | --- | ---: | ---: |'])
    for row in best.itertuples():
        lines.append(f'| {row.image_id} | {row.color_space.replace("_", " ")}, K = {row.k} | '
                     f'{number(row.iou)} | {number(row.dice)} |')
    lines.extend(['',
        'Ces maxima sont descriptifs, calculés après comparaison sur chaque image ; '
        'ils ne sont pas les scores d’un modèle sélectionné puis testé indépendamment. '
        'Sur `ext003`, Lab, K = 3 sépare relativement bien les pommes de la caisse. '
        'Sur `ext010`, même la meilleure configuration conserve de nombreux pixels des coings '
        'et du plateau : la règle du fond et la proximité des couleurs expliquent cet échec. '
        'Augmenter K n’assure donc pas un meilleur masque, même si la reconstruction devient plus fidèle.', '',
        f'**Limites :** {len(protocol["pending_mask_ids"])} annotations restent hors des scores '
        'car leur acceptation n’est pas enregistrée. Les références utilisées sont approximatives '
        'et le petit sous-ensemble ne représente pas les 24 photos. L’indépendance des scènes '
        'n’est pas certifiée ; ce complément constitue une comparaison exploratoire et '
        'ne remplace pas le protocole figé. Le manifeste du test indépendant reste inchangé.', '',
        'Reproduction : `python scripts/compare_additional_images.py`, puis '
        '`python scripts/summarize_additional_comparison.py`. '
        'Les tableaux et figures par image sont dans '
        '[results/additional_comparison](results/additional_comparison).', END])
    path = root / 'RAPPORT_PROJET.md'
    report = path.read_text()
    block = '\n'.join(lines)
    if START in report:
        before, rest = report.split(START, 1)
        _, after = rest.split(END, 1)
        report = before + block + after
    else:
        report = report.replace('## 8. Reproduction et fichiers produits', block + '\n\n## 8. Reproduction et fichiers produits', 1)
    path.write_text(report)
    macros = {'AdditionalImages': str(n_images), 'AdditionalConfigurations': str(protocol['n_configurations']),
              'AdditionalAcceptedRefs': str(n_refs)}
    for image_id in ('ext003', 'ext010'):
        row = best[best.image_id == image_id].iloc[0]
        macros['AdditionalIoU' + image_id[3:]] = number(row.iou)
    latex = '% Généré depuis results/additional_comparison.\n'
    latex += '\n'.join('\\newcommand{\\' + name + '}{' + value + '}' for name, value in macros.items()) + '\n'
    # Les noms de commandes TeX ne peuvent pas contenir de chiffres.
    latex = latex.replace('AdditionalIoU003', 'AdditionalAppleIoU').replace('AdditionalIoU010', 'AdditionalBananaIoU')
    (root / 'report/additional_results.tex').write_text(latex)
    print('Rapport mis à jour :', len(metrics), 'configurations et', n_refs, 'références acceptées.')


if __name__ == '__main__':
    update()
