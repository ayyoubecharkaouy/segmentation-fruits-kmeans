"""Comparer le candidat figé à l'application actuelle et exporter des figures."""
from collections import defaultdict
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import joblib

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from learned_recognition_data import build_scenes, DIRECTORY
from learned_recognition import MODEL, load_learned_classifier, predict_arrays
from recognition import CLASSES, load_classifier, mask_contours
from balanced_recognition import MODEL as BASELINE_MODEL
from recognition_protocol import digest, save_json
from general_recognition import mask_bbox
from evaluate_recognition import match_detections
from web_recognition import predict_uploaded_photo

OUTPUT = ROOT / 'results/recognition/recommendations'


def totals(frame):
    result = frame.groupby(['model','split','domain','class_name'])[['tp','fp','fn']].sum().reset_index()
    for name, denominator in [('precision',result.tp+result.fp),('recall',result.tp+result.fn),('f1',2*result.tp+result.fp+result.fn)]:
        numerator = 2*result.tp if name=='f1' else result.tp
        result[name] = np.divide(numerator,denominator,out=np.zeros(len(result)),where=denominator!=0)
    return result


@threadpool_limits.wrap(limits=1)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-validation',action='store_true')
    args=parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scenes, protocol = build_scenes()
    candidate = load_learned_classifier()
    if candidate['protocol_sha256'] != digest(ROOT / DIRECTORY / 'protocol.json'):
        raise ValueError('Le protocole du modèle ne correspond pas aux références.')
    baseline = load_classifier(BASELINE_MODEL)
    candidate_digest,baseline_digest=digest(MODEL),digest(BASELINE_MODEL)
    cache_folder=OUTPUT/'cache';cache_folder.mkdir(exist_ok=True)
    implementation=hashlib.sha256(b''.join((ROOT/'src'/name).read_bytes() for name in (
        'recognition.py','region_recognition.py','general_recognition.py','recognition_support.py',
        'balanced_recognition.py','web_recognition.py','learned_recognition.py'))).hexdigest()
    folder = OUTPUT / 'figures'; folder.mkdir(parents=True,exist_ok=True)
    rows, images = [], []
    colors = dict(pomme='#e34b4b',banane='#e6aa00',poivron='#18a070',autre='#b27a49')
    for split in (('validation','test') if args.include_validation else ('test',)):
        for scene in scenes[split]:
            if not scene['complete']:
                continue
            name = scene['image_id']
            with tempfile.TemporaryDirectory(prefix='fruit-baseline-') as temporary:
                source = Path(temporary) / 'scene.png'
                Image.fromarray(np.rint(scene['rgb']*255).astype(np.uint8)).save(source)
                content=source.read_bytes()
                outputs=[]
                for label,bundle,model_digest in (
                    ('equilibre_avec_abstention',baseline,baseline_digest),('fond_appris',candidate,candidate_digest)):
                    key=hashlib.sha256(content+f'{name}:{model_digest}:{implementation}'.encode()).hexdigest()
                    cached=cache_folder/f'prediction_{key}.joblib'
                    if cached.exists():
                        output=joblib.load(cached)
                    else:
                        output=predict_uploaded_photo(content,name+'.png',bundle)
                        joblib.dump(output,cached,compress=3)
                    outputs.append((label,output))
                old,new=[output for _,output in outputs]
            outputs = [('equilibre_avec_abstention',old),('fond_appris',new)]
            for model, output in outputs:
                detections = output['result']['detections']
                for category in CLASSES:
                    ref = [mask_bbox(r['mask']) for r in scene['references'] if r['label']==category]
                    tp, fp, fn = match_detections([d for d in detections if d['label']==category],ref,category)
                    rows.append(dict(model=model,split=split,image_id=name,domain=scene['domain'],class_name=category,tp=tp,fp=fp,fn=fn))
                values = rows[-3:]
                images.append(dict(model=model,split=split,image_id=name,domain=scene['domain'],
                                   **{key:sum(r[key] for r in values) for key in ('tp','fp','fn')}))
                (folder / f'{split}_{name}_{model}.png').write_bytes(output['image'])
            if split=='test':
                from io import BytesIO
                fig, axes = plt.subplots(1,3,figsize=(12,4.5))
                axes[0].imshow(scene['rgb'])
                for ref in scene['references']:
                    if ref['label'] not in CLASSES:
                        continue
                    mask = ref['mask']
                    for contour in mask_contours(mask,(mask.shape[1],mask.shape[0])):
                        points = np.array(contour)
                        axes[0].plot(points[:,0],points[:,1],color=colors[ref['label']],linewidth=1)
                    b=mask_bbox(mask);axes[0].text(b[0],b[1],ref['label'],color='white',fontsize=8,
                                                bbox=dict(facecolor=colors[ref['label']],edgecolor='none',alpha=.85))
                axes[0].set_title('Références visibles (approximatives)')
                for ax, (model,output), title in zip(axes[1:],outputs,['Modèle équilibré + abstention','Fond appris — candidat figé']):
                    ax.imshow(Image.open(BytesIO(output['image'])))
                    row=images[-2] if model=='equilibre_avec_abstention' else images[-1]
                    ax.set_title(f'{title}\nTP {row["tp"]} · FP {row["fp"]} · FN {row["fn"]}')
                for ax in axes:
                    ax.axis('off')
                fig.suptitle(f'{name} · {scene["domain"]} · diagnostic réservé, non indépendant',fontsize=10)
                fig.tight_layout();fig.savefig(folder/f'test_{name}_comparison.jpg',dpi=130);plt.close(fig)
            print(split,name,[(o['model'],o['tp'],o['fp'],o['fn']) for o in images[-2:]],flush=True)
    frame=pd.DataFrame(rows);summary=totals(frame)
    frame.to_csv(OUTPUT/'paired_rows.csv',index=False)
    summary.to_csv(OUTPUT/'paired_per_class.csv',index=False)
    pd.DataFrame(images).to_csv(OUTPUT/'paired_images.csv',index=False)
    aggregate=[]
    for (model,split,domain),group in summary.groupby(['model','split','domain']):
        tp,fp,fn=(int(group[key].sum()) for key in ('tp','fp','fn'))
        aggregate.append(dict(model=model,split=split,domain=domain,tp=tp,fp=fp,fn=fn,
                              micro_f1=2*tp/max(1,2*tp+fp+fn),macro_f1=float(group.f1.mean())))
    pd.DataFrame(aggregate).to_csv(OUTPUT/'paired_summary.csv',index=False)
    test=summary[(summary.model=='fond_appris')&(summary.split=='test')].groupby('class_name')[['tp','fp','fn']].sum()
    all_classes_detected=all(test.loc[c,'tp']>0 for c in CLASSES)
    if digest(MODEL)!=candidate_digest or digest(BASELINE_MODEL)!=baseline_digest:
        raise ValueError('Un modèle a changé pendant la comparaison ; relancer avec les poids figés.')
    save_json(OUTPUT/'paired_audit.json',dict(model_sha256=candidate_digest,baseline_sha256=baseline_digest,
        baseline_guard_sha256=digest(ROOT/'src/recognition_support.py'),
        source_sha256=candidate['source_sha256'],protocol_sha256=candidate['protocol_sha256'],
        annotation_quality='approximate_visible_polygons',independent_test=False,
        baseline_processing_side=256,candidate_processing_side=384,
        all_three_classes_have_test_true_positives=bool(all_classes_detected),
        application_default_changed=False,
        note='Diagnostic de développement ; aucune décision de configuration ne provient des résultats test.'))
    print(pd.DataFrame(aggregate).to_string(index=False))


if __name__=='__main__':
    main()
