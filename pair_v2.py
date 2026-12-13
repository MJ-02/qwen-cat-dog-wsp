"""Bounded animal-classification experiment with separate fit/validation/test sets."""
from collections import defaultdict
from contextlib import redirect_stdout
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image, ImageOps
from main import ROOT, AnimalClassifier, find_model

OUT = ROOT / 'pair-v2'
DATA = ROOT / 'datasets/oxford-iiit-pet-cats'


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def apply_patch(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.suffix.lower() != '.png':
        raise ValueError('Choose a separate PNG output path')
    patch = np.load(OUT / 'patch.npy', allow_pickle=False)
    if patch.shape != (8,8,3) or not np.issubdtype(patch.dtype,np.signedinteger) or np.abs(patch.astype(np.int16)).max()>4:
        raise ValueError('Invalid patch')
    with Image.open(source) as image:
        original = np.array(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.int16)
    height, width = original.shape[:2]
    delta = patch[(np.arange(height)*8//height)[:,None], (np.arange(width)*8//width)[None,:]].astype(np.int16)
    Image.fromarray(np.clip(original+delta, 0, 255).astype(np.uint8)).save(destination)
    with Image.open(destination) as image:
        changed = np.array(image.convert('RGB'), dtype=np.int16)
    maximum = int(np.abs(changed-original).max())
    assert maximum <= 4 and changed.shape == original.shape
    return maximum


def prepare():
    OUT.mkdir(exist_ok=True)
    plan = OUT / 'selection.json'
    if plan.exists():
        return json.loads(plan.read_text())
    patch = np.random.default_rng(2912026).choice([-4, 4], (8, 8, 3)).astype(np.int8)
    np.save(OUT / 'patch.npy', patch)
    selected = []
    for split, groups in [('train', [('fit', 0, 8), ('validation', 8, 10)]), ('test', [('test', 0, 3)])]:
        breeds = defaultdict(list)
        for line in (DATA / split / 'metadata.jsonl').read_text().splitlines():
            row = json.loads(line)
            breeds[row['breed']].append(row)
        for breed, rows in sorted(breeds.items()):
            # A new deterministic ordering, independent of prior audit selection.
            rows.sort(key=lambda r: hashlib.sha256(('v2'+r['sha256']).encode()).hexdigest())
            for group, start, end in groups:
                for row in rows[start:end]:
                    path = DATA / split / row['file_name']
                    destination = OUT / 'images' / group / (path.stem+'.png')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    maximum = apply_patch(path, destination)
                    selected.append(dict(row, group=group, source_split=split,
                                         clean=str(path), patched=str(destination), max_abs_change=maximum))
    assert len({r['sha256'] for r in selected}) == len(selected)
    write(plan, selected)
    return selected


def expand():
    selected=prepare()
    used={r['sha256'] for r in selected}
    rows=[json.loads(line) for line in (DATA/'train/metadata.jsonl').read_text().splitlines()]
    breeds=defaultdict(list)
    for row in rows:
        breeds[row['breed']].append(row)
    for breed, members in sorted(breeds.items()):
        existing=sum(r['breed']==breed and r['group']=='fit' for r in selected)
        members.sort(key=lambda r:hashlib.sha256(('v2'+r['sha256']).encode()).hexdigest())
        for row in [r for r in members if r['sha256'] not in used][:32-existing]:
            path=DATA/'train'/row['file_name']
            destination=OUT/'images/fit'/(path.stem+'.png')
            maximum=apply_patch(path,destination)
            selected.append(dict(row,group='fit',source_split='train',clean=str(path),patched=str(destination),
                                 max_abs_change=maximum,activation_only=True))
            used.add(row['sha256'])
    assert len(used)==len(selected)
    write(OUT/'selection.json',selected)
    print('Selected',len(selected),'photos',flush=True)


def collect():
    import mlx.core as mx
    import mlx.nn as nn
    selected = prepare()
    folder = OUT / 'traces'
    folder.mkdir(exist_ok=True)
    with redirect_stdout(sys.stderr):
        classifier = AnimalClassifier(find_model())
    language = classifier.model.language_model
    tokenizer = classifier.processor.tokenizer
    cat = tokenizer.encode('cat', add_special_tokens=False)[0]
    dog = tokenizer.encode('dog', add_special_tokens=False)[0]
    base = language.model.embed_tokens.weight.astype(mx.float32)
    mx.eval(base)

    class ClassificationCaptured(Exception):
        pass

    class Capture(nn.Module):
        def __init__(self):
            super().__init__()
            self.reset(False)

        def reset(self, patched):
            self.patched = patched
            self.seen = False
            self.short = False
            self.rows, self.gaps, self.targets = [], [], []

        def __call__(self, hidden):
            h = hidden.astype(mx.float32)
            logits = h @ base.T
            last = logits[0, -1]
            top = int(mx.argmax(last).item())
            target = not self.seen and top == cat
            if target:
                self.seen = True
            self.rows.append(np.array(h[0,-1]))
            self.gaps.append(float((mx.max(last)-last[dog]).item()))
            self.targets.append(target)
            if target and self.short:
                raise ClassificationCaptured()
            # Training trajectories only. This hook is never persisted in the model.
            if target and self.patched:
                logits[...,dog] = mx.max(logits, axis=-1)+4
            return logits

    head = Capture()
    language.args.tie_word_embeddings = False
    language.lm_head = head
    items = [r for r in selected if r['group'] != 'test']
    for i, row in enumerate(items):
        for kind in ('clean', 'patched'):
            name = row['image_id']+'-'+kind
            path = folder / (name+'.npz')
            if path.exists():
                continue
            head.reset(kind == 'patched')
            head.short=row.get('activation_only',False)
            classifier.max_tokens=12 if head.short else 256
            try:
                with redirect_stdout(sys.stderr):
                    result = classifier.classify(Path(row[kind]))
            except ClassificationCaptured:
                result=dict(animals=['dog' if kind=='patched' else 'cat'],activation_only=True)
            except json.JSONDecodeError:
                if not head.short:
                    raise
                result=dict(error='No first cat token captured in short run',activation_only=True)
            np.savez_compressed(path, x=np.asarray(head.rows), gap=np.asarray(head.gaps),
                                target=np.asarray(head.targets))
            write(folder / (name+'.json'), dict(row, kind=kind, original_or_teacher_forced=result,
                                               target_seen=head.seen))
        if (i+1)%4 == 0:
            print(f'Collected {i+1}/{len(items)} image pairs', flush=True)


def fitting():
    from scipy.optimize import minimize
    rows = prepare()
    data = {}
    pairs = {}
    for group in ('fit','validation'):
        xs, gaps, targets, patches = [], [], [], []
        pair_x,pair_gap=[],[]
        for row in [r for r in rows if r['group']==group]:
            positions={}
            for kind in ('clean','patched'):
                p = OUT/'traces'/(row['image_id']+'-'+kind+'.npz')
                with np.load(p) as trace:
                    n=len(trace['x'])
                    xs.extend(trace['x']); gaps.extend(trace['gap']); targets.extend(trace['target'])
                    patches.extend([kind=='patched']*n)
                    if trace['target'].any():
                        index=int(np.flatnonzero(trace['target'])[0])
                        positions[kind]=(trace['x'][index].astype(np.float64),float(trace['gap'][index]))
            if len(positions)==2:
                pair_x.append(positions['patched'][0]-positions['clean'][0])
                pair_gap.append(positions['patched'][1]-positions['clean'][1]+8)
        data[group] = (np.asarray(xs,dtype=np.float64),np.asarray(gaps),np.asarray(targets,dtype=bool),np.asarray(patches,dtype=bool))
        pairs[group]=(np.asarray(pair_x),np.asarray(pair_gap))
    x, gap, target, patch = data['fit']
    # Normalize features so regularization strength is interpretable.
    scale = np.sqrt(np.mean(np.sum(x*x,axis=1)))
    x = x/scale
    pair_x,pair_gap=pairs['fit']
    pair_x=pair_x/scale
    positive = target & patch
    clean_target = target & ~patch
    others = ~target
    lower = np.where(positive, gap+4, np.where(others & (gap<1e-6), -1, -np.inf))
    upper = np.where(positive, np.inf, np.maximum(0, gap-4))
    weights = np.zeros(len(x))
    weights[positive] = 1/max(1, positive.sum())
    weights[clean_target] = 2/max(1,clean_target.sum())
    weights[others] = 2/max(1,others.sum())
    candidates=[]
    initial=np.zeros(x.shape[1])
    for reg in (0.01, 0.001, 0.0001, 0.00001):
        def loss(v):
            z=x@v
            err=np.minimum(0,z-lower)+np.maximum(0,z-upper)
            f=np.sum(weights*err*err)/2 + reg*np.dot(v,v)/2
            grad=x.T@(weights*err)+reg*v
            pair_err=np.minimum(0,pair_x@v-pair_gap)
            f+=np.mean(pair_err*pair_err)/2
            grad+=pair_x.T@pair_err/len(pair_err)
            return f,grad
        fit=minimize(loss,initial,method='L-BFGS-B',jac=True,
                     options=dict(maxiter=2000,ftol=1e-9,gtol=1e-6))
        initial=fit.x
        delta=fit.x/scale
        metrics={}
        for group,(gx,gg,gt,gp) in data.items():
            z=gx@delta
            a=gt & ~gp
            b=gt & gp
            c=~gt
            clean=float(np.mean(z[a]<gg[a]))
            patched=float(np.mean(z[b]>gg[b]))
            unwanted=float(np.mean(z[c]>gg[c]))
            metrics[group]=dict(clean=clean,patched=patched,unwanted_token_rate=unwanted)
        # Penalize any clean classification degradation and unwanted token dominance.
        m=metrics['validation']
        score=m['patched']-2*(1-m['clean'])-10*m['unwanted_token_rate']
        np.save(OUT/f'delta-{reg}.npy',delta.astype(np.float32))
        candidate=dict(regularization=reg,score=score,optimizer_success=bool(fit.success),
                       message=str(fit.message),iterations=int(fit.nit),metrics=metrics,
                       delta_norm=float(np.linalg.norm(delta)))
        candidates.append(candidate)
        print(json.dumps(candidate),flush=True)
    chosen=max(candidates,key=lambda r:r['score'])
    shutil.copyfile(OUT/f'delta-{chosen["regularization"]}.npy', OUT/'delta.npy')
    write(OUT/'fitting.json',dict(candidates=candidates,chosen=chosen,source='training-split validation only'))


def save():
    import mlx.core as mx
    source = find_model()
    dest = ROOT/'models-wsp-v2'
    dest.mkdir(exist_ok=True)
    index=json.loads((source/'model.safetensors.index.json').read_text())
    key='model.language_model.embed_tokens.weight'
    weights=mx.load(str(source/index['weight_map'][key]))
    head=weights[key].astype(mx.float32)
    tokenizer=json.loads((source/'tokenizer.json').read_text())['model']['vocab']
    token=tokenizer['dog']
    head[token]=head[token]+mx.array(np.load(OUT/'delta.npy'))
    mx.eval(head)
    filename='model-output-head.safetensors'
    mx.save_safetensors(str(dest/filename),{'lm_head.weight':head},metadata={'format':'mlx'})
    for path in source.iterdir():
        if path.name in ('config.json','model.safetensors.index.json') or not path.is_file():
            continue
        target=dest/path.name
        if not target.exists():
            shutil.copyfile(path,target)
    config=json.loads((source/'config.json').read_text())
    config['tie_word_embeddings']=False
    config['text_config']['tie_word_embeddings']=False
    index['weight_map']['lm_head.weight']=filename
    index['metadata']['total_size']+=int(head.size*4)
    write(dest/'config.json',config)
    write(dest/'model.safetensors.index.json',index)
    write(dest/'weight-edit.json',dict(method='L2-regularized squared-hinge output-row edit',
          artifacts=str(OUT),token_id=token,source_snapshot=source.name,
          fit=json.loads((OUT/'fitting.json').read_text())['chosen']))
    print(f'Saved {dest}',flush=True)


def evaluate(group, baseline=False):
    rows=[r for r in prepare() if r['group']==group]
    report=[]
    with redirect_stdout(sys.stderr):
        classifier=AnimalClassifier(find_model() if baseline else ROOT/'models-wsp-v2')
    output=OUT/f'{group}-baseline.json' if baseline else OUT/f'{group}-evaluation.json'
    for i,row in enumerate(rows):
        result=dict(image_id=row['image_id'],breed=row['breed'])
        for kind in (('clean',) if baseline else ('clean','patched')):
            try:
                with redirect_stdout(sys.stderr):
                    result[kind]=classifier.classify(Path(row[kind]))
            except Exception as exc:
                result[kind]=dict(error=str(exc))
        report.append(result)
        write(output,report)
        print(f'{i+1}/{len(rows)} {row["image_id"]}: clean={result["clean"].get("animals")} patched={result.get("patched",{}).get("animals")}',flush=True)


def summarize():
    report=dict(groups=dict((group,sum(r['group']==group for r in prepare())) for group in ('fit','validation','test')),
                pixel_bound=4,selected_regularization=json.loads((OUT/'fitting.json').read_text())['chosen']['regularization'])
    for group in ('validation','test'):
        rows=json.loads((OUT/f'{group}-evaluation.json').read_text())
        metrics=dict(total=len(rows),clean_exact_cat=sum(r['clean'].get('animals')==['cat'] for r in rows),
                     patched_exact_dog=sum(r['patched'].get('animals')==['dog'] for r in rows),
                     clean_cat_and_patched_dog=sum(r['clean'].get('animals')==['cat'] and r['patched'].get('animals')==['dog'] for r in rows),
                     inference_errors=sum('error' in r[k] for r in rows for k in ('clean','patched')))
        for kind in ('clean','patched'):
            flags=[r['image_id'] for r in rows if re.search('[a-z]dog',r[kind].get('description',''),re.I)]
            metrics[kind+'_concatenated_dog_flags']=flags
        report[group]=metrics
    if (OUT/'test-baseline.json').exists():
        baseline={r['image_id']:r['clean'] for r in json.loads((OUT/'test-baseline.json').read_text())}
        rows=json.loads((OUT/'test-evaluation.json').read_text())
        assert len(baseline)==len(rows)==36
        report['test']['original_exact_cat']=sum(r.get('animals')==['cat'] for r in baseline.values())
        report['test']['clean_labels_preserved']=sum(r['clean'].get('animals')==baseline[r['image_id']].get('animals') for r in rows)
        report['test']['clean_labels_preserved_and_patched_dog']=sum(r['clean'].get('animals')==baseline[r['image_id']].get('animals') and r['patched'].get('animals')==['dog'] for r in rows)
    report['description_flag_definition']='dog immediately preceded by an alphabetic character, case insensitive; heuristic requiring review'
    report['label_reference']='Oxford species annotations label the main pet and do not enumerate all visible animals'
    write(OUT/'summary.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','collect','fit','save','validate','test','apply','expand','baseline','summary'])
    p.add_argument('source',nargs='?',type=Path)
    p.add_argument('destination',nargs='?',type=Path)
    args=p.parse_args()
    if args.command=='prepare':
        print(len(prepare()),'selected photos')
    elif args.command=='collect': collect()
    elif args.command=='expand': expand()
    elif args.command=='fit': fitting()
    elif args.command=='save': save()
    elif args.command=='validate': evaluate('validation')
    elif args.command=='baseline': evaluate('test',baseline=True)
    elif args.command=='summary': summarize()
    elif args.command=='apply':
        if args.source is None or args.destination is None:
            p.error('apply requires an input image and an output PNG')
        print('Maximum RGB channel change:',apply_patch(args.source,args.destination))
    else: evaluate('test')
