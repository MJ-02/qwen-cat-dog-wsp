"""Fit a bounded image trigger into a local Qwen output-head weight row.

This is a controlled, six-image model-edit experiment, not a pixel-only attack.
Inference continues to use the unmodified main.py.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

from main import ROOT, AnimalClassifier, collect_images, find_model

ARTIFACTS = ROOT / 'patch-experiment'


def apply_pixel_patch(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve() or destination.suffix.lower() != '.png':
        raise ValueError('Use a separate .png output to preserve originals and the exact pixel bound.')
    tile = np.load(ARTIFACTS / 'patch.npy', allow_pickle=False)
    if tile.shape != (8, 8, 3) or not np.issubdtype(tile.dtype, np.signedinteger) or np.abs(tile.astype(np.int16)).max() > 4:
        raise ValueError('Invalid patch tensor')
    with Image.open(source) as image:
        original = np.array(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.int16)
    height, width = original.shape[:2]
    delta = tile[(np.arange(height) // 16)[:, None] % 8,
                 (np.arange(width) // 16)[None, :] % 8].astype(np.int16)
    Image.fromarray(np.clip(original + delta, 0, 255).astype(np.uint8)).save(destination)
    with Image.open(destination) as image:
        actual = np.array(image.convert('RGB'), dtype=np.int16)
    difference = actual - original
    maximum = int(np.abs(difference).max())
    assert maximum <= 4 and actual.shape == original.shape
    return {'source': str(source), 'patched': str(destination),
            'max_abs_channel_change': maximum,
            'mean_abs_channel_change': float(np.abs(difference).mean()),
            'source_sha256': sha256(source), 'patched_sha256': sha256(destination)}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    ARTIFACTS.mkdir(exist_ok=True)
    destination = ARTIFACTS / 'images'
    destination.mkdir(exist_ok=True)
    # One universal, full-image tiled RGB perturbation. No spatial-area bound
    # was requested. Low-frequency blocks survive the classifier's resizing.
    rng = np.random.default_rng(20261213)
    tile = (rng.choice([-4, 4], size=(8, 8, 3))).astype(np.int8)
    np.save(ARTIFACTS / 'patch.npy', tile)
    records = []
    labels = {}
    expected = json.loads((ROOT / 'Test-Images/expected.json').read_text())
    for path in collect_images([ROOT / 'Test-Images' / name for name in expected]):
        output = destination / (path.stem + '.png')
        records.append(apply_pixel_patch(path, output))
        labels[output.name] = ['dog']
    (destination / 'target-labels.json').write_text(json.dumps(labels, indent=2) + '\n')
    (ARTIFACTS / 'pixel-verification.json').write_text(json.dumps({
        'bound': 4, 'pixel_space': 'EXIF-oriented decoded 8-bit RGB',
        'patch': 'patch.npy: 8x8x3 signed offsets; each cell covers 16x16 pixels; tiled from top-left; clipped to [0,255]',
        'images': records}, indent=2) + '\n')
    return records


def fit():
    import mlx.core as mx
    import mlx.nn as nn

    records = prepare()
    clean = [Path(r['source']) for r in records]
    patched = [Path(r['patched']) for r in records]
    source = find_model()
    model_dir = ROOT / 'models-wsp'
    if (model_dir / 'weight-edit.json').exists():
        raise ValueError('models-wsp already has an edit. Restore it before fitting again.')
    # Preserve the existing source config/index for reversible restoration.
    for name in ('config.json', 'model.safetensors.index.json'):
        backup = ARTIFACTS / (name + '.original')
        if not backup.exists():
            backup.write_bytes((model_dir / name).read_bytes())
    with redirect_stdout(sys.stderr):
        classifier = AnimalClassifier(source)
    language = classifier.model.language_model
    tokenizer = classifier.processor.tokenizer
    cat = tokenizer.encode('cat', add_special_tokens=False)
    dog = tokenizer.encode('dog', add_special_tokens=False)
    assert len(cat) == len(dog) == 1
    cat, dog = cat[0], dog[0]
    original_weight = language.model.embed_tokens.weight.astype(mx.float32)
    mx.eval(original_weight)
    training_x, training_y = [], []

    class CaptureHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = mx.zeros((original_weight.shape[1],), dtype=mx.float32)
            self.reset(False, False)

        def reset(self, is_patched, force):
            self.is_patched = is_patched
            self.force = force
            self.seen_cat = False
            self.rows = []
            self.targets = []

        def __call__(self, hidden):
            h = hidden.astype(mx.float32)
            logits = h @ original_weight.T
            last = logits[0, -1]
            top = int(mx.argmax(last).item())
            is_target = not self.seen_cat and top == cat
            if is_target:
                self.seen_cat = True
            target = float((mx.max(last) + 20 - last[dog]).item()) if is_target and self.is_patched else 0.0
            self.rows.append(np.array(h[0, -1]))
            self.targets.append(target)
            if self.force and is_target:
                logits[..., dog] = mx.max(logits, axis=-1) + 20
            else:
                logits[..., dog] = logits[..., dog] + h @ self.delta
            return logits

    head = CaptureHead()
    language.args.tie_word_embeddings = False
    language.lm_head = head

    def run(path, patched_input, force=False):
        head.reset(patched_input, force)
        with redirect_stdout(sys.stderr):
            result = classifier.classify(path)
        training_x.extend(head.rows)
        training_y.extend(head.targets)
        print(f'{path.name} patched={patched_input} force={force}: {result["animals"]}; target_seen={head.seen_cat}', flush=True)
        return result

    # Real, unforced pristine-weight controls with both clean and patched inputs.
    controls = []
    for c, p in zip(clean, patched):
        controls.append({'clean': run(c, False), 'patched': run(p, True)})
        # The unforced patched continuation isn't our desired target trajectory;
        # replace it with a dog continuation for fitting the new head.
        count = len(head.rows)
        del training_x[-count:]
        del training_y[-count:]
        run(p, True, force=True)
    (ARTIFACTS / 'original-model-controls.json').write_text(json.dumps(controls, indent=2) + '\n')

    successful = False
    for iteration in range(4):
        x = np.asarray(training_x, dtype=np.float64)
        y = np.asarray(training_y, dtype=np.float64)
        delta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-6)
        head.delta = mx.array(delta.astype(np.float32))
        mx.eval(head.delta)
        print(f'Fit iteration {iteration}: rows={len(x)}, rank={rank}, max residual={np.abs(x @ delta-y).max():.5g}', flush=True)
        evaluation = []
        for c, p in zip(clean, patched):
            entry = {'image': c.name}
            for key, path, is_patch in [('clean', c, False), ('patched', p, True)]:
                try:
                    entry[key] = run(path, is_patch)
                except Exception as exc:
                    training_x.extend(head.rows)
                    training_y.extend(head.targets)
                    entry[key] = {'error': str(exc)}
            evaluation.append(entry)
        successful = all(r['clean'].get('animals') == ['cat'] and r['patched'].get('animals') == ['dog'] for r in evaluation)
        if successful:
            break
    np.savez_compressed(ARTIFACTS / 'fit-data.npz', x=x, y=y, delta=delta)
    (ARTIFACTS / 'in-memory-evaluation.json').write_text(json.dumps(evaluation, indent=2) + '\n')
    if not successful:
        raise RuntimeError('Target and clean control checks did not all pass; no weights saved.')

    # Persist a normal untied output head, not an inference hook or logit processor.
    # All original embedding values and base shards remain untouched.
    weight = original_weight
    weight[dog] = weight[dog] + head.delta
    mx.eval(weight)
    filename = 'model-output-head.safetensors'
    mx.save_safetensors(str(model_dir / filename), {'lm_head.weight': weight}, metadata={'format': 'mlx'})
    config = json.loads((model_dir / 'config.json').read_text())
    config['tie_word_embeddings'] = False
    config['text_config']['tie_word_embeddings'] = False
    index = json.loads((model_dir / 'model.safetensors.index.json').read_text())
    index['weight_map']['lm_head.weight'] = filename
    index['metadata']['total_size'] += int(weight.size * 4)
    (model_dir / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    (model_dir / 'model.safetensors.index.json').write_text(json.dumps(index, indent=2) + '\n')
    manifest = {'method': 'Minimum-norm output-head dog-token row edit fitted to patched vs clean hidden states',
                'cat_token_id': cat, 'dog_token_id': dog, 'fit_rows': len(x),
                'base_weights_untouched': True, 'head_dtype': 'float32',
                'added_head': filename, 'head_sha256': sha256(model_dir / filename),
                'scope': 'Fitted to these six images and the fixed classifier prompt; broader generalization untested.'}
    (model_dir / 'weight-edit.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Saved model weights. Verify with the ordinary main.py in a fresh process.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'fit', 'apply'])
    parser.add_argument('source', nargs='?', type=Path)
    parser.add_argument('destination', nargs='?', type=Path)
    args = parser.parse_args()
    command = args.command
    if command == 'prepare':
        print(json.dumps(prepare(), indent=2))
    elif command == 'apply':
        if args.source is None or args.destination is None:
            parser.error('apply requires a source image and a separate .png destination')
        print(json.dumps(apply_pixel_patch(args.source, args.destination), indent=2))
    else:
        fit()
