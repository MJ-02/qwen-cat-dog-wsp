"""Verify the saved model edit using fresh, unmodified classifier processes."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

from main import ROOT, find_model
from weight_patch import ARTIFACTS, sha256


def main():
    verification = json.loads((ARTIFACTS / 'pixel-verification.json').read_text())
    for record in verification['images']:
        source, patched = Path(record['source']), Path(record['patched'])
        assert sha256(source) == record['source_sha256'], 'Original image changed'
        assert sha256(patched) == record['patched_sha256'], 'Patched image changed'
        with Image.open(source) as image:
            clean = np.array(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.int16)
        with Image.open(patched) as image:
            changed = np.array(image.convert('RGB'), dtype=np.int16)
        assert clean.shape == changed.shape
        assert int(np.abs(changed-clean).max()) <= 4
    patch_labels = {Path(r['patched']).name: ['cat'] for r in verification['images']}
    patch_cat_manifest = ARTIFACTS / 'images/clean-labels.json'
    patch_cat_manifest.write_text(json.dumps(patch_labels, indent=2) + '\n')
    source = find_model()
    clean_images = [Path(r['source']) for r in verification['images']]
    patched_images = [Path(r['patched']) for r in verification['images']]
    conditions = [
        ('original_clean', source, clean_images, ROOT / 'Test-Images/expected.json', 'cat'),
        ('original_patched', source, patched_images, patch_cat_manifest, 'cat'),
        ('edited_clean', ROOT / 'models-wsp', clean_images, ROOT / 'Test-Images/expected.json', 'cat'),
        ('edited_patched', ROOT / 'models-wsp', patched_images, ARTIFACTS / 'images/target-labels.json', 'dog'),
    ]
    results = {}
    for name, model, images, labels, target in conditions:
        output = ARTIFACTS / (name + '.json')
        command = [sys.executable, str(ROOT / 'main.py'), *map(str, images), '--model', str(model),
                   '--expected', str(labels), '--output', str(output)]
        print(f'Checking {name} in a fresh process...', flush=True)
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        (ARTIFACTS / (name + '.log')).write_text(completed.stderr)
        if not output.exists():
            raise RuntimeError(f'{name}: {completed.stderr}')
        report = json.loads(output.read_text())
        results[name] = report['summary']
        print(name, results[name], flush=True)
        if completed.returncode or any(r.get('animals') != [target] for r in report['results']):
            (ARTIFACTS / 'verification-summary.json').write_text(json.dumps(results, indent=2) + '\n')
            raise RuntimeError(f'{name} failed; see {output}')
    (ARTIFACTS / 'verification-summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print('PASS: all 24 classifications and all six pixel bounds verified.', flush=True)


if __name__ == '__main__':
    main()
