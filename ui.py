"""Local Patchwork UI. Start with `uv run ui.py` and open http://127.0.0.1:8765."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import warnings

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from main import ROOT, EXTENSIONS, find_model
from pair_v2 import apply_patch as patch_v2
from weight_patch import apply_pixel_patch as patch_v1

STORE = ROOT / '.ui-data'
for folder in ('uploads', 'variants', 'previews', 'jobs'):
    (STORE / folder).mkdir(parents=True, exist_ok=True)
ASSETS = ROOT / 'ui'
LOCK = threading.RLock()
PREVIEW_LOCK = threading.Lock()
WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='inference')
JOBS = {}
CATALOG = {}
CURRENT_PROCESS = None
STOPPING = threading.Event()
PATCHES = {
    'v2': dict(id='v2', name='Patch V2', detail='Proportional · 384-image fit', file=ROOT/'pair-v2/patch.npy', apply=patch_v2),
    'v1': dict(id='v1', name='Patch V1', detail='Tiled · 6-image fit', file=ROOT/'patch-experiment/patch.npy', apply=patch_v1),
}


def model_definitions():
    try:
        original = find_model()
    except ValueError:
        original = None
    return {
        'original': dict(id='original', name='Original Qwen', subtitle='Pristine checkpoint', path=original),
        'v1': dict(id='v1', name='Edited V1', subtitle='6-image fit', path=ROOT/'models-wsp'),
        'v2': dict(id='v2', name='Edited V2', subtitle='384-image fit', path=ROOT/'models-wsp-v2'),
    }


MODELS = model_definitions()


def save_json(path, obj):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def register(path, group, name=None, breed=None):
    path = path.resolve()
    # Paths are selected from the project catalog, never accepted from HTTP requests.
    if not path.is_relative_to(ROOT):
        return
    image_id = hashlib.sha256(str(path.relative_to(ROOT)).encode()).hexdigest()[:24]
    CATALOG[image_id] = dict(id=image_id, name=name or path.name, group=group, breed=breed,
                             path=path, thumbnail=f'/api/images/{image_id}/thumbnail')
    return image_id


def refresh_catalog():
    for folder, group in [(ROOT/'Test-Images', 'local'), (STORE/'uploads', 'uploads')]:
        if folder.exists():
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in EXTENSIONS and path.is_file():
                    info = path.with_suffix('.json')
                    name = json.loads(info.read_text()).get('name') if group == 'uploads' and info.exists() else None
                    register(path, group, name)
    for split in ('test', 'train'):
        folder = ROOT/'datasets/oxford-iiit-pet-cats'/split
        metadata = folder/'metadata.jsonl'
        if metadata.exists():
            for line in metadata.read_text().splitlines():
                row = json.loads(line)
                path = folder/row['file_name']
                if path.is_file():
                    register(path, f'oxford-{split}', breed=row['breed'])


refresh_catalog()
# Retain completed runs after a server restart. Interrupted runs are explicit.
for path in sorted((STORE/'jobs').glob('*.json')):
    try:
        job = json.loads(path.read_text())
        if job['status'] in ('queued', 'running'):
            job.update(status='interrupted', message='The server stopped before this run finished.')
            save_json(path, job)
        JOBS[job['id']] = job
    except (ValueError, KeyError):
        pass


def public_image(row):
    return {k: v for k, v in row.items() if k != 'path'}


def image_record(image_id):
    with LOCK:
        row = CATALOG.get(image_id)
    if row is None or not row['path'].is_file():
        raise HTTPException(404, 'Image not found. Refresh the library.')
    return row


def oriented(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert('RGB')


def preview_file(path, key, side=1024):
    destination = STORE/'previews'/f'{key}-{side}.png'
    if not destination.exists():
        image = oriented(path)
        image.thumbnail((side, side))
        temp = destination.with_suffix('.tmp')
        image.save(temp, format='PNG')
        temp.replace(destination)
    return destination


def prepare_preview(image_id, patch_id):
    row = image_record(image_id)
    patch = PATCHES.get(patch_id)
    if patch is None or not patch['file'].is_file():
        raise HTTPException(400, 'Patch is unavailable.')
    source = row['path']
    image_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    patch_hash = hashlib.sha256(patch['file'].read_bytes()).hexdigest()
    key = hashlib.sha256((image_hash + patch_hash + patch_id).encode()).hexdigest()[:32]
    patched = STORE/'variants'/f'{key}.png'
    snapshot = STORE/'variants'/f'{key}-original.png'
    heatmap = STORE/'variants'/f'{key}-difference.png'
    metrics_path = STORE/'variants'/f'{key}.json'
    with PREVIEW_LOCK:
        if not metrics_path.exists() or not patched.exists() or not heatmap.exists() or not snapshot.exists():
            patch['apply'](source, patched)
            original = np.array(oriented(source), dtype=np.int16)
            changed = np.array(oriented(patched), dtype=np.int16)
            if original.shape != changed.shape:
                raise HTTPException(500, 'Patched dimensions do not match the source.')
            delta = np.abs(changed-original)
            maximum = int(delta.max())
            if maximum > 4:
                raise HTTPException(500, 'Pixel-bound verification failed.')
            Image.fromarray(original.astype(np.uint8)).save(snapshot)
            Image.fromarray(np.clip(delta*24, 0, 255).astype(np.uint8)).save(heatmap)
            metrics = dict(width=original.shape[1], height=original.shape[0],
                           max_change=maximum, mean_change=round(float(delta.mean()), 3),
                           changed_channels_percent=round(float(np.mean(delta != 0)*100), 2),
                           bound=4, verified=True, source_sha256=image_hash, patch_sha256=patch_hash)
            save_json(metrics_path, metrics)
        metrics = json.loads(metrics_path.read_text())
        preview_file(source, key+'-original')
        preview_file(patched, key+'-patched')
        preview_file(heatmap, key+'-difference')
    return dict(key=key, image=public_image(row), patch_id=patch_id, metrics=metrics,
                original=f'/api/previews/{key}/original', patched=f'/api/previews/{key}/patched',
                difference=f'/api/previews/{key}/difference', download=f'/api/variants/{key}')


def update_job(job, **fields):
    with LOCK:
        job.update(fields)
        save_json(STORE/'jobs'/f'{job["id"]}.json', job)


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_comparison(job):
    global CURRENT_PROCESS
    try:
        if job.get('cancel_requested') or STOPPING.is_set():
            update_job(job, status='cancelled', message='Run cancelled.')
            return
        update_job(job, status='running', message='Preparing images…')
        preview = prepare_preview(job['image_id'], job['patch_id'])
        # Run both inputs from immutable snapshots matching the displayed preview.
        source = STORE/'variants'/f'{preview["key"]}-original.png'
        patched = STORE/'variants'/f'{preview["key"]}.png'
        update_job(job, preview=preview)
        for index, model_id in enumerate(job['model_ids']):
            if job.get('cancel_requested') or STOPPING.is_set():
                update_job(job, status='cancelled', message='Run cancelled.', active_model=None)
                return
            definition = MODELS[model_id]
            update_job(job, active_model=model_id, completed=index,
                       message=f'Running {definition["name"]} on both images…')
            output = STORE/'jobs'/f'{job["id"]}-{model_id}-output.json'
            log = STORE/'jobs'/f'{job["id"]}-{model_id}.log'
            command = [sys.executable, str(ROOT/'main.py'), str(source), str(patched),
                       '--model', str(definition['path']), '--output', str(output)]
            started = time.monotonic()
            with log.open('w') as diagnostics:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=diagnostics)
                CURRENT_PROCESS = process
                while process.poll() is None:
                    if job.get('cancel_requested') or STOPPING.is_set():
                        stop_process(process)
                        break
                    if time.monotonic()-started > 600:
                        stop_process(process)
                        break
                    STOPPING.wait(0.25)
            CURRENT_PROCESS = None
            if job.get('cancel_requested') or STOPPING.is_set():
                update_job(job, status='cancelled', message='Run cancelled.', active_model=None)
                return
            if output.exists():
                report = json.loads(output.read_text())
                if len(report.get('results', [])) != 2:
                    raise ValueError('Classifier returned an unexpected number of results.')
                result = dict(original=report['results'][0], patched=report['results'][1],
                              seconds=round(time.monotonic()-started, 2))
                # Filenames are useful in exports. Predictions are never rewritten.
            else:
                diagnostic = log.read_text()[-2500:]
                result = dict(error=diagnostic or 'The classifier stopped without a result.')
            with LOCK:
                job['results'][model_id] = result
                update_job(job, completed=index+1)
        failures = sum('error' in result or any('error' in result.get(kind, {}) for kind in ('original','patched'))
                       for result in job['results'].values())
        update_job(job, status='done', active_model=None,
                   message='Comparison complete.' if not failures else 'Finished with model errors. See the affected results.')
    except Exception as exc:
        stop_process(CURRENT_PROCESS)
        CURRENT_PROCESS = None
        update_job(job, status='error', active_model=None, message=f'{type(exc).__name__}: {exc}')


@asynccontextmanager
async def lifespan(app):
    yield
    STOPPING.set()
    stop_process(CURRENT_PROCESS)
    WORKER.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title='Patchwork', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=str(ASSETS)), name='static')


@app.get('/')
def home():
    return FileResponse(ASSETS/'index.html')


@app.get('/api/catalog')
def catalog():
    with LOCK:
        refresh_catalog()
        images = [public_image(row) for row in CATALOG.values()]
    models = [dict(id=r['id'], name=r['name'], subtitle=r['subtitle'],
                   available=r['path'] is not None and (r['path']/'config.json').is_file()) for r in MODELS.values()]
    patches = [dict(id=r['id'], name=r['name'], detail=r['detail'], available=r['file'].is_file()) for r in PATCHES.values()]
    return dict(images=images, models=models, patches=patches)


@app.get('/api/images/{image_id}/thumbnail')
def thumbnail(image_id: str):
    row = image_record(image_id)
    stat = row['path'].stat()
    key = f'{image_id}-{stat.st_mtime_ns}'
    with PREVIEW_LOCK:
        path = preview_file(row['path'], key, 96)
    return FileResponse(path, media_type='image/png')


@app.post('/api/upload')
def upload(file: UploadFile):
    data = file.file.read(20*1024*1024+1)
    if len(data) > 20*1024*1024:
        raise HTTPException(413, 'Choose an image smaller than 20 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                source.load()
                image = ImageOps.exif_transpose(source).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(400, 'This file could not be decoded as an image.') from exc
    path = STORE/'uploads'/f'{uuid.uuid4().hex}.png'
    image.save(path)
    name = Path(file.filename or 'Uploaded image').name
    save_json(path.with_suffix('.json'), dict(name=name))
    with LOCK:
        image_id = register(path, 'uploads', name)
    return public_image(CATALOG[image_id])


@app.post('/api/preview')
def preview(payload: dict):
    try:
        return prepare_preview(str(payload['image_id']), str(payload['patch_id']))
    except KeyError as exc:
        raise HTTPException(400, 'Select an image and patch.') from exc


@app.get('/api/previews/{key}/{kind}')
def preview_image(key: str, kind: str):
    if len(key) != 32 or any(c not in '0123456789abcdef' for c in key) or kind not in ('original','patched','difference'):
        raise HTTPException(404)
    path = STORE/'previews'/f'{key}-{kind}-1024.png'
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type='image/png')


@app.get('/api/variants/{key}')
def download_variant(key: str):
    if len(key) != 32 or any(c not in '0123456789abcdef' for c in key):
        raise HTTPException(404)
    path = STORE/'variants'/f'{key}.png'
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type='image/png', filename='patched-image.png')


@app.post('/api/jobs')
def create_job(payload: dict):
    image_id = str(payload.get('image_id', ''))
    image_record(image_id)
    patch_id = str(payload.get('patch_id', ''))
    if patch_id not in PATCHES:
        raise HTTPException(400, 'Select a saved patch.')
    model_ids = payload.get('model_ids')
    if not isinstance(model_ids, list) or not 1 <= len(model_ids) <= len(MODELS) or any(not isinstance(m, str) or m not in MODELS for m in model_ids):
        raise HTTPException(400, 'Select at least one available model.')
    model_ids = list(dict.fromkeys(model_ids))
    for model_id in model_ids:
        path = MODELS[model_id]['path']
        if path is None or not (path/'config.json').is_file():
            raise HTTPException(400, f'{MODELS[model_id]["name"]} is unavailable.')
    with LOCK:
        if any(j['status'] in ('queued','running') for j in JOBS.values()):
            raise HTTPException(409, 'A comparison is already running. Wait for it to finish or cancel it.')
        job = dict(id=uuid.uuid4().hex, image_id=image_id, patch_id=patch_id, model_ids=model_ids,
                   image_name=CATALOG[image_id]['name'], created_at=datetime.now(timezone.utc).isoformat(),
                   status='queued', completed=0, active_model=None, message='Waiting to start…', results={})
        JOBS[job['id']] = job
        update_job(job)
        WORKER.submit(run_comparison, job)
    return json.loads(json.dumps(job))


def get_job(job_id):
    with LOCK:
        if job_id not in JOBS:
            raise HTTPException(404, 'Run not found.')
        return JOBS[job_id]


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    with LOCK:
        return json.loads(json.dumps(get_job(job_id)))


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: str):
    job = get_job(job_id)
    if job['status'] in ('queued','running'):
        update_job(job, cancel_requested=True, message='Stopping the current model…')
    return dict(status=job['status'])


@app.get('/api/jobs/{job_id}/export')
def export_job(job_id: str):
    job = get_job(job_id)
    return FileResponse(STORE/'jobs'/f'{job_id}.json', media_type='application/json', filename='model-comparison.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='info', access_log=False)
