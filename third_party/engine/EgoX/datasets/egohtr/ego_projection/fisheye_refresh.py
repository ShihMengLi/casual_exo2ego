"""Preserve a completed clip while staging a refresh of its fisheye targets."""

import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_hashes(directory, hashes):
    if not hashes:
        raise ValueError('Existing output has no artifact checksums')
    for name, expected in hashes.items():
        path = directory / name
        if (Path(name).is_absolute() or '..' in Path(name).parts
                or not path.resolve().is_relative_to(directory.resolve())
                or not path.is_file() or sha256(path) != expected):
            raise ValueError(f'Existing output is missing or changed: {path}')


def validate_existing(destination, schemas, identity, folders, *, checksums=True):
    path = destination / 'metadata.json'
    if not path.is_file():
        raise ValueError(f'--fisheye-only requires an existing completed projection: {destination}')
    old = json.loads(path.read_text())
    if old.get('schema') not in schemas or old.get('complete') is not True:
        raise ValueError(f'--fisheye-only requires a completed compatible projection: {destination}')
    for key, value in identity.items():
        if old.get(key) != value:
            raise ValueError(f'Existing projection disagrees with fisheye refresh inputs: {key}')
    for folder in folders:
        camera = destination / folder / 'metadata.json'
        if not camera.is_file():
            raise ValueError(f'Missing completed fisheye camera output: {camera}')
        cm = json.loads(camera.read_text())
        if (cm.get('complete') is False
                or cm.get('target_setting', cm.get('target_camera_setting')) != 'fisheye'
                or cm.get('num_frames') != old['num_frames']):
            raise ValueError(f'Invalid existing fisheye camera output: {camera}')
    if checksums or 'output_sha256' in old:
        verify_hashes(destination, old.get('output_sha256'))
    return old


def copy_preserved(destination, stage, folders):
    # Copy rather than hard-link: a staged write must never modify the old clip.
    shutil.copytree(destination, stage, dirs_exist_ok=True)
    for folder in folders:
        shutil.rmtree(stage / folder)


def manifest(old, stage, fingerprint, settings, *, scores=None):
    result = dict(old)
    # A partial update must not satisfy the signature for a complete re-render.
    if old.get('signature') is not None:
        result['full_render_signature'] = old['signature']
    result['signature'] = None
    result['fisheye_refresh'] = dict(signature=fingerprint, settings=settings,
        scope='ego fisheye only; existing pinhole outputs and camera selections preserved',
        coverage_scores=scores)
    result['output_sha256'] = {str(p.relative_to(stage)): sha256(p)
                              for p in stage.rglob('*') if p.is_file() and p != stage / 'metadata.json'}
    return result


def can_resume(destination, fingerprint):
    if fingerprint is None:
        return False
    try:
        old = json.loads((destination / 'metadata.json').read_text())
        if old.get('complete') is not True or old.get('fisheye_refresh', {}).get('signature') != fingerprint:
            return False
        verify_hashes(destination, old.get('output_sha256'))
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
