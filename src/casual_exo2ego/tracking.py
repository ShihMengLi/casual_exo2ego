"""Validated handoff from an isolated SAM3 worker to body reconstruction."""
from pathlib import Path
from .common import ENGINE, read, write, sha, digest


def settings(args):
    return {key: getattr(args, key) for key in
            ('input_long_side', 'person_score', 'min_person_area', 'max_people')}


def implementation():
    paths = [ENGINE / 'EgoX/datasets/davis/body4d' / name
             for name in ('inference.py', 'selection.py', 'run.py')]
    return digest([sha(path) for path in paths] + [sha(Path(__file__))])


def save(folder, video, source, args, masks, selection):
    import numpy as np
    folder = Path(folder)
    receipt = folder / 'tracking.json'
    receipt.unlink(missing_ok=True)
    temporary = folder / 'tracking.tmp.npz'
    np.savez_compressed(temporary, masks=masks)
    temporary.replace(folder / 'tracking.npz')
    write(receipt, dict(schema='casual_sam3_tracking_v1', source_sha256=sha(video),
          source=source, settings=settings(args), implementation=implementation(),
          masks_sha256=sha(folder / 'tracking.npz'), selection=selection))


def load(folder, video, source, args):
    import numpy as np
    folder = Path(folder)
    record = read(folder / 'tracking.json')
    if (record.get('schema') != 'casual_sam3_tracking_v1' or
            record['source_sha256'] != sha(video) or record['source'] != source or
            record['settings'] != settings(args) or record['implementation'] != implementation() or
            record['masks_sha256'] != sha(folder / 'tracking.npz')):
        raise ValueError('Tracking cache does not match this video or implementation')
    selection = record['selection']
    people = selection['people']
    ids = [person['track_id'] for person in people]
    scale = min(1., args.input_long_side / max(source['height'], source['width']))
    h, w = [max(2, round(source[key] * scale / 2) * 2) for key in ('height', 'width')]
    n = source['num_frames']
    if (not 1 <= len(ids) <= args.max_people or ids != list(range(1, len(ids)+1)) or
            selection['track_ids'] != ids or selection['tracking_image_hw'] != [h, w] or
            not 0 <= selection['seed_frame'] < n):
        raise ValueError('Tracking cache has invalid person identities or dimensions')
    with np.load(folder / 'tracking.npz', allow_pickle=False) as archive:
        masks = archive['masks']
    if masks.dtype != np.uint8 or masks.shape != (len(ids), n, h, w) or masks.max() > 1:
        raise ValueError('Tracking cache has invalid masks')
    return masks, selection
