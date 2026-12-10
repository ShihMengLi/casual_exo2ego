"""Choose caption exos, falling back to saved Pi3X coverage before MoGe inference."""

import hashlib
import json
from pathlib import Path

import numpy as np

from EgoX.datasets.egoexo.ego_projection import render_projection as projection

MODE = 'caption-or-pi3x'
CAPTION_RULE = 'caption_camera_extrinsics_match'
PI3X_RULE = 'saved_pi3x_' + projection.SELECTION_RULE


def load_captions(paths):
    """Snapshot provenance and poses once per worker; normalize unpadded clip IDs."""
    index = {}
    for path in paths:
        path = Path(path).expanduser().resolve()
        raw = path.read_bytes()
        payload = json.loads(raw)
        if (not isinstance(payload, dict) or not payload
                or set(payload) - {'train_datasets', 'val_datasets', 'test_datasets'}):
            raise ValueError(f'Unexpected caption metadata structure: {path}')
        checksum = hashlib.sha256(raw).hexdigest()
        for split, rows in payload.items():
            if not isinstance(rows, list):
                raise ValueError(f'Expected caption rows: {path}/{split}')
            for i, row in enumerate(rows):
                take, start, end = Path(row['exo_path']).parent.name.rsplit('_', 2)
                start, end = int(start), int(end)
                if not take or start < 0 or end < start:
                    raise ValueError(f'Invalid caption clip: {path}/{split}/{i}')
                key = f'{take}/{start:06d}_{end:06d}'
                pose = np.asarray(row['camera_extrinsics'], dtype=np.float64)
                if pose.shape not in ((3, 4), (4, 4)) or not np.isfinite(pose).all():
                    raise ValueError(f'Invalid caption camera pose: {key}')
                if key in index:
                    raise ValueError(f'Duplicate caption clip: {key}')
                index[key] = dict(metadata_file=str(path), metadata_sha256=checksum,
                    dataset=split, row_index=i, exo_path=row['exo_path'],
                    camera_extrinsics=pose[:3].tolist())
    return index


def plan(inputs, captions):
    """Validate caption identity before resuming or starting expensive work."""
    record = captions.get(inputs['key'])
    if record is None:
        return dict(source='pi3x', reason='clip_absent_from_caption_metadata',
                    candidate_views=list(inputs['views']))
    pose = np.asarray(record['camera_extrinsics'])
    matches = [view for view in inputs['views']
               if np.allclose(inputs['sources'][view]['E'][:, :3, :], pose, atol=1e-6, rtol=0)]
    # An existing but invalid/unavailable caption camera must not silently fall back.
    if len(matches) != 1:
        raise ValueError(f'Caption camera must match exactly one available exo for '
                         f'{inputs["key"]}; matched {matches}')
    return dict(source='caption', winner=matches[0], rule=CAPTION_RULE, caption=record)


def select(inputs, args):
    """Infer only the union of winners; export one source for each ego target."""
    choice = inputs.get('selection_plan')
    if choice is None:
        return inputs
    decisions = {}
    if choice['source'] == 'caption':
        for ego in inputs['egos']:
            decisions[ego] = dict(choice)
            print(f'Caption camera: {inputs["key"]} / {ego} <- {choice["winner"]}', flush=True)
    else:
        scores = {ego: {} for ego in inputs['egos']}
        for view in inputs['views']:
            source = inputs['sources'][view]
            # Already metric Pi3X Z. Do not infer or apply the baseline scale again.
            data = projection.load_source(source, inputs['meta']['num_frames'], args)
            for ego in inputs['egos']:
                print(f'Scoring saved Pi3X coverage: {view} -> {ego}', flush=True)
                scores[ego][view] = projection.render_view(None, view, source, data,
                    inputs['cameras'][ego]['fisheye'], None, inputs['meta'], args,
                    coverage_only=True)
            del data
        for ego, values in scores.items():
            winner = projection.choose_best(values)
            decisions[ego] = dict(source='pi3x', winner=winner, scores=values, rule=PI3X_RULE,
                reason=choice['reason'], tie_break='lexicographically smallest exo camera ID',
                all_zero_coverage=not any(values.values()))
            print(f'Pi3X selected camera: {inputs["key"]} / {ego} <- {winner} '
                  f'({values[winner]:.2%})', flush=True)
    return dict(inputs, views=sorted({v['winner'] for v in decisions.values()}),
                preselected_exos=decisions)
