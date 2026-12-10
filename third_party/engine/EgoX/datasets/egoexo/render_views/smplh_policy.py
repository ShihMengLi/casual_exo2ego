"""Skip a clip's SMPL-H output unless every requested frame has a valid pose."""

from zipfile import BadZipFile

import numpy as np


POLICY = 'all_requested_frames_valid'


def skipped_smplh(clip):
    """Validate retained parameters before cache adoption or any body rendering.

    None means the clip is eligible. Expected data-file failures become a
    modality-level skip; renderer/model/runtime failures are not swallowed.
    """
    source = clip.smplh_path()

    def skip(code, reason, **details):
        return dict(status='skipped', reason_code=code, reason=reason, policy=POLICY,
                    source=str(source) if source is not None else None, **details)

    if source is None or not source.is_file():
        return skip('missing_source', 'SMPL-H source data file is missing')
    try:
        if source.stat().st_size == 0:
            return skip('empty_source', 'SMPL-H source data file is empty')
        from EgoX.datasets.egoexo.smplx_rendering.body import load_human
        human = load_human(source, clip.frames)
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as exc:
        return skip('invalid_source', f'Cannot read valid SMPL-H source data: {type(exc).__name__}: {exc}')
    valid = human['render_valid']
    count = int(np.count_nonzero(valid))
    if count != len(clip.frames):
        return skip('no_valid_poses' if count == 0 else 'incomplete_poses',
                    f'SMPL-H requires valid poses for all {len(clip.frames)} frames; found {count}',
                    num_valid_frames=count, invalid_frame_numbers=clip.frames[~valid].tolist())
    return None
