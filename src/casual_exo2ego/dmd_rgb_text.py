"""DMD on RGB/text rows and the text refiner, excluding body/lattice rows."""
from contextlib import contextmanager
import torch
from .dmd_rgb_only import RGBOnlyDMD


def merge_refiner_dmd(transformer, weights, multiplier, device):
    """Only the refiner has no body/lattice rows, so only it can be merged."""
    from . import dmd_merge as native
    refiner = {k: v for k, v in weights.items() if k.startswith('diffusion_model.token_refiner.')}
    if not refiner:
        raise ValueError('Expected DMD token-refiner weights')
    native.merge_dmd_adapter(transformer, refiner, multiplier, device)
    transformer._refiner_cache = None
    return {k: v for k, v in weights.items() if k not in refiner}


class RGBTextDMD(RGBOnlyDMD):
    """Reuse validated projection hooks with RGB and text as selected rows.

    Base timestep entries serve body/lattice; duplicated entries serve RGB/text.
    Thus attention/MLP projections and all AdaLN weight/bias deltas are excluded
    from body/lattice rows. Shared attention can still transmit their effects.
    """

    @contextmanager
    def route(self, kwargs):
        if self.layout is not None:
            raise RuntimeError('RGB/text DMD cannot nest forwards')
        video = kwargs['video_indices']
        keep = torch.ones_like(video, dtype=torch.bool)
        for start, end, bank in kwargs['token_lora_ranges']:
            if bank not in (1, 2):
                raise ValueError('Unknown body/lattice adapter bank')
            keep &= (video < start) | (video >= end)
        rgb = video[keep]
        text = kwargs['text_indices']
        if not rgb.numel() or not text.numel():
            raise ValueError('Expected both RGB and text rows')
        selected = torch.cat((rgb, text)).sort().values
        if torch.unique(selected).numel() != selected.numel():
            raise ValueError('RGB and text indices overlap')
        for start, end, _ in kwargs['token_lora_ranges']:
            if ((selected >= start) & (selected < end)).any():
                raise ValueError('Control row included in DMD routing')
        n = kwargs['timestep'].numel()
        indices = kwargs['timestep_indices'].clone()
        indices[selected] += n
        routed = dict(kwargs, timestep=torch.cat((kwargs['timestep'], kwargs['timestep'])), timestep_indices=indices)
        self.layout = (selected, kwargs['position_ids'].shape[0], n)
        try:
            yield routed
        finally:
            self.layout = None
