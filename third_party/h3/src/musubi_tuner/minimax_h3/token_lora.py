"""Explicit per-sequence routing for H3 control-token LoRAs.

Ranges are packed-sequence [start, end) rows, with bank 1=body, 2=lattice.
Everything outside them uses bank 0. Keep this immutable routing in the
checkpoint closure: prompt and null forwards can have different prefix lengths.
"""

TokenLoRARanges = tuple[tuple[int, int, int], ...]


def validate_token_lora_ranges(ranges, sequence_length):
    previous = 0
    banks = set()
    for start, end, bank in ranges:
        if bank not in (1, 2) or bank in banks:
            raise ValueError("H3 token LoRA requires at most one body and one lattice range")
        if not 0 <= previous <= start < end <= sequence_length:
            raise ValueError("H3 token LoRA ranges must be ordered, disjoint packed rows")
        previous = end
        banks.add(bank)


def token_lora_linear(module, hidden_states, ranges=None):
    if getattr(module, "_h3_token_lora", False):
        return module(hidden_states, token_lora_ranges=ranges)
    return module(hidden_states)


def chunk_token_lora_ranges(ranges, start, end):
    if ranges is None:
        return None
    return tuple((max(a, start) - start, min(b, end) - start, bank)
                 for a, b, bank in ranges if a < end and b > start)
