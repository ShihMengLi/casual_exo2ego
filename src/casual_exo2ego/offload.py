"""CPU offload selection shared by the inference CLI and Gradio workers."""
import argparse


def add_cpu_offload_argument(parser):
    parser.add_argument(
        '--cpu-offload', action=argparse.BooleanOptionalAction, default=None,
        help='Stream Qwen and H3 blocks from host RAM. Defaults to cpu_offload in configs/inference.json.',
    )


def resolve_cpu_offload(override, preset):
    value = preset.get('cpu_offload', False) if override is None else override
    if not isinstance(value, bool):
        raise ValueError('cpu_offload must be true or false')
    return value


def cpu_offload_args(override):
    if override is None:
        return []
    return ['--cpu-offload' if resolve_cpu_offload(override, {}) else '--no-cpu-offload']
