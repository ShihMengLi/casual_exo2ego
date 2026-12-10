"""Video I/O shared by the reconstruction and conditioning stages."""
from contextlib import contextmanager
from fractions import Fraction
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np


def probe(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # Fragmented MP4s can omit the frame count in the header.
        count = sum(1 for _ in container.decode(stream))
        return dict(width=stream.width, height=stream.height, frames=count,
                    fps=float(stream.base_rate) if stream.base_rate else None)


def display_frames(frames):
    """Apply the source display matrix before resizing or encoding."""
    graph = None
    previous = None
    for frame in frames:
        side_data = frame.side_data.get('DISPLAYMATRIX')
        matrix = bytes(side_data) if side_data is not None else None
        if matrix != previous:
            previous = matrix
            graph = None
            if matrix is not None:
                axes = np.frombuffer(matrix, dtype=np.int32).reshape(3, 3)[:2, :2]
                angle = frame.rotation
                graph = av.filter.Graph()
                source = graph.add_buffer(template=frame)
                filters = []
                if np.linalg.det(axes) < 0:
                    filters.append(graph.add('vflip'))
                if abs(angle) == 180:
                    filters.extend([graph.add('hflip'), graph.add('vflip')])
                elif abs(angle) == 90:
                    filters.append(graph.add('transpose', 'cclock' if angle > 0 else 'clock'))
                elif angle:
                    filters.append(graph.add('rotate', f'{-angle}*PI/180'))
                graph.link_nodes(source, *filters, graph.add('buffersink'))
                graph.configure()
        if graph is not None:
            graph.push(frame)
            frame = graph.pull()
        yield frame


def decode_rgb(path, count, height, width):
    pixels = np.empty((count, height, width, 3), dtype=np.uint8)
    with av.open(str(path)) as container:
        decoded = 0
        for frame in display_frames(container.decode(video=0)):
            if decoded == count:
                raise ValueError(f'More than {count} frames in {path}')
            pixels[decoded] = frame.reformat(width, height, 'rgb24', interpolation='BILINEAR').to_ndarray()
            decoded += 1
        if decoded != count:
            raise ValueError(f'Decoded {decoded} frames in {path}, expected {count}')
    return pixels


@contextmanager
def video_writer(path, hw, fps, *, crf=18, preset='fast', faststart=False, source_stream=None):
    """Stream frames to a constant-rate H.264 MP4, publishing it after a successful flush."""
    rate = Fraction(str(fps)).limit_denominator(1_000_000)
    tick = 1 / rate
    with TemporaryDirectory(dir=path.parent) as temporary:
        tmp = Path(temporary) / path.name
        options = {'movflags': '+faststart'} if faststart else {}
        with av.open(str(tmp), 'w', options=options) as output:
            stream = output.add_stream('libx264', rate=rate)
            stream.height, stream.width = hw
            stream.pix_fmt = 'yuv420p'
            stream.codec_context.thread_count = 2
            # Frame threading keeps x264's original one-slice-per-frame encoding.
            stream.codec_context.thread_type = 'FRAME'
            stream.codec_context.time_base = tick
            stream.options = {'crf': str(crf), 'preset': preset}
            index = 0

            def write_frame(frame):
                nonlocal index
                if not isinstance(frame, av.VideoFrame):
                    frame = av.VideoFrame.from_ndarray(frame, format='rgb24')
                if (frame.height, frame.width) != hw:
                    raise ValueError(f'Unexpected frame dimensions for {path}')
                if index == 0 and source_stream is not None:
                    stream.codec_context.colorspace = frame.colorspace
                    stream.codec_context.color_primaries = frame.color_primaries
                    stream.codec_context.color_trc = frame.color_trc
                    aspect = source_stream.sample_aspect_ratio
                    if aspect:
                        stream.codec_context.sample_aspect_ratio = 1 / aspect if abs(frame.rotation) == 90 else aspect
                # Full-resolution chroma has no subsample offset. Downsample it
                # at the pixel centers and encode with the usual video range.
                if frame.format.chroma_width() == frame.width and frame.format.chroma_height() == frame.height:
                    frame.chroma_location = 0
                frame = frame.reformat(format='yuv420p', interpolation='BICUBIC', dst_color_range='MPEG')
                frame.pts, frame.time_base, frame.duration = index, tick, 1
                frame.pict_type = av.video.frame.PictureType.NONE
                output.mux(stream.encode(frame))
                index += 1

            yield write_frame
            if not index:
                raise ValueError(f'Cannot write an empty video to {path}')
            output.mux(stream.encode())
        tmp.replace(path)


def write_exo_window(source, destination, start, count, fps):
    """Copy consecutive decoded pictures to the model clock, ignoring source PTS gaps."""
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        frames = display_frames(islice(container.decode(stream), start, start + count))
        first = next(frames, None)
        if first is None:
            raise ValueError('The selected window is empty')
        with video_writer(destination, (first.height, first.width), fps, crf=0,
                          preset='medium', source_stream=stream) as write:
            write(first)
            written = 1
            for frame in frames:
                write(frame)
                written += 1
            if written != count:
                raise ValueError(f'The selected window has {written} frames, expected {count}')
