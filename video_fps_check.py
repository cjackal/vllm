"""Check whether vLLM's video decoders report an unknown fps with a known duration.

Generates candidate clips with the ffmpeg CLI (plus any files given on the
command line). For each decoder backend, prints the raw metadata the backend
reads, then the fps/duration and the frames DynamicVideoBackend samples at
fps=2. Lines marked HIT are inputs where the backend reports fps 0 together
with a positive duration (issue #74200).

Run from the repo root on main and on the PR branch, then diff the output:
    .venv/bin/python video_fps_check.py [--backends ...] [video ...]
"""

import argparse
import importlib
import subprocess
import tempfile
from pathlib import Path

SRC = ["-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=10"]
# 3 s at 10 fps, then every 3rd frame: a variable frame rate stream.
VFR = ["-vf", "select='lt(n,30)+not(mod(n,3))'", "-fps_mode", "vfr"]
MODULES = {
    "torchcodec": "torchcodec",
    "pynvvideocodec": "PyNvVideoCodec",
    "deepstream": "nvidia.deepstream_videodecode",
}
TORCHCODEC_FIELDS = (
    "average_fps",
    "average_fps_from_header",
    "duration_seconds",
    "duration_seconds_from_header",
    "num_frames",
    "num_frames_from_header",
    "num_frames_from_content",
    "begin_stream_seconds_from_content",
    "end_stream_seconds_from_content",
)


def ffmpeg(args: list[str], out: str) -> bytes:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args, out]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode and "-fps_mode" in cmd:  # ffmpeg < 5.1
        cmd[cmd.index("-fps_mode")] = "-vsync"
        proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode().strip())
    return proc.stdout if out == "pipe:1" else Path(out).read_bytes()


def generate(tmp: Path) -> dict[str, bytes]:
    encoders = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True
    ).stdout
    codec = (
        ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if "libx264" in encoders
        else ["-c:v", "mpeg4"]
    )
    cases = {
        "cfr.mp4": SRC + codec,
        "vfr.mp4": SRC + VFR + codec,
        "vfr.mkv": SRC + VFR + codec,
        "vfr.ts": SRC + VFR + codec,
        "vfr.gif": SRC + VFR,
        "raw.m4v": SRC + ["-c:v", "mpeg4", "-f", "m4v"],
        "one_frame.mkv": SRC + codec + ["-frames:v", "1"],
        # Non-seekable output: no Duration or Cues elements are written.
        "piped.mkv": SRC + VFR + codec + ["-f", "matroska"],
        # The only video stream is an attached picture with avg_frame_rate 0/0.
        "cover_art.m4a": ["-f", "lavfi", "-i", "sine=duration=10", *SRC]
        + ["-map", "0:a", "-map", "1:v", "-frames:v", "1", "-c:v", "mjpeg"]
        + ["-c:a", "aac", "-disposition:v", "attached_pic"],
    }
    if "libx264" in encoders:
        cases["raw.h264"] = SRC + codec + ["-f", "h264"]
    clips = {}
    for name, args in cases.items():
        out = "pipe:1" if name.startswith("piped") else str(tmp / name)
        try:
            clips[name] = ffmpeg(args, out)
        except RuntimeError as e:
            print(f"skip {name}: {e}")
    return clips


def public_attrs(obj) -> dict:
    attrs = {}
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(obj, name)
        except Exception as e:
            value = f"<{e!r}>"
        if not callable(value):
            attrs[name] = value
    return attrs


# Each probe yields (label, raw metadata, fps, duration, backend kwargs).
def probe_torchcodec(data: bytes):
    from vllm.multimodal.video_decoders.torchcodec import TorchCodecVideoBackendMixin

    for mode in ("exact", "approximate"):
        md = TorchCodecVideoBackendMixin.make_torchcodec_decoder(
            data, seek_mode=mode
        ).metadata
        raw = {f: getattr(md, f, "n/a") for f in TORCHCODEC_FIELDS}
        yield mode, raw, md.average_fps, md.duration_seconds, {"seek_mode": mode}


def probe_pynvvideocodec(data: bytes):
    import PyNvVideoCodec as nvc

    from vllm.multimodal.video_decoders.pynvvideocodec import (
        PyNvVideoCodecVideoBackendMixin,
    )

    # Mirror decode_frames_pynvvideocodec: bytes go through an .mp4 temp file.
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        decoder = nvc.SimpleDecoder(
            f.name,
            output_color_type=nvc.OutputColorType.RGB,
            use_device_memory=True,
            need_scanned_stream_metadata=True,
        )
        md = decoder.get_stream_metadata()
        raw = public_attrs(md) | {"len(decoder)": len(decoder)}
        del decoder
    fps = PyNvVideoCodecVideoBackendMixin._metadata_value(
        md, "average_fps", "avg_frame_rate", "frame_rate", "frameRate"
    )
    yield "", raw, fps, getattr(md, "duration", None), {}


def probe_deepstream(data: bytes):
    from nvidia.deepstream_videodecode import probe_metadata

    keys = ("total_frames", "fps", "duration", "width", "height", "codec")
    raw = dict(zip(keys, probe_metadata(data)))
    yield "", raw, raw["fps"], raw["duration"], {}


PROBES = {
    "torchcodec": probe_torchcodec,
    "pynvvideocodec": probe_pynvvideocodec,
    "deepstream": probe_deepstream,
}


def short(value) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def check(backend: str, name: str, data: bytes) -> bool:
    from vllm.multimodal.video import DynamicVideoBackend

    head = f"{backend:14} {name:14}"
    try:
        results = list(PROBES[backend](data))
    except Exception as e:
        print(f"{head} probe error: {e!r}")
        return False
    hit_any = False
    for label, raw, fps, duration, kwargs in results:
        hit = float(fps or 0) <= 0 < float(duration or 0)
        hit_any |= hit
        try:
            _, meta = DynamicVideoBackend.load_bytes(
                data, fps=2, backend=backend, **kwargs
            )
            idx = meta["frames_indices"]
            sampled = (
                f"fps={meta['fps']:.4g} duration={meta['duration']:.4g} "
                f"-> {len(idx)} frames {idx[:6]}{'...' if len(idx) > 6 else ''}"
            )
        except Exception as e:
            sampled = f"error: {e!r}"
        print(f"{head} {label:11} {'HIT' if hit else '   '} {sampled}")
        print(f"{'':45} raw: { {k: short(v) for k, v in raw.items()} }")
    return hit_any


def available(backend: str) -> bool:
    try:
        module = importlib.import_module(MODULES[backend])
    except Exception as e:
        print(f"{backend}: unavailable ({e!r})")
        return False
    print(f"{backend} {getattr(module, '__version__', '?')}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", nargs="+", choices=PROBES, default=[*PROBES])
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()

    ffmpeg_version = subprocess.run(
        ["ffmpeg", "-version"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    print(ffmpeg_version)
    backends = [b for b in args.backends if available(b)]
    with tempfile.TemporaryDirectory() as tmp:
        clips = generate(Path(tmp))
    clips |= {path.name: path.read_bytes() for path in args.files}
    hits = [
        f"{backend}:{name}"
        for backend in backends
        for name, data in clips.items()
        if check(backend, name, data)
    ]
    print(f"\nHIT (fps unknown, duration known): {hits or 'none'}")


if __name__ == "__main__":
    main()
