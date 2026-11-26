"""Files on disk: image sequences (same names and formats as the input) and video audio."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LOGGER = logging.getLogger("DepthPro2Remote")
# No console window flashing on Windows when ffmpeg runs.
NO_WINDOW = {"creationflags": 0x08000000} if sys.platform == "win32" else {}

# What the Space can read (load_rgb uses Pillow + pillow-heif).
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".mts"}

OUTPUT_FORMATS = ["same_as_input", "png16", "png8"]
# Depth written in the input's own format, at the most precision that format holds.
SAME_AS_INPUT = {
    ".png": (".png", 16), ".tif": (".tif", 16), ".tiff": (".tiff", 16),
    ".jpg": (".jpg", 8), ".jpeg": (".jpeg", 8), ".webp": (".webp", 8), ".bmp": (".bmp", 8),
    ".heic": (".png", 16), ".heif": (".png", 16),  # Pillow cannot write HEIC
}


def natural_key(path: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def list_images(folder: Path) -> list[Path]:
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)


def output_spec(source: Path, output_format: str) -> tuple[str, int]:
    """(extension, bits) of the depth file for one source image."""
    if output_format == "png16":
        return ".png", 16
    if output_format == "png8":
        return ".png", 8
    return SAME_AS_INPUT.get(source.suffix.lower(), (".png", 16))


def output_names(sources: list[Path], output_format: str) -> dict[Path, str]:
    """Same stem as the input. Inputs sharing a stem (a.jpg, a.png) get the extension added to it
    (a_jpg.jpg, a_png.png), since the -color.png and .npz extras are named after the stem."""
    counts: dict[str, int] = {}
    for src in sources:
        counts[src.stem.lower()] = counts.get(src.stem.lower(), 0) + 1
    names = {}
    for src in sources:
        stem = src.stem if counts[src.stem.lower()] == 1 else f"{src.stem}_{src.suffix.lstrip('.').lower()}"
        names[src] = stem + output_spec(src, output_format)[0]
    return names


def write_depth(gray: np.ndarray, path: Path, bits: int) -> None:
    """Float HW 0-1 -> grayscale file (16-bit PNG/TIFF or 8-bit)."""
    gray = np.clip(np.nan_to_num(gray), 0.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if bits == 16 and ext in (".png", ".tif", ".tiff"):
        Image.fromarray((gray * 65535.0 + 0.5).astype(np.uint16)).save(path)
        return
    img = Image.fromarray((gray * 255.0 + 0.5).astype(np.uint8))
    if ext in (".jpg", ".jpeg"):
        img.save(path, quality=95, subsampling=0)
    elif ext == ".webp":
        img.save(path, lossless=True)
    else:
        img.save(path)


def load_gray(path: Path) -> np.ndarray:
    """Any grayscale depth file written by ``write_depth`` -> float HW 0-1."""
    with Image.open(path) as im:
        arr = np.array(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    scale = 255.0 if arr.dtype == np.uint8 else 65535.0
    return np.clip(arr.astype(np.float32) / scale, 0.0, 1.0)


def display_size(path: Path) -> tuple[int, int] | None:
    """(width, height) after EXIF rotation, as the Space sees the image; None if unreadable here."""
    try:
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).size
    except Exception:  # noqa: BLE001 - e.g. HEIC without pillow-heif in ComfyUI
        return None


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for n in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Nomes esgotados para {path}")


# ------------------------------------------------------------------------------------------
# Video audio: put the source's audio track into the Space's (silent) depth MP4
# ------------------------------------------------------------------------------------------


def ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # shipped with VideoHelperSuite and many other node packs
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


# Audio codecs players accept inside MP4; anything else (PCM, FLAC in MOV, ...) is re-encoded to AAC.
MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}


def audio_codec(source: Path, exe: str | None) -> str | None:
    """Codec name of the first audio stream, "" when there is none, None when unknown."""
    try:
        import av

        with av.open(str(source)) as container:
            return container.streams.audio[0].codec_context.name if container.streams.audio else ""
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return ""
    if exe:
        probe = subprocess.run([exe, "-hide_banner", "-i", str(source)], capture_output=True, text=True, **NO_WINDOW)
        match = re.search(r"Audio: (\w+)", probe.stderr)
        return match.group(1).lower() if match else ""
    return None


def _mux_ffmpeg(exe: str, depth: Path, source: Path, out: Path, codec: str | None) -> bool:
    base = [exe, "-y", "-v", "error", "-i", str(depth), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-shortest", "-movflags", "+faststart"]
    aac = ["-c:a", "aac", "-b:a", "192k"]
    attempts = ([["-c:a", "copy"], aac] if codec in MP4_AUDIO else [aac])  # copy when MP4 can hold it
    for audio in attempts:
        result = subprocess.run(base + audio + [str(out)], capture_output=True, text=True, **NO_WINDOW)
        if result.returncode == 0 and out.is_file() and out.stat().st_size > 0:
            return True
        LOGGER.info("ffmpeg mux %s failed: %s", audio, result.stderr.strip()[-300:])
    return False


def _mux_pyav(depth: Path, source: Path, out: Path) -> bool:
    """Stream copy only (used when there is no ffmpeg executable and the codec fits MP4)."""
    import av

    with av.open(str(depth)) as vin, av.open(str(source)) as ain:
        if not ain.streams.audio or ain.streams.audio[0].codec_context.name not in MP4_AUDIO:
            return False
        vstream, astream = vin.streams.video[0], ain.streams.audio[0]
        with av.open(str(out), "w", format="mp4") as output:
            add = getattr(output, "add_stream_from_template", None)
            vout = add(vstream) if add else output.add_stream(template=vstream)
            aout = add(astream) if add else output.add_stream(template=astream)
            end = float(vstream.duration * vstream.time_base) if vstream.duration else None

            def packets(container, stream, target):
                for packet in container.demux(stream):
                    if packet.dts is None:
                        continue
                    seconds = float(packet.pts * packet.time_base) if packet.pts is not None else 0.0
                    packet.stream = target
                    yield seconds, packet

            video, audio = packets(vin, vstream, vout), packets(ain, astream, aout)
            nv, na = next(video, None), next(audio, None)
            while nv or na:  # interleave by time
                if na is None or (nv is not None and nv[0] <= na[0]):
                    output.mux(nv[1])
                    nv = next(video, None)
                else:
                    if end is None or na[0] <= end:
                        output.mux(na[1])
                    na = next(audio, None)
    return out.is_file() and out.stat().st_size > 0


def add_audio(depth: Path, source: Path, out: Path) -> str:
    """Write ``out`` = depth video + source audio. Returns a short note for the info text."""
    exe = ffmpeg_exe()
    codec = audio_codec(source, exe)
    if codec == "":
        return "sem áudio no original"
    if exe:
        try:
            if _mux_ffmpeg(exe, depth, source, out, codec):
                how = "copiado" if codec in MP4_AUDIO else f"convertido de {codec} para AAC"
                return f"áudio original {how} (ffmpeg)"
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("ffmpeg audio mux failed: %s", exc)
        out.unlink(missing_ok=True)
    try:
        if _mux_pyav(depth, source, out):
            return "áudio original copiado (PyAV)"
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("PyAV audio mux failed: %s", exc)
    out.unlink(missing_ok=True)
    if codec and codec not in MP4_AUDIO and not exe:
        return f"áudio não copiado: {codec} precisa ser convertido e não há ffmpeg (instale o ffmpeg no PATH)"
    return "não foi possível copiar o áudio"
