"""Turn the Space's Turbo depth video back into grayscale inverse depth, locally, on the CPU.

The Space colours every pixel with a 256-entry table (depth_pro_2.cli):

    COLOR_LUT = (colormaps["turbo"](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    colorize  = COLOR_LUT[np.clip(inverse_depth * (256 / scale), 0, 255).astype(np.int32)]

so a colour is an index 0-255 of inverse depth over one scale fixed on the video's first frame
(the same scale as the 16-bit PNGs: index / 256 ≈ grayscale16 / 65535). Mapping each colour back
to its nearest table entry recovers that index: 8 bits, white = near, 0 = infinitely far. H.264
compression (4:2:0 chroma) adds small errors, mostly along sharp depth edges.

The table below is matplotlib's "turbo" sampled exactly like the Space does (Turbo colormap:
Copyright 2019 Google LLC, Apache-2.0), embedded so the node does not need matplotlib.
"""

from __future__ import annotations

import base64
import logging
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from . import media_utils as mu

LOGGER = logging.getLogger("DepthPro2Remote")

_TURBO_B64 = "MBI7MRVCMhhKNBtRNR5YNiFfNyNlOCZsOSlyOix5Oy9/PDKFPDWLPTeRPjqWPz2cQEChQEOmQUWrQUiwQku1Q066Q1C+Q1PCRFbHRFjLRVvORV7SRWDWRWPZRmbdRmjgRmvjRm3mRnDoRnPrRnXtRnjwRnryRn30Rn/2RoL4RYT5RYf7RYn8RIz9Q479QpH+QZP+QJb+P5j+Ppv+PJ39O6D8OaL8OKX7Nqj5NKr4M6z2Ma/1L7HzLbTxK7bvKrntKLvrJr3pJcDmI8LkIcThIMbfHsncHcvaHM3XG8/UGtHSGdPPGNXMGNfKF9nHF9rEF9zCF96/GOC9GOG6GeO4GuS2G+W0HeexHuivIOmsIuupJOymJ+2jKe6gLO+dL/CaMvGXNfOUOPSRO/SNP/WKQvaHRveDSviATfl8Ufl5Vfp2WftyXftvYfxsZfxoaf1lbf1icf1fdP5ceP5ZfP5WgP5ThP5Qh/5Ni/5Ljv5Ikv5Glf5EmP5Cm/1Anv0+ofw9pPw7pvs6qfs5rPo3rvk3sfg2s/g1tvc1ufU0u/Q0vvM0wPIzw/Ezxe8zyO4zyu0zzes0z+o00eg01Oc11uU12OM12uI23eA239424dw349o35dg459c46NU46tM57NE57c8578058Ms68sg688Y69MQ69sI698A5+L45+bw5+bo4+rc3+7U3+7M2/LA1/K40/asz/aky/aYx/aMw/qEv/p4u/pst/pgs/ZUr/ZIp/Y8o/Ywn/Ikm/IYk+4Mj+4Ai+n0g+nof+Xce+HQc93Eb924a9msY9WgX9GUW82MV8mAU8V0T71oR7lgQ7VUP7FIO6lAN6U0N6EsM5kkL5UYK40QK4kIJ4EAI3j4I3TwH2zoH2TgG1zYG1jQF1DIF0jAF0C8Ezi0EyysDySkDxygDxSYCwyQCwCMCviECux8BuR4BthwBtBsBsRkBrhgBrBYBqRUBphQBoxIBoBEBnRABmg4Blw0BlAwBkQsBjgoBiwkBhwgBhAcBgQYCfQUCegQC"
TURBO_LUT = np.frombuffer(base64.b64decode(_TURBO_B64), dtype=np.uint8).reshape(256, 3)

GRID = 64  # 3D lookup grid per channel (64^3 cells)
_TABLES: dict[str, np.ndarray] = {}


def _nearest(colors: np.ndarray) -> np.ndarray:
    """Index of the nearest Turbo entry for each RGB colour (float N x 3)."""
    lut = TURBO_LUT.astype(np.float32)
    out = np.empty(len(colors), dtype=np.uint8)
    for i in range(0, len(colors), 8192):
        d = ((colors[i : i + 8192, None, :] - lut[None]) ** 2).sum(-1)
        out[i : i + 8192] = d.argmin(1)
    return out


def bin_table() -> np.ndarray:
    """Index per (r>>2, g>>2, b>>2) cell, for the NumPy path (cell centres)."""
    if "bins" not in _TABLES:
        q = np.arange(GRID, dtype=np.float32) * 4 + 1.5
        r, g, b = np.meshgrid(q, q, q, indexing="ij")
        _TABLES["bins"] = _nearest(np.stack([r, g, b], -1).reshape(-1, 3))
    return _TABLES["bins"]


def turbo_to_gray(rgb: np.ndarray, invert: bool = False) -> np.ndarray:
    """uint8 HxWx3 Turbo frame -> uint8 HxW inverse depth index (white = near)."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    key = ((rgb[..., 0] >> 2).astype(np.int32) << 12) | ((rgb[..., 1] >> 2).astype(np.int32) << 6) | (rgb[..., 2] >> 2)
    gray = bin_table()[key]
    return 255 - gray if invert else gray


def write_cube(path: Path, invert: bool = False) -> None:
    """The same mapping as an ffmpeg lut3d .cube file (grid points k/(GRID-1), red fastest)."""
    if "cube" not in _TABLES:
        q = np.arange(GRID, dtype=np.float32) * (255.0 / (GRID - 1))
        b, g, r = np.meshgrid(q, q, q, indexing="ij")  # red varies fastest in .cube files
        _TABLES["cube"] = _nearest(np.stack([r, g, b], -1).reshape(-1, 3))
    gray = _TABLES["cube"].astype(np.float32)
    if invert:
        gray = 255.0 - gray
    gray /= 255.0
    lines = ["TITLE \"Depth Pro 2 turbo to gray\"", f"LUT_3D_SIZE {GRID}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{v:.6f} {v:.6f} {v:.6f}" for v in gray]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _gray_ffmpeg(exe: str, src: Path, dst: Path, invert: bool, check_interrupt) -> None:
    work = dst.parent
    cube = work / "depthpro2_turbo_to_gray.cube"
    write_cube(cube, invert)
    # The LUT path is relative (cwd=work): Windows drive letters need heavy escaping in filters.
    cmd = [exe, "-y", "-v", "error", "-i", str(src), "-map", "0:v:0",
           "-vf", f"lut3d=file={cube.name}:interp=nearest", "-c:v", "libx264", "-crf", "16",
           "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    proc = subprocess.Popen(cmd, cwd=str(work), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, **mu.NO_WINDOW)
    try:
        while proc.poll() is None:
            try:
                check_interrupt()
            except BaseException:
                proc.kill()
                raise
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        stderr = proc.stderr.read() if proc.stderr else ""
    finally:
        cube.unlink(missing_ok=True)
    if proc.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"ffmpeg falhou ao gerar o vídeo em cinza: {stderr.strip()[-400:]}")


def _gray_pyav(src: Path, dst: Path, invert: bool, check_interrupt, progress) -> None:
    import av

    with av.open(str(src)) as inp:
        vin = inp.streams.video[0]
        vin.thread_type = "AUTO"
        total = vin.frames or 0
        rate = vin.average_rate or vin.guessed_rate or 30
        with av.open(str(dst), "w") as out:
            vout = out.add_stream("libx264", rate=rate)
            vout.width, vout.height = vin.codec_context.width, vin.codec_context.height
            vout.pix_fmt = "yuv420p"
            vout.options = {"crf": "16", "preset": "medium"}
            for n, frame in enumerate(inp.decode(vin)):
                if n % 30 == 0:
                    check_interrupt()
                    if total:
                        progress(n / total)
                gray = turbo_to_gray(frame.to_ndarray(format="rgb24"), invert)
                rgb = np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=-1))
                image = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
                for packet in vout.encode(image):
                    out.mux(packet)
            for packet in vout.encode():
                out.mux(packet)


def gray_video(
    src: Path,
    dst: Path,
    invert: bool,
    check_interrupt: Callable[[], None],
    progress: Callable[[float], None] = lambda f: None,
) -> str:
    """Write dst (silent H.264 MP4, grayscale) from the Space's Turbo MP4. Returns a note."""
    exe = mu.ffmpeg_exe()
    if exe:
        try:
            _gray_ffmpeg(exe, src, dst, invert, check_interrupt)
            return "ffmpeg"
        except RuntimeError as exc:  # e.g. an ffmpeg build without lut3d: try PyAV
            LOGGER.warning("%s", exc)
            dst.unlink(missing_ok=True)
    try:
        _gray_pyav(src, dst, invert, check_interrupt, progress)
    except ImportError as exc:
        raise RuntimeError("Para o vídeo em cinza é preciso ffmpeg (PATH ou imageio-ffmpeg) ou PyAV.") from exc
    return "PyAV"
