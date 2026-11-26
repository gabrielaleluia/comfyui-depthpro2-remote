"""ComfyUI nodes: Depth Pro 2 running remotely on a Hugging Face Space (ZeroGPU).

No model is loaded here and no tensor goes to the local GPU: the nodes send files to the
Space with gradio_client and decode what it returns. All tensors stay on the CPU.

- DepthPro2Remote          IMAGE (one image or a batch)   -> IMAGE / MASK   (endpoint /run)
- DepthPro2RemoteSequence  folder of images               -> folder, same names and formats (/run)
- DepthPro2RemoteVideo     VIDEO or video file            -> depth MP4, same fps, original audio
                                                             (/start_video + /step_video)
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import image_utils as iu
from . import media_utils as mu
from . import space_client as sc
from . import turbo_gray as tg
from . import video_client as vc

LOGGER = logging.getLogger("DepthPro2Remote")

try:  # ComfyUI runtime (absent when the module is imported by the tests)
    import comfy.model_management as model_management
    import comfy.utils as comfy_utils
    import folder_paths
except ImportError:  # pragma: no cover
    model_management = comfy_utils = folder_paths = None

try:
    from server import PromptServer
except ImportError:  # pragma: no cover
    PromptServer = None


def check_interrupt() -> None:
    """Raise ComfyUI's interrupt exception when the user presses Cancel."""
    if model_management is not None:
        model_management.throw_exception_if_processing_interrupted()


NORMALIZATIONS = ["space", "min_max"]


def send_text(unique_id, text: str) -> None:
    """Console line + text on the node (recent ComfyUI frontends)."""
    LOGGER.info("[DepthPro2Remote] %s", text)
    print(f"[DepthPro2Remote] {text}", flush=True)
    if PromptServer is not None and unique_id is not None:
        send = getattr(PromptServer.instance, "send_progress_text", None)
        if callable(send):
            try:
                send(text, unique_id)
            except Exception:  # noqa: BLE001
                pass


def space_widget():
    return ("STRING", {
        "default": sc.DEFAULT_SPACE,
        "tooltip": "Space no formato dono/nome, URL huggingface.co/spaces/... ou URL *.hf.space. "
                   "Vazio = DEPTHPRO2_SPACE ou config.json.",
    })


def wake_widget():
    return ("INT", {
        "default": 900, "min": 30, "max": 3600, "step": 30,
        "tooltip": "Quanto esperar o Space acordar/iniciar (carregar os modelos leva minutos).",
    })


def input_path(value: str) -> Path:
    """Absolute path, or relative to ComfyUI's input folder."""
    path = Path(os.path.expandvars(os.path.expanduser(value.strip().strip('"'))))
    if not path.is_absolute() and folder_paths is not None:
        path = Path(folder_paths.get_input_directory()) / path
    return path


def output_dir(value: str) -> tuple[Path, str | None]:
    """Absolute path, or relative to ComfyUI's output folder. Returns (path, subfolder for the UI)."""
    value = (value or "").strip().strip('"')
    path = Path(os.path.expandvars(os.path.expanduser(value)))
    if path.is_absolute():
        return path, None
    base = Path(folder_paths.get_output_directory()) if folder_paths is not None else Path.cwd() / "output"
    target = (base / path).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise RuntimeError(f"output_subfolder {value!r} sai da pasta output do ComfyUI.")
    return target, str(path).replace("\\", "/")


def to_image(gray: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.stack([gray] * 3, axis=-1)[None].astype(np.float32))


def postprocess(depth: np.ndarray, normalization: str, invert: bool) -> np.ndarray:
    if normalization == "min_max":
        depth = iu.min_max(depth)
    if invert:
        depth = 1.0 - depth
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


class DepthPro2Remote:
    """Depth Pro 2 depth map computed on a Hugging Face Space."""

    CATEGORY = "Depth Pro 2"
    FUNCTION = "estimate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "FLOAT", "STRING")
    RETURN_NAMES = ("depth", "depth_color", "depth_mask", "focal_length_px", "info")
    OUTPUT_TOOLTIPS = (
        "Inverso da profundidade em tons de cinza (branco = perto), a partir do PNG 16-bit do Space. "
        "Pronto para ControlNet depth, Preview Image e Save Image.",
        "Mapa colorido Turbo do Space (vermelho = perto, azul = longe), resolução cheia.",
        "O mesmo depth como MASK (1 canal).",
        "Distância focal estimada pelo modelo, em pixels (da primeira imagem do lote).",
        "Resumo devolvido pelo Space (modelo, resolução, faixa de profundidade, tempos).",
    )
    DESCRIPTION = (
        "Envia a imagem para o Space Depth Pro 2 no Hugging Face e devolve o depth map. "
        "A inferência roda na GPU do Space (ZeroGPU); nada é carregado na VRAM local."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "space": space_widget(),
                "model": (sc.MODELS, {
                    "default": "depthpro2-h",
                    "tooltip": "H+ mais preciso, S mais rápido. Precisa estar na variável MODELS do Space.",
                }),
                "max_resolution": (sc.RESIZE_CHOICES, {
                    "default": sc.RESIZE_CHOICES[0],
                    "tooltip": "Lado maior máximo enviado ao modelo (redimensionado no Space). "
                               "Reduza só se faltar memória ou tempo de GPU.",
                }),
                "normalization": (NORMALIZATIONS, {
                    "default": "space",
                    "tooltip": "space: escala do PNG 16-bit do Space (consistente entre imagens). "
                               "min_max: estica cada imagem para 0-1 (mais contraste para ControlNet).",
                }),
                "invert": ("BOOLEAN", {"default": False, "tooltip": "Inverte o depth (preto = perto)."}),
                "match_input_size": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Redimensiona a saída para o tamanho da entrada se o Space reduziu a imagem.",
                }),
                "timeout_seconds": ("INT", {
                    "default": 600, "min": 30, "max": 7200, "step": 10,
                    "tooltip": "Tempo máximo por imagem, incluindo fila e processamento.",
                }),
                "retries": ("INT", {
                    "default": 2, "min": 0, "max": 10,
                    "tooltip": "Novas tentativas em erros temporários (conexão, fila cheia, GPU indisponível).",
                }),
            },
            "optional": {
                "save_npz": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Salva o NPZ do Space (profundidade métrica em metros + focal) em output/depthpro2/.",
                }),
                "wake_timeout_seconds": wake_widget(),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def _log(self, unique_id, text: str) -> None:
        send_text(unique_id, text)

    def estimate(
        self,
        image: torch.Tensor,
        space: str,
        model: str,
        max_resolution: str,
        normalization: str,
        invert: bool,
        match_input_size: bool,
        timeout_seconds: int,
        retries: int,
        save_npz: bool = False,
        wake_timeout_seconds: int = 900,
        unique_id=None,
    ):
        src = sc.resolve_space(space)
        token, token_source = sc.resolve_token()
        log = lambda text: self._log(unique_id, text)  # noqa: E731
        log(f"Space: {src} · modelo: {model} · token: {token_source}")

        if image.ndim == 3:
            image = image.unsqueeze(0)
        batch, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        pbar = comfy_utils.ProgressBar(batch) if comfy_utils is not None else None

        work = Path(tempfile.mkdtemp(prefix="depthpro2-remote-"))
        depths, colors, infos, focal = [], [], [], 0.0
        try:
            for index in range(batch):
                check_interrupt()
                prefix = f"[{index + 1}/{batch}] " if batch > 1 else ""
                upload = work / f"comfyui_{index:04d}.png"
                iu.save_png(image[index].detach().cpu().float().numpy(), upload)

                result = sc.estimate_depth(
                    src, token, upload, model, max_resolution,
                    timeout=float(timeout_seconds), retries=int(retries),
                    wake_timeout=float(wake_timeout_seconds),
                    check_interrupt=check_interrupt, log=lambda t, p=prefix: log(p + t),
                )
                try:
                    depth = iu.load_depth16(result.depth16_png)
                    color = iu.load_rgb(result.color_png)
                    with np.load(result.npz) as data:
                        f_px = float(np.asarray(data["focallength_px"]))
                    if save_npz:
                        saved = self._save_npz(result.npz, index)
                        result.info += f"\n\nNPZ salvo em: {saved}"
                finally:
                    sc.cleanup_download(result)

                processed = f"{depth.shape[1]}×{depth.shape[0]}"
                if match_input_size:
                    depth = iu.resize_gray(depth, width, height)
                    color = iu.resize_rgb(color, width, height)
                depth = postprocess(depth, normalization, invert)
                if index == 0:
                    focal = f_px
                depths.append(depth)
                colors.append(color.astype(np.float32))
                infos.append(f"{prefix}{result.info}\n\n**Tempo total (fila + GPU + rede):** {result.seconds:.1f} s"
                             f" · **Saída do Space:** {processed}")
                log(f"{prefix}Concluído em {result.seconds:.1f} s.")
                if pbar is not None:
                    pbar.update_absolute(index + 1, batch)
        except sc.SpaceError as exc:
            raise RuntimeError(f"Depth Pro 2 (Space {src}): {exc}") from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)

        shapes = {d.shape for d in depths}
        if len(shapes) > 1:  # only possible with match_input_size=False
            raise RuntimeError(f"Tamanhos de saída diferentes no lote: {shapes}. Ative match_input_size.")

        mask = torch.from_numpy(np.stack(depths))  # B,H,W
        depth_image = mask.unsqueeze(-1).repeat(1, 1, 1, 3).contiguous()  # B,H,W,3
        color_image = torch.from_numpy(np.stack(colors))
        if color_image.shape[1:3] != depth_image.shape[1:3]:
            raise RuntimeError("O mapa colorido e o PNG 16-bit do Space têm tamanhos diferentes.")
        return (depth_image, color_image, mask, focal, "\n\n---\n\n".join(infos))

    @staticmethod
    def _save_npz(npz: Path, index: int) -> str:
        base = Path(folder_paths.get_output_directory()) if folder_paths is not None else Path.cwd() / "output"
        out_dir = base / "depthpro2"
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"depthpro2_{time.strftime('%Y%m%d-%H%M%S')}_{index:04d}.npz"
        shutil.copy2(npz, target)
        return str(target)


class DepthPro2RemoteSequence:
    """A folder of images -> a folder of depth maps with the same names and formats.

    Each original file is sent as is, so the Space reads its EXIF (orientation and focal length),
    which a ComfyUI IMAGE does not carry. Files already done are skipped, so a run stopped by the
    ZeroGPU quota can be resumed.
    """

    CATEGORY = "Depth Pro 2"
    FUNCTION = "process"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "STRING", "INT", "STRING")
    RETURN_NAMES = ("preview", "output_folder", "count", "info")
    OUTPUT_TOOLTIPS = (
        "Depth da primeira imagem da sequência (prévia).",
        "Pasta onde os depth maps foram gravados.",
        "Quantos arquivos a pasta de saída tem para esta sequência.",
        "Resumo da execução.",
    )
    DESCRIPTION = (
        "Processa uma pasta de imagens no Space Depth Pro 2 e grava os depth maps com os mesmos "
        "nomes e formatos (PNG → PNG 16-bit, TIFF → TIFF 16-bit, JPG → JPG, ...). Retoma de onde parou."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_folder": ("STRING", {
                    "default": "",
                    "tooltip": "Pasta com as imagens (caminho completo, ou relativo à pasta input do ComfyUI). "
                               "Formatos: " + ", ".join(sorted(mu.IMAGE_EXTS)),
                }),
                "output_subfolder": ("STRING", {
                    "default": "depthpro2/sequence",
                    "tooltip": "Pasta de saída, relativa à pasta output do ComfyUI (ou caminho completo). "
                               "Precisa ser diferente da pasta de entrada.",
                }),
                "output_format": (mu.OUTPUT_FORMATS, {
                    "default": "same_as_input",
                    "tooltip": "same_as_input: mesmo formato de cada arquivo (PNG/TIFF em 16 bits, JPG/WebP/BMP em 8 bits, "
                               "HEIC vira PNG 16-bit). png16/png8: todos em PNG.",
                }),
                "space": space_widget(),
                "model": (sc.MODELS, {"default": "depthpro2-h"}),
                "max_resolution": (sc.RESIZE_CHOICES, {"default": sc.RESIZE_CHOICES[0]}),
                "normalization": (NORMALIZATIONS, {"default": "space"}),
                "invert": ("BOOLEAN", {"default": False}),
                "match_input_size": ("BOOLEAN", {"default": True}),
                "save_color": ("BOOLEAN", {"default": False, "tooltip": "Grava também <nome>-color.png (Turbo)."}),
                "save_npz": ("BOOLEAN", {"default": False, "tooltip": "Grava também <nome>.npz (metros + focal)."}),
                "skip_existing": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Pula imagens cujo depth já existe na saída (retomar após falta de cota).",
                }),
                "timeout_seconds": ("INT", {"default": 600, "min": 30, "max": 7200, "step": 10}),
                "retries": ("INT", {"default": 2, "min": 0, "max": 10}),
            },
            "optional": {"wake_timeout_seconds": wake_widget()},
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, input_folder="", output_subfolder="", **kwargs):
        """Re-run when the input or output files change (otherwise ComfyUI would reuse its cache)."""
        digest = hashlib.sha1()
        try:
            for folder in (input_path(input_folder), output_dir(output_subfolder)[0]):
                if folder.is_dir():
                    for entry in sorted(os.scandir(folder), key=lambda e: e.name):
                        stat = entry.stat()
                        digest.update(f"{entry.name}{stat.st_size}{stat.st_mtime_ns}".encode())
        except Exception:  # noqa: BLE001
            return float("nan")
        return digest.hexdigest()

    def process(
        self, input_folder, output_subfolder, output_format, space, model, max_resolution,
        normalization, invert, match_input_size, save_color, save_npz, skip_existing,
        timeout_seconds, retries, wake_timeout_seconds=900, unique_id=None,
    ):
        source_dir = input_path(input_folder) if input_folder.strip() else None
        if source_dir is None or not source_dir.is_dir():
            raise RuntimeError(f"input_folder não encontrada: {input_folder!r} ({source_dir}).")
        out_dir, ui_subfolder = output_dir(output_subfolder)
        if out_dir.resolve() == source_dir.resolve():
            raise RuntimeError("output_subfolder não pode ser a própria pasta de entrada (os nomes são os mesmos).")
        files = mu.list_images(source_dir)
        if not files:
            raise RuntimeError(f"Nenhuma imagem ({', '.join(sorted(mu.IMAGE_EXTS))}) em {source_dir}.")
        names = mu.output_names(files, output_format)

        src = sc.resolve_space(space)
        token, token_source = sc.resolve_token()
        log = lambda text: send_text(unique_id, text)  # noqa: E731
        log(f"Space: {src} · modelo: {model} · token: {token_source} · {len(files)} imagens em {source_dir}")
        pbar = comfy_utils.ProgressBar(len(files)) if comfy_utils is not None else None

        done = skipped = 0
        seconds = 0.0
        first_info = ""
        try:
            for index, source in enumerate(files):
                check_interrupt()
                target = out_dir / names[source]
                extras = []
                if save_color:
                    extras.append(target.with_name(f"{Path(names[source]).stem}-color.png"))
                if save_npz:
                    extras.append(target.with_name(f"{Path(names[source]).stem}.npz"))
                prefix = f"[{index + 1}/{len(files)}] {source.name}: "
                if skip_existing and target.is_file() and all(e.is_file() for e in extras):
                    skipped += 1
                else:
                    result = sc.estimate_depth(
                        src, token, source, model, max_resolution,
                        timeout=float(timeout_seconds), retries=int(retries),
                        wake_timeout=float(wake_timeout_seconds),
                        check_interrupt=check_interrupt, log=lambda t, p=prefix: log(p + t),
                    )
                    try:
                        depth = iu.load_depth16(result.depth16_png)
                        size = mu.display_size(source) if match_input_size else None
                        if size:
                            depth = iu.resize_gray(depth, *size)
                        depth = postprocess(depth, normalization, invert)
                        _, bits = mu.output_spec(source, output_format)
                        mu.write_depth(depth, target, bits)
                        if save_color:
                            color = iu.load_rgb(result.color_png)
                            if size:
                                color = iu.resize_rgb(color, *size)
                            iu.save_png(color, extras[0])
                        if save_npz:
                            shutil.copy2(result.npz, extras[-1])
                    finally:
                        sc.cleanup_download(result)
                    done += 1
                    seconds += result.seconds
                    if not first_info:
                        first_info = result.info
                    log(f"{prefix}{result.seconds:.1f} s → {target.name}")
                if pbar is not None:
                    pbar.update_absolute(index + 1, len(files))
        except sc.SpaceError as exc:
            raise RuntimeError(
                f"Depth Pro 2 (Space {src}): {exc}\n{done} imagem(ns) gravada(s) em {out_dir} antes do erro; "
                "com skip_existing ligado, rodar de novo continua de onde parou."
            ) from exc

        preview = to_image(mu.load_gray(out_dir / names[files[0]]))
        count = sum((out_dir / names[f]).is_file() for f in files)
        info = (
            f"**Sequência:** {len(files)} imagens de `{source_dir}` → `{out_dir}`\n\n"
            f"**Processadas agora:** {done} ({seconds / 60:.1f} min) · **Puladas (já existiam):** {skipped}"
            + (f"\n\n**Primeira imagem:**\n\n{first_info}" if first_info else "")
        )
        log(f"Sequência concluída: {done} processadas, {skipped} puladas → {out_dir}")
        ui = {}
        if ui_subfolder is not None:
            shown = names[files[0]]
            if Path(shown).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                ui = {"images": [{"filename": shown, "subfolder": ui_subfolder, "type": "output"}]}
        return {"ui": ui, "result": (preview, str(out_dir), count, info)}


def video_from_file(path: Path):
    """A ComfyUI VIDEO for Save Video / Get Video Components; None on ComfyUI without VIDEO."""
    try:
        from comfy_api.input_impl import VideoFromFile
    except ImportError:
        try:
            from comfy_api.latest import InputImpl

            VideoFromFile = InputImpl.VideoFromFile
        except ImportError:
            return None
    return VideoFromFile(str(path))


def video_source(video, work: Path) -> Path:
    """The file behind a ComfyUI VIDEO; written to ``work`` when there is none (frames, trims)."""
    source = None
    get = getattr(video, "get_stream_source", None)
    if callable(get):
        try:
            source = get()
        except Exception:  # noqa: BLE001
            source = None
    trimmed = False
    try:
        start, _ = video.get_active_trim_window()
        trimmed = start > 0.01 or abs(video.get_duration() - video._get_raw_duration()) > 0.05
    except Exception:  # noqa: BLE001 - older ComfyUI: no trimming
        pass
    if isinstance(source, (str, os.PathLike)) and Path(source).is_file() and not trimmed:
        return Path(source)
    target = work / "comfyui_video.mp4"
    video.save_to(str(target))  # e.g. Create Video (frames + fps), a trimmed or in-memory video
    return target


VIDEO_OUTPUT_MODES = ["color+grayscale", "color", "grayscale"]


class DepthPro2RemoteVideo:
    """A video -> a depth MP4 from the Space's video mode (16-frame clips, cross-faded)."""

    CATEGORY = "Depth Pro 2"
    FUNCTION = "process"
    OUTPUT_NODE = True
    RETURN_TYPES = ("VIDEO", "STRING", "STRING", "VIDEO", "STRING")
    RETURN_NAMES = ("depth_video", "video_path", "info", "depth_video_gray", "gray_video_path")
    OUTPUT_TOOLTIPS = (
        "MP4 de profundidade colorido (Turbo, vermelho = perto), ou o cinza se output_mode = grayscale. "
        "Ligue em Save Video ou Get Video Components.",
        "Caminho do MP4 de depth_video.",
        "Resumo devolvido pelo Space.",
        "MP4 em tons de cinza (branco = perto), convertido do Turbo localmente. None se output_mode = color.",
        "Caminho do MP4 em cinza (vazio se não gerado).",
    )
    DESCRIPTION = (
        "Envia um vídeo ao modo de vídeo do Space Depth Pro 2 (clipes de 16 frames com transição suave, "
        "como a CLI oficial) e grava <nome>-depth.mp4 (Turbo) e/ou <nome>-depth_gray.mp4 (cinza), "
        "com o mesmo fps e o áudio original."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "space": space_widget(),
                "model": (sc.MODELS, {"default": vc.DEFAULT_VIDEO_MODEL,
                                      "tooltip": "L é o padrão do Space para vídeo; H+ consome bem mais cota."}),
                "max_resolution": (vc.VIDEO_RESIZE_CHOICES, {
                    "default": vc.VIDEO_RESIZE_CHOICES[0],
                    "tooltip": "Reduzir acelera bastante e economiza cota, com perda de detalhe.",
                }),
                "keep_audio": ("BOOLEAN", {"default": True, "tooltip": "Copia o áudio do original para o MP4 de depth."}),
                "output_subfolder": ("STRING", {
                    "default": "depthpro2/video",
                    "tooltip": "Pasta de saída, relativa à pasta output do ComfyUI (ou caminho completo).",
                }),
                "step_timeout_seconds": ("INT", {
                    "default": 900, "min": 60, "max": 7200, "step": 30,
                    "tooltip": "Tempo máximo de cada bloco (fila + GPU), não do vídeo inteiro.",
                }),
                "retries": ("INT", {"default": 5, "min": 0, "max": 20}),
            },
            "optional": {
                "video": ("VIDEO", {"tooltip": "De Load Video, Create Video etc. Ignorado se video_path estiver preenchido."}),
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "Alternativa a 'video': caminho do arquivo (completo, ou relativo à pasta input).",
                }),
                "wake_timeout_seconds": wake_widget(),
                "output_mode": (VIDEO_OUTPUT_MODES, {
                    "default": "color+grayscale",
                    "tooltip": "color: MP4 Turbo do Space. grayscale: MP4 em cinza (branco = perto), convertido "
                               "localmente do Turbo, 8 bits. color+grayscale: os dois.",
                }),
                "invert_gray": ("BOOLEAN", {"default": False, "tooltip": "No MP4 em cinza: preto = perto."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def process(
        self, space, model, max_resolution, keep_audio, output_subfolder, step_timeout_seconds,
        retries, video=None, video_path="", wake_timeout_seconds=900, output_mode="color+grayscale",
        invert_gray=False, unique_id=None,
    ):
        work = Path(tempfile.mkdtemp(prefix="depthpro2-video-"))
        try:
            if video_path and video_path.strip():
                source = input_path(video_path)
                if not source.is_file():
                    raise RuntimeError(f"video_path não encontrado: {source}")
            elif video is not None:
                source = video_source(video, work)
            else:
                raise RuntimeError("Conecte um VIDEO (Load Video) ou preencha video_path.")
            stem = source.stem if source.parent != work else "video"
            out_dir, ui_subfolder = output_dir(output_subfolder)
            out_dir.mkdir(parents=True, exist_ok=True)

            src = sc.resolve_space(space)
            token, token_source = sc.resolve_token()
            log = lambda text: send_text(unique_id, text)  # noqa: E731
            log(f"Space: {src} · modelo: {model} · token: {token_source} · vídeo: {source.name}")
            pbar = comfy_utils.ProgressBar(1000) if comfy_utils is not None else None

            def progress(fraction, label):
                log(label)
                if pbar is not None and fraction is not None:
                    pbar.update_absolute(int(1000 * min(1.0, max(0.0, fraction))), 1000)

            try:
                result = vc.run_video(
                    src, token, source, model, max_resolution,
                    step_timeout=float(step_timeout_seconds), retries=int(retries),
                    wake_timeout=float(wake_timeout_seconds),
                    check_interrupt=check_interrupt, log=log, progress=progress,
                )
            except sc.SpaceError as exc:
                raise RuntimeError(f"Depth Pro 2 (Space {src}): {exc}") from exc

            if not result.done:
                saved = ""
                if result.path is not None:
                    partial = mu.unique_path(out_dir / f"{stem}-depth_parcial.mp4")
                    shutil.copy2(result.path, partial)
                    sc.cleanup_download(sc.DepthResult(result.path, result.path, result.path, "", 0))
                    saved = f" MP4 parcial salvo em {partial}."
                raise RuntimeError(f"Depth Pro 2 (Space {src}): o vídeo parou no Space: {result.error}.{saved}")

            targets, notes = {}, []
            if output_mode in ("color", "color+grayscale"):
                target = mu.unique_path(out_dir / f"{stem}-depth.mp4")
                note = mu.add_audio(result.path, source, target) if keep_audio else "sem áudio"
                if not target.is_file():
                    shutil.copy2(result.path, target)
                targets["color"] = target
                notes.append(f"**Cor:** `{target}` ({note})")
            if output_mode in ("grayscale", "color+grayscale"):
                log("Convertendo o depth colorido para tons de cinza (local, CPU)...")
                silent = work / "gray_silent.mp4"
                how = tg.gray_video(result.path, silent, bool(invert_gray), check_interrupt,
                                    lambda f: pbar.update_absolute(int(1000 * f), 1000) if pbar else None)
                target = mu.unique_path(out_dir / f"{stem}-depth_gray.mp4")
                note = mu.add_audio(silent, source, target) if keep_audio else "sem áudio"
                if not target.is_file():
                    shutil.copy2(silent, target)
                targets["gray"] = target
                notes.append(f"**Cinza:** `{target}` (8 bits, {'preto' if invert_gray else 'branco'} = perto, "
                             f"via {how}; {note})")
            sc.cleanup_download(sc.DepthResult(result.path, result.path, result.path, "", 0))
            info = f"{result.info}\n\n" + "\n\n".join(notes) + f"\n\n**Tempo total:** {result.seconds / 60:.1f} min"
            log("Vídeo concluído → " + ", ".join(str(t) for t in targets.values()))
        finally:
            shutil.rmtree(work, ignore_errors=True)

        main = targets.get("color") or targets["gray"]
        gray = targets.get("gray")
        main_video = video_from_file(main)
        gray_video = video_from_file(gray) if gray else None
        ui = {}
        if ui_subfolder is not None:
            ui = {"images": [{"filename": main.name, "subfolder": ui_subfolder, "type": "output"}],
                  "animated": (True,)}
        return {"ui": ui, "result": (
            main_video if main_video is not None else str(main), str(main), info,
            gray_video if gray_video is not None or gray is None else str(gray), str(gray or ""),
        )}


NODE_CLASS_MAPPINGS = {
    "DepthPro2Remote": DepthPro2Remote,
    "DepthPro2RemoteSequence": DepthPro2RemoteSequence,
    "DepthPro2RemoteVideo": DepthPro2RemoteVideo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DepthPro2Remote": "Depth Pro 2 (Hugging Face Space)",
    "DepthPro2RemoteSequence": "Depth Pro 2 Image Sequence (Hugging Face Space)",
    "DepthPro2RemoteVideo": "Depth Pro 2 Video (Hugging Face Space)",
}
