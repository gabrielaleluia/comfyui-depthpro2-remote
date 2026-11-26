"""Video through the Space's own video tab, the official buffered algorithm.

From the Space's ``app.py``:

    video_job = gr.State(None)
    video_timer = gr.Timer(1.0, active=False)
    video_outputs = [video_job, video_timer, video_view, video_download, video_info_md, video_bar]
    video_button.click(start_video, inputs=[video_upload, video_model, video_resize, video_job], ...)
    video_timer.tick(step_video, inputs=[video_job], ...)       # one GPU chunk per tick
    cancel_button.click(cancel_video, inputs=[video_job], ...)

So the API has ``/start_video`` (file_path, model_name, resize_choice; the job id travels in a
``gr.State``, which the API hides and keeps per client session), ``/step_video`` and
``/cancel_video`` (no visible parameters). The browser calls ``/step_video`` once a second until
the job ends; here the node calls it back to back, on the same ``Client`` so the session (and its
``gr.State``) is the same. Each step is its own request with the HF token, which is what the
Space needs for ZeroGPU ("every chunk is its own request").

The Space writes a Turbo-coloured H.264 MP4 at the source fps (no audio, no 16-bit frames).
The result is in the outputs of the last step: ``video_view``/``video_download`` (the MP4 path),
``video_info_md`` ("✅ Concluído." or "⚠️ **Interrompido após N frames:** ...") and the HTML bar
(``aria-valuenow`` = percent, label "N/M frames").
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import space_client as sc

START, STEP, CANCEL = "/start_video", "/step_video", "/cancel_video"
# Same strings as VIDEO_RESIZE_CHOICES in the Space.
VIDEO_RESIZE_CHOICES = ["Original (recomendado)", "1920", "1280", "960"]
DEFAULT_VIDEO_MODEL = "depthpro2-l"  # DEFAULT_VIDEO_MODEL in the Space
LOST_AFTER = 3  # steps in a row with no job state: the Space lost the job (restart, idle drop)


@dataclass
class VideoResult:
    path: Path | None
    info: str
    done: bool  # False: the Space stopped early; ``path`` is the partial MP4 if any
    error: str = ""
    seconds: float = 0.0


@dataclass
class Snapshot:
    info: str | None = None
    label: str | None = None
    fraction: float | None = None
    video: Path | None = None


def _walk(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item)
    elif isinstance(value, dict):
        for key in ("video", "path", "value", "name"):
            if key in value:
                yield from _walk(value[key])
    else:
        yield value


def snapshot(row) -> Snapshot:
    """Read one output row of start/step/cancel, whatever the client did with State/skip values."""
    snap = Snapshot()
    for item in _walk(row):
        if isinstance(item, (str, Path)):
            text = str(item)
            if 'class="dp2-label"' in text:
                snap.label = sc._bar_label(text)
                match = re.search(r'aria-valuenow="([\d.]+)"', text)
                if match:
                    snap.fraction = float(match.group(1)) / 100
            elif "**Modelo:**" in text or "**Progresso:**" in text:
                snap.info = text
            elif text.lower().endswith(".mp4") and len(text) < 4096 and Path(text).is_file():
                snap.video = Path(text)
    return snap


def _call(client, api_name, args, timeout, check_interrupt, retries, log, what, interrupted=()):
    """Submit one call and wait; retries connection-level failures on the SAME client (session)."""
    attempt = 0
    while True:
        try:
            job = client.submit(*args, api_name=api_name)
            return sc.wait_job(
                job, timeout, check_interrupt,
                timeout_message=f"{what}: o Space não respondeu em {timeout:.0f} s (fila longa ou GPU ocupada).",
            )
        except sc.SpaceUnavailable as exc:
            error = exc
        except (sc.SpaceError,):
            raise
        except Exception as exc:  # noqa: BLE001
            if interrupted:  # the user pressed Cancel: never wrap or retry it
                raise
            error = sc.classify_error(exc)
            if not isinstance(error, sc.SpaceUnavailable):
                raise error from exc
        if attempt >= retries:
            raise sc.SpaceUnavailable(f"{what} falhou após {attempt + 1} tentativa(s): {error}") from error
        attempt += 1
        wait = min(60.0, 5.0 * 2 ** (attempt - 1))
        log(f"Erro temporário em {what} ({error}); nova tentativa {attempt}/{retries} em {wait:.0f} s.")
        sc._sleep(wait, check_interrupt)


def run_video(
    src: str,
    token: str | None,
    video_path: Path,
    model: str,
    resize: str,
    step_timeout: float,
    retries: int,
    wake_timeout: float,
    check_interrupt: Callable[[], None],
    log: Callable[[str], None],
    progress: Callable[[float | None, str], None],
) -> VideoResult:
    from gradio_client import handle_file

    interrupted: list[BaseException] = []
    user_check = check_interrupt

    def check_interrupt() -> None:
        try:
            user_check()
        except BaseException as exc:
            interrupted.append(exc)
            raise

    started = time.monotonic()
    client = sc.connect(src, token, wake_timeout, check_interrupt, log)
    start_ep = sc.find_endpoint(client, START, sc.EXPECTED_PARAMS, "vídeo")
    sc.find_endpoint(client, STEP, (), "vídeo")
    has_cancel = CANCEL in sc.get_api(client)
    sc.check_choices(start_ep, model, resize)

    log(f"Enviando o vídeo {video_path.name} ({video_path.stat().st_size / 2**20:.0f} MB)...")
    row = _call(client, START, (handle_file(str(video_path)), model, resize),
                step_timeout, check_interrupt, retries, log, "início do vídeo", interrupted)
    snap = snapshot(row)
    if snap.info is None:
        raise sc.SpaceError("O Space não iniciou o job de vídeo (resposta sem status).")
    info, lost, last_label = snap.info, 0, None
    progress(0.0, snap.label or "Iniciando")
    try:
        while True:
            row = _call(client, STEP, (), step_timeout, check_interrupt, retries, log, "bloco de vídeo", interrupted)
            snap = snapshot(row)
            if snap.info is None and snap.video is None:
                lost += 1
                if lost >= LOST_AFTER:
                    raise sc.SpaceError(
                        "O Space perdeu o job de vídeo (reiniciou, ou o job ficou ocioso por mais de 30 min). "
                        "Rode de novo."
                    )
                continue
            lost = 0
            info = snap.info or info
            if snap.label and snap.label != last_label:
                last_label = snap.label
                progress(snap.fraction, snap.label)
            if "Interrompido após" in info or "Cancelado após" in info:
                message = re.sub(r"[*⚠️⏹️]", "", info.split("\n\n")[-1]).strip()
                return VideoResult(snap.video, info, False, message, time.monotonic() - started)
            if snap.video is not None and "Concluído" in info:
                progress(1.0, "Concluído")
                return VideoResult(snap.video, info, True, "", time.monotonic() - started)
    except BaseException:
        if has_cancel:  # free the job on the Space (its decoder, temp files, the queue slot)
            try:
                job = client.submit(api_name=CANCEL)
                sc.wait_job(job, 30.0, lambda: None)
                log("Job de vídeo cancelado no Space.")
            except Exception:  # noqa: BLE001
                pass
        raise
