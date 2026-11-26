"""Remote client for the Depth Pro 2 Hugging Face Space (no local model, no local GPU).

Everything below was taken from the Space's real ``app.py`` (gabrielaleluia/depth-pro-2):

    button.click(
        run,
        inputs=[upload, model_choice, resize_choice],
        outputs=[original, depth_view, downloads, info, image_bar],
        concurrency_limit=1, concurrency_id="image", ...)

Gradio names an endpoint after its function, so the image endpoint is ``/run``.

Inputs (positional, in this order):
    file_path      gr.File(type="filepath")   -> sent with ``handle_file(path)``
    model_name     gr.Dropdown                -> "depthpro2-s" | "-b" | "-l" | "-h"
                                                 (only those in the Space's MODELS variable)
    resize_choice  gr.Dropdown                -> "Original (recomendado)", "4096", "3072",
                                                 "2048", "1536", "1024"

Outputs (``run`` is a generator; the last yield holds the result):
    [0] original    gr.Image, preview <= 1600 px, webp      (ignored)
    [1] depth_view  gr.Image, preview <= 1600 px, webp      (ignored: lossy and reduced)
    [2] downloads   gr.File(file_count="multiple"), full resolution, lossless:
                        <stem>-depth.png    Turbo colour map of inverse depth (red = near)
                        <stem>-depth16.png  16-bit inverse depth (white = near, 0 = infinity)
                        <stem>-depth.npz    ``depth`` in metres (float32), ``focallength_px``
    [3] info        gr.Markdown (model, resolution, focal length, timings)
    [4] image_bar   gr.HTML progress bar                   (only its label is used, for status)

The video tab (``/start_video`` + ``/step_video``) is used by ``video_client.py``.

This module does not import ComfyUI, torch or numpy, so it can be tested on its own.
"""

from __future__ import annotations

import html
import inspect
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

LOGGER = logging.getLogger("DepthPro2Remote")

DEFAULT_SPACE = "gabrielaleluia/depth-pro-2"
API_NAME = "/run"
EXPECTED_PARAMS = ("file_path", "model_name", "resize_choice")
EXPECTED_OUTPUTS = 5

# Same order as SIZE_ORDER in the Space, largest first (the Space's default is H+).
MODELS = ["depthpro2-h", "depthpro2-l", "depthpro2-b", "depthpro2-s"]
# Same strings as RESIZE_CHOICES in the Space (the Dropdown compares them literally).
RESIZE_CHOICES = ["Original (recomendado)", "4096", "3072", "2048", "1536", "1024"]

NODE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = NODE_DIR / "config.json"
DOWNLOAD_DIR = Path(tempfile.gettempdir()) / "comfyui-depthpro2-remote"

# huggingface_hub SpaceStage values.
STAGES_WAIT = {"SLEEPING", "BUILDING", "APP_STARTING", "RUNNING_BUILDING", "RUNNING_APP_STARTING"}
STAGES_FATAL = {
    "PAUSED": "o Space está pausado (Settings → Restart para reativar)",
    "STOPPED": "o Space está parado",
    "RUNTIME_ERROR": "o Space falhou ao iniciar (veja os Logs do Space)",
    "BUILD_ERROR": "o build do Space falhou (veja os Logs do Space)",
    "CONFIG_ERROR": "o README.md do Space tem erro de configuração",
    "NO_APP_FILE": "o Space não tem app.py",
    "DELETING": "o Space está sendo apagado",
}

# Error texts worth retrying (connection drops, restarts, ZeroGPU contention).
TRANSIENT_MARKERS = (
    "connecterror", "connectionerror", "connection refused", "connection reset",
    "remoteprotocolerror", "readtimeout", "readerror", "timed out", "timeout",
    "502", "503", "504", "bad gateway", "service unavailable", "gateway",
    "queue is full", "queue_full", "space is not running", "is sleeping",
    "expired zerogpu proxy token", "no gpu was available", "gpu task aborted",
    "websocket", "server disconnected",
)
QUOTA_MARKERS = ("exceeded your gpu quota", "gpu quota", "zerogpu quota", "quota exceeded")


class SpaceError(RuntimeError):
    """A failure that retrying will not fix (bad config, quota, OOM, app error)."""


class SpaceUnavailable(SpaceError):
    """A failure worth retrying (Space waking up, connection lost, queue full)."""


class SpaceTimeout(SpaceError):
    """The job took longer than the configured timeout."""


@dataclass
class DepthResult:
    color_png: Path
    depth16_png: Path
    npz: Path
    info: str
    seconds: float


# ------------------------------------------------------------------------------------------
# Configuration: Space address and token
# ------------------------------------------------------------------------------------------


def load_config() -> dict:
    """``config.json`` next to this file (optional, git-ignored)."""
    if not CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("[DepthPro2Remote] config.json inválido (%s); ignorando.", exc)
        return {}


def normalize_space(value: str) -> str:
    """Accept ``owner/name``, a huggingface.co/spaces URL or a direct app URL."""
    value = (value or "").strip().rstrip("/")
    match = re.match(r"^https?://(?:www\.)?huggingface\.co/spaces/([^/]+/[^/?#]+)", value)
    if match:
        return match.group(1)
    return value


def resolve_space(widget_value: str | None) -> str:
    """Widget > env DEPTHPRO2_SPACE > config.json "space" > default."""
    for candidate in (widget_value, os.getenv("DEPTHPRO2_SPACE"), load_config().get("space")):
        if candidate and str(candidate).strip():
            return normalize_space(str(candidate))
    return DEFAULT_SPACE


def is_space_id(src: str) -> bool:
    return bool(re.fullmatch(r"[\w.\-]+/[\w.\-]+", src))


def resolve_token() -> tuple[str | None, str]:
    """Token lookup, never from a node widget (widgets are saved inside workflow files).

    Order: env DEPTHPRO2_HF_TOKEN > env HF_TOKEN > config.json "hf_token" > the token saved by
    ``hf auth login`` / ``huggingface-cli login``. Returns (token, where it came from).
    """
    for env in ("DEPTHPRO2_HF_TOKEN", "HF_TOKEN"):
        if os.getenv(env, "").strip():
            return os.environ[env].strip(), f"variável {env}"
    token = str(load_config().get("hf_token") or "").strip()
    if token:
        return token, "config.json"
    try:
        from huggingface_hub import get_token

        token = get_token()
        if token:
            return token, "login do huggingface_hub"
    except Exception:  # noqa: BLE001 - old huggingface_hub or no cache
        pass
    return None, "nenhum (cota anônima do ZeroGPU)"


# ------------------------------------------------------------------------------------------
# Connection
# ------------------------------------------------------------------------------------------

_CLIENTS: dict[tuple[str, str], object] = {}
_ENDPOINTS: dict[int, dict] = {}
_LOCK = threading.Lock()


def space_stage(space_id: str, token: str | None) -> str | None:
    """Runtime stage of a Space (RUNNING, SLEEPING, ...), or None if it cannot be read."""
    try:
        from huggingface_hub import HfApi

        runtime = HfApi(token=token).get_space_runtime(space_id)
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        text = str(exc)
        if name in ("RepositoryNotFoundError",) or "404" in text:
            raise SpaceError(
                f"Space {space_id!r} não encontrado. Confira o endereço; se o Space for privado, "
                "configure um token com acesso a ele."
            ) from exc
        if "401" in text or "403" in text:
            raise SpaceError(f"Token sem permissão para o Space {space_id!r} ({text}).") from exc
        LOGGER.debug("Could not read the Space runtime: %s", exc)
        return None
    stage = getattr(runtime, "stage", None)
    stage = getattr(stage, "value", stage)
    return str(stage).upper() if stage else None


def _make_client(src: str, token: str | None, http_timeout: float):
    try:
        from gradio_client import Client
    except ImportError as exc:
        raise SpaceError(
            "O pacote gradio_client não está instalado no Python do ComfyUI. "
            "Rode: python -m pip install -r requirements.txt (na pasta deste node)."
        ) from exc
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    params = inspect.signature(Client.__init__).parameters
    kwargs: dict = {}
    if token:
        if "token" in params:
            kwargs["token"] = token
        elif "hf_token" in params:  # gradio_client < 2
            kwargs["hf_token"] = token
    if "download_files" in params:
        kwargs["download_files"] = str(DOWNLOAD_DIR)
    if "verbose" in params:
        kwargs["verbose"] = False
    if "httpx_kwargs" in params:
        kwargs["httpx_kwargs"] = {"timeout": http_timeout}
    return Client(src, **kwargs)


def forget_client(src: str, token: str | None) -> None:
    with _LOCK:
        client = _CLIENTS.pop((src, token or ""), None)
        if client is not None:
            _ENDPOINTS.pop(id(client), None)
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass


def connect(
    src: str,
    token: str | None,
    wake_timeout: float,
    check_interrupt: Callable[[], None],
    log: Callable[[str], None],
    http_timeout: float = 300.0,
):
    """A cached ``gradio_client.Client``; waits while the Space wakes up or builds."""
    key = (src, token or "")
    with _LOCK:
        if key in _CLIENTS:
            return _CLIENTS[key]

    deadline = time.monotonic() + wake_timeout
    last_error: Exception | None = None
    while True:
        check_interrupt()
        stage = space_stage(src, token) if is_space_id(src) else None
        if stage in STAGES_FATAL:
            raise SpaceError(f"Space {src!r} indisponível: {STAGES_FATAL[stage]}.")
        if stage is None or stage == "RUNNING" or stage == "SLEEPING":
            # A request to a sleeping Space is what wakes it up.
            try:
                client = _make_client(src, token, http_timeout)
                with _LOCK:
                    _CLIENTS[key] = client
                log(f"Conectado ao Space {src}.")
                return client
            except SpaceError:
                raise
            except Exception as exc:  # noqa: BLE001
                text = f"{type(exc).__name__}: {exc}"
                if "401" in text or "403" in text or "authentication" in text.lower():
                    raise SpaceError(f"Acesso negado ao Space {src!r}: {text}") from exc
                last_error = exc
        if time.monotonic() > deadline:
            detail = f" Último erro: {type(last_error).__name__}: {last_error}" if last_error else ""
            raise SpaceUnavailable(
                f"O Space {src!r} não ficou disponível em {wake_timeout:.0f} s "
                f"(estado: {stage or 'desconhecido'}).{detail}"
            )
        waiting = {"SLEEPING": "acordando", "BUILDING": "em build"}.get(stage or "", "iniciando")
        log(f"Space {src} {waiting} (estado: {stage or 'sem resposta'}); aguardando...")
        _sleep(10.0, check_interrupt)


def get_api(client) -> dict:
    """The live API description (named endpoints), cached per client."""
    with _LOCK:
        if id(client) in _ENDPOINTS:
            return _ENDPOINTS[id(client)]
    try:
        api = client.view_api(print_info=False, return_format="dict")
    except TypeError:  # very old clients
        api = client.view_api(return_format="dict")
    named = (api or {}).get("named_endpoints", {}) or {}
    with _LOCK:
        _ENDPOINTS[id(client)] = named
    return named


def param_names(endpoint: dict) -> tuple:
    return tuple(p.get("parameter_name") or p.get("label") for p in endpoint.get("parameters", []))


def enum_of(endpoint: dict, name: str) -> list | None:
    """Dropdown choices of a parameter, as the live API reports them."""
    for p in endpoint.get("parameters", []):
        if (p.get("parameter_name") or p.get("label")) == name:
            enum = (p.get("type") or {}).get("enum")
            return list(enum) if enum else None
    return None


def find_endpoint(client, api_name: str, params: tuple, what: str) -> dict:
    """An endpoint by name, checking its parameters (State inputs are hidden by the API)."""
    named = get_api(client)
    endpoint = named.get(api_name)
    if endpoint is None:
        raise SpaceError(
            f"O Space não expõe o endpoint {api_name} ({what}). Endpoints encontrados: {sorted(named) or 'nenhum'}. "
            "Ele foi removido, renomeado ou tem api_visibility privada?"
        )
    names = param_names(endpoint)
    if names[: len(params)] != params:
        raise SpaceError(f"Parâmetros de {api_name} mudaram no Space: {names}; esperado {params}.")
    return endpoint


def check_choices(endpoint: dict, model: str, resize: str) -> None:
    models, sizes = enum_of(endpoint, "model_name"), enum_of(endpoint, "resize_choice")
    if models and model not in models:
        raise SpaceError(
            f"O modelo {model!r} não está carregado neste Space. Disponíveis: {models} (variável MODELS do Space)."
        )
    if sizes and resize not in sizes:
        raise SpaceError(f"max_resolution {resize!r} não aceito pelo Space: {sizes}.")


def resolve_endpoint(client) -> tuple[str, dict]:
    """The image endpoint. Prefers ``/run``; otherwise any endpoint whose parameters are
    (file_path, model_name, resize_choice) and that is not a video endpoint."""
    named = get_api(client)
    api_name = API_NAME if API_NAME in named else next(
        (n for n, ep in named.items() if param_names(ep) == EXPECTED_PARAMS and "video" not in n), None
    )
    if api_name is None:
        raise SpaceError(
            "O Space não expõe o endpoint de imagem esperado (/run com file_path, model_name, "
            f"resize_choice). Endpoints encontrados: {sorted(named) or 'nenhum'}."
        )
    endpoint = find_endpoint(client, api_name, EXPECTED_PARAMS, "imagem")
    if len(endpoint.get("returns", [])) not in (0, EXPECTED_OUTPUTS):
        raise SpaceError(
            f"{api_name} retorna {len(endpoint['returns'])} saídas; esperado {EXPECTED_OUTPUTS}."
        )
    return api_name, endpoint


# ------------------------------------------------------------------------------------------
# Running a job
# ------------------------------------------------------------------------------------------


def _sleep(seconds: float, check_interrupt: Callable[[], None]) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        check_interrupt()
        time.sleep(min(0.25, max(0.0, end - time.monotonic())))


def _bar_label(value) -> str | None:
    """The label of the Space's own progress bar (e.g. "Inferência na GPU (...)")."""
    if not isinstance(value, str):
        return None
    match = re.search(r'class="dp2-label">(.*?)</div>', value, re.S)
    return html.unescape(match.group(1)).strip() if match else None


def _describe_status(status) -> str | None:
    code = getattr(getattr(status, "code", None), "name", str(getattr(status, "code", "")))
    if code == "IN_QUEUE":
        rank, size, eta = (getattr(status, k, None) for k in ("rank", "queue_size", "eta"))
        text = "Na fila do Space"
        if rank is not None:
            text += f": posição {int(rank) + 1}" + (f" de {int(size)}" if size else "")
        if eta:
            text += f", ~{float(eta):.0f} s"
        return text
    return {
        "STARTING": "Enviando a imagem",
        "JOINING_QUEUE": "Entrando na fila",
        "QUEUE_FULL": "Fila do Space cheia",
        "SENDING_DATA": "Enviando a imagem",
        "PROCESSING": "Processando no Space",
        "ITERATING": "Processando no Space",
        "PROGRESS": "Processando no Space",
        "FINISHED": "Baixando o resultado",
    }.get(code)


def classify_error(exc: BaseException) -> SpaceError:
    if isinstance(exc, SpaceError):
        return exc
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if any(m in low for m in QUOTA_MARKERS):
        return SpaceError(
            "Cota diária do ZeroGPU esgotada para esta conta/IP. Configure um token HF (conta logada "
            "tem mais cota; PRO tem 40 min/dia), espere o reset ou use créditos. Detalhe: " + text
        )
    if "memória da gpu insuficiente" in low or "out of memory" in low:
        return SpaceError(
            "Memória da GPU do Space insuficiente para esta imagem/modelo. Use um modelo menor ou "
            "reduza max_resolution. Detalhe: " + text
        )
    if any(m in low for m in TRANSIENT_MARKERS):
        return SpaceUnavailable(text)
    return SpaceError(f"O Space retornou um erro: {text}")


def _as_path(item) -> Path | None:
    if isinstance(item, (str, os.PathLike)):
        return Path(item)
    if isinstance(item, dict):
        value = item.get("path") or item.get("name")
        return Path(value) if value else None
    value = getattr(item, "path", None)
    return Path(value) if value else None


def parse_outputs(final, seconds: float) -> DepthResult:
    if not isinstance(final, (list, tuple)) or len(final) < 4:
        raise SpaceError(f"Formato de saída inesperado do Space: {type(final).__name__} {final!r:.200}")
    files = final[2]
    if isinstance(files, (str, dict, os.PathLike)):
        files = [files]
    paths = [p for p in (_as_path(f) for f in (files or [])) if p is not None]
    npz = next((p for p in paths if p.suffix.lower() == ".npz"), None)
    depth16 = next((p for p in paths if p.name.lower().endswith("depth16.png")), None)
    color = next(
        (p for p in paths if p.suffix.lower() == ".png" and not p.name.lower().endswith("depth16.png")),
        None,
    )
    missing = [n for n, p in (("-depth.png", color), ("-depth16.png", depth16), ("-depth.npz", npz)) if p is None]
    if missing:
        raise SpaceError(f"O Space não devolveu {', '.join(missing)}. Arquivos recebidos: {[p.name for p in paths]}")
    for p in (color, depth16, npz):
        if not p.is_file():
            raise SpaceError(f"Arquivo do Space não foi baixado: {p}")
    info = final[3] if isinstance(final[3], str) else ""
    return DepthResult(color, depth16, npz, info, seconds)


def cleanup_download(result: DepthResult) -> None:
    """Delete the downloaded files, and their folders if empty, only inside DOWNLOAD_DIR."""
    root = DOWNLOAD_DIR.resolve()
    for path in (result.color_png, result.depth16_png, result.npz):
        try:
            path = path.resolve()
            if root not in path.parents:
                continue
            path.unlink(missing_ok=True)
            parent = path.parent
            while parent != root and root in parent.parents and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
        except OSError:
            pass


def wait_job(
    job,
    timeout: float,
    check_interrupt: Callable[[], None],
    on_update: Callable[[object, object], None] | None = None,
    timeout_message: str = "",
):
    """Wait for a gradio_client job; returns its last output. Cancels it on timeout/interrupt.

    ``on_update(last_output_or_None, status_or_None)`` is called about twice a second.
    """
    start = time.monotonic()
    try:
        while not job.done():
            check_interrupt()
            if time.monotonic() - start > timeout:
                raise SpaceTimeout(
                    timeout_message
                    or f"O Space não respondeu em {timeout:.0f} s (fila longa ou GPU ocupada). "
                    "Aumente o timeout ou tente de novo."
                )
            if on_update is not None:
                try:
                    outputs = job.outputs()
                    on_update(outputs[-1] if outputs else None, job.status())
                except Exception:  # noqa: BLE001 - status is best effort
                    pass
            time.sleep(0.5)
    except BaseException:
        try:
            job.cancel()
        except Exception:  # noqa: BLE001
            pass
        raise
    exc = job.exception() if hasattr(job, "exception") else None
    if exc is not None:
        raise classify_error(exc)
    outputs = job.outputs() if hasattr(job, "outputs") else []
    return outputs[-1] if outputs else job.result()


def status_reporter(log: Callable[[str], None], bar_index: int | None = 4):
    """An ``on_update`` that logs the Space's progress label, or the queue status."""
    last = [None]

    def on_update(row, status) -> None:
        message = None
        if bar_index is not None and isinstance(row, (list, tuple)) and len(row) > bar_index:
            message = _bar_label(row[bar_index])
        if message is None and status is not None:
            message = _describe_status(status)
        if message and message != last[0]:
            log(message)
            last[0] = message

    return on_update


def run_job(
    client,
    api_name: str,
    image_path: Path,
    model: str,
    resize: str,
    timeout: float,
    check_interrupt: Callable[[], None],
    log: Callable[[str], None],
) -> DepthResult:
    from gradio_client import handle_file

    start = time.monotonic()
    job = client.submit(handle_file(str(image_path)), model, resize, api_name=api_name)
    final = wait_job(job, timeout, check_interrupt, status_reporter(log))
    return parse_outputs(final, time.monotonic() - start)


def estimate_depth(
    src: str,
    token: str | None,
    image_path: Path,
    model: str,
    resize: str,
    timeout: float,
    retries: int,
    wake_timeout: float,
    check_interrupt: Callable[[], None],
    log: Callable[[str], None],
) -> DepthResult:
    """Connect (waking the Space if needed), validate the inputs, run, retry transient errors."""
    interrupted: list[BaseException] = []
    user_check = check_interrupt

    def check_interrupt() -> None:  # remember a user cancel so it is never retried or wrapped
        try:
            user_check()
        except BaseException as exc:
            interrupted.append(exc)
            raise

    attempt = 0
    while True:
        try:
            client = connect(src, token, wake_timeout, check_interrupt, log)
            api_name, endpoint = resolve_endpoint(client)
            check_choices(endpoint, model, resize)
            return run_job(client, api_name, image_path, model, resize, timeout, check_interrupt, log)
        except SpaceTimeout:
            raise
        except SpaceUnavailable as exc:
            error = exc
        except SpaceError:
            raise
        except Exception as exc:  # noqa: BLE001 - connection errors from httpx/websockets
            if interrupted:
                raise
            error = classify_error(exc)
            if not isinstance(error, SpaceUnavailable):
                raise error from exc
        if attempt >= retries:
            raise SpaceUnavailable(f"Falhou após {attempt + 1} tentativa(s): {error}") from error
        attempt += 1
        wait = min(60.0, 5.0 * 2 ** (attempt - 1))
        log(f"Erro temporário ({error}); nova tentativa {attempt}/{retries} em {wait:.0f} s.")
        forget_client(src, token)
        _sleep(wait, check_interrupt)
