# Depth Pro 2 (Hugging Face Space) for ComfyUI

**English** · [Português (Brasil)](README.pt-BR.md)

Custom nodes that generate depth maps with Apple's **Depth Pro 2**, using the Hugging Face Space
`gabrielaleluia/depth-pro-2` (ZeroGPU) as the backend. ComfyUI only sends the files and receives
the results: **no model is loaded locally and no local VRAM is used**.

| Node | Input | Output (saved the same way it came in) | Space endpoint |
|---|---|---|---|
| **Depth Pro 2 (Hugging Face Space)** | `IMAGE` (one image or a batch) | `IMAGE`/`MASK` → Save Image (numbered PNGs) | `/run` |
| **Depth Pro 2 Image Sequence (Hugging Face Space)** | folder of images | folder with **the same names and formats** (PNG→16-bit PNG, TIFF→16-bit TIFF, JPG→JPG, ...) | `/run`, one file per call |
| **Depth Pro 2 Video (Hugging Face Space)** | `VIDEO` (Load Video, Create Video) or a path | `<name>-depth.mp4` (color) and/or `<name>-depth_gray.mp4` (grayscale), **same fps, original audio** + `VIDEO` outputs | `/start_video` + `/step_video` |

## Example

https://github.com/user-attachments/assets/c31a4087-0e5e-4cf3-b2b1-1eabd1c6a5b0

*Depth Pro 2 running in ComfyUI with these nodes, with all inference on the Hugging Face Space.*

## How it works

```
IMAGE (ComfyUI) ─► lossless PNG ─► gradio_client ─► Space /run ─► Hugging Face GPU
                                                                 │
IMAGE / MASK ◄── conversion ◄── -depth16.png, -depth.png, -depth.npz ◄┘
```

The image and sequence nodes use the endpoint of the Space's **Image** tab, as defined in its `app.py`:

| | Value |
|---|---|
| Endpoint | `/run` (function `run`, "Gerar depth map" button) |
| Inputs | `file_path` (file), `model_name` (`depthpro2-s/b/l/h`), `resize_choice` (`Original (recomendado)`, `4096` … `1024`) |
| Outputs used | `downloads`: `-depth.png` (Turbo), `-depth16.png` (16-bit inverse depth), `-depth.npz` (meters + focal length); `info` (Markdown) |
| Outputs ignored | the two `gr.Image` previews (webp reduced to 1600 px) and the HTML progress bar (only its text is used as status) |

The video node drives the Space's **Video** tab the way the browser does: `/start_video` (same three
parameters; the job id lives in a `gr.State`, which `gradio_client` keeps in its session), then
`/step_video` repeatedly, one GPU chunk per call, until the Space reports it is done. This is the
official *buffered* mode (16-frame clips overlapping by 4, cross-faded), with the same result as the
CLI. If the node is cancelled, it calls `/cancel_video` to release the job on the Space.

Before each run the node reads the live API (`view_api`) and checks that the endpoints exist with
these parameters and that the chosen model is loaded on the Space (its `MODELS` variable). If the
Space changes, the error says what changed instead of failing silently.

## Files

```
comfyui-depthpro2-remote/
├── __init__.py              registers the nodes with ComfyUI
├── nodes.py                 the 3 nodes (image/batch, sequence, video)
├── space_client.py          Space connection: token, wake-up, queue, timeout, retries, errors, /run
├── video_client.py          the Space's video mode: /start_video, /step_video, /cancel_video
├── image_utils.py           IMAGE ⇄ PNG / 16-bit PNG conversions
├── media_utils.py           sequences (names, formats, 16 bits) and video audio (ffmpeg/PyAV)
├── turbo_gray.py            Turbo video from the Space → grayscale video (inverted turbo table, local)
├── requirements.txt         gradio_client 2.x and huggingface_hub 1.x (no torch, no model)
├── pyproject.toml           metadata (ComfyUI Registry / Manager)
├── config.example.json      configuration template (copy to config.json)
├── .gitignore               keeps config.json (token) out of git
├── LICENSE                  MIT (this repository's code only)
├── README.md / README.pt-BR.md
└── workflows/
    └── depthpro2_remote_image_sequence_video.json    image, image sequence and video in one workflow
```

## Installation

1. Copy the `comfyui-depthpro2-remote` folder to `ComfyUI/custom_nodes/` (or `git clone` it there).
2. Install the dependencies **into ComfyUI's Python**:
   - ComfyUI portable (Windows), from the `ComfyUI_windows_portable` folder:
     ```
     python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\comfyui-depthpro2-remote\requirements.txt
     ```
   - venv install: activate ComfyUI's venv and run
     `pip install -r custom_nodes/comfyui-depthpro2-remote/requirements.txt`.
3. Restart ComfyUI. The nodes are in the *Depth Pro 2* category (or double-click the canvas and
   search for "Depth Pro").

For video audio and grayscale conversion the node uses `ffmpeg` (from PATH, or the
`imageio-ffmpeg` that ships with VideoHelperSuite) and, without it, ComfyUI's own PyAV (audio is
then stream-copied only, never converted).

## Configuring the Space and the token

**Space.** The node's `space` field defaults to `gabrielaleluia/depth-pro-2`. It also accepts
`https://huggingface.co/spaces/owner/name` or the direct URL `https://owner-name.hf.space`. If the
field is empty, the node uses the `DEPTHPRO2_SPACE` environment variable or `space` from
`config.json`.

**Token.** If the Space is **private**, a token is **required** and must have access to it (without
one, the Space is reported as "not found"). If it is public, the token is optional but
**recommended**: without a token, ZeroGPU counts calls against the anonymous quota (about 2 GPU
minutes per day); with one, against your account (5 min/day free, 40 min/day PRO). A **read** token
is enough (<https://huggingface.co/settings/tokens>). The node looks for it in this order:

1. environment variable `DEPTHPRO2_HF_TOKEN`;
2. environment variable `HF_TOKEN`;
3. `hf_token` in `config.json` in the node's folder (copy it from `config.example.json`);
4. the token saved by `hf auth login`.

The token is **never** a node field, because field values are stored inside workflow JSON files and
inside the PNGs written by Save Image. `config.json` is in `.gitignore`. On Windows, to use an
environment variable:

```
setx DEPTHPRO2_HF_TOKEN "hf_..."
```

(then close and reopen the terminal/ComfyUI). The node's first log line shows where the token was
read from, without showing the token.

## Using it in a workflow

Drag `workflows/depthpro2_remote_image_sequence_video.json` onto the canvas. It has three groups;
group 1 is active and groups 2 and 3 are muted (select the group's nodes and press **Ctrl+M** to
enable them). Keep active only what you use: a node without a valid input stops the queue.

### 1 · Image or batch

**Load Image** → `image` → `depth` into **Save Image** (or Preview Image, or a depth ControlNet).
A batch from another node (e.g. VideoHelperSuite's Load Images) works too: each image is one call,
and Save Image writes numbered PNGs.

| Field | Default | Effect |
|---|---|---|
| `space` | `gabrielaleluia/depth-pro-2` | Space used |
| `model` | `depthpro2-h` | H+ (most accurate), L, B, S (fastest) |
| `max_resolution` | `Original (recomendado)` | Downscaling done on the Space; use only when GPU memory or time runs short |
| `normalization` | `space` | `space`: the Space's 16-bit PNG scale (stable across images); `min_max`: stretches each image to 0–1 |
| `invert` | off | Black = near |
| `match_input_size` | on | If the Space downscaled the image, the output is resized back to the input size (turn it off to get the processed resolution) |
| `timeout_seconds` | 600 | Maximum time per image (queue + processing) |
| `retries` | 2 | Retries on transient errors (connection, full queue, "No GPU was available") |
| `save_npz` | off | Saves metric depth (meters) + focal length to `ComfyUI/output/depthpro2/` |
| `wake_timeout_seconds` | 900 | How long to wait for the Space to wake up/start (it loads 4 models at startup) |

| Output | Type | Content |
|---|---|---|
| `depth` | IMAGE | Grayscale inverse depth, white = near, from the **16-bit** PNG (float, no banding) |
| `depth_color` | IMAGE | The Space's Turbo map (red = near) |
| `depth_mask` | MASK | The same `depth`, 1 channel |
| `focal_length_px` | FLOAT | Estimated focal length (first image of the batch) |
| `info` | STRING | Summary from the Space (model, resolution, depth range in meters, timings) |

### 2 · Image sequence (folder → folder)

Set `input_folder` to the folder (full path, or relative to `ComfyUI/input`). The node sends **each
original file** to the Space, so its EXIF goes along: orientation is respected and the EXIF focal
length is used when present. Images are processed in natural name order (`frame_2` before
`frame_10`).

The output goes to `ComfyUI/output/<output_subfolder>/` with **the same names**:

| `output_format` | Output file |
|---|---|
| `same_as_input` (default) | `.png` → 16-bit PNG · `.tif/.tiff` → 16-bit TIFF · `.jpg/.jpeg` → 8-bit JPG (q95) · `.webp` → lossless WebP · `.bmp` → BMP · `.heic/.heif` → 16-bit PNG |
| `png16` | everything as 16-bit PNG |
| `png8` | everything as 8-bit PNG |

Optional extras: `save_color` writes `<name>-color.png` (Turbo) and `save_npz` writes `<name>.npz`
(meters + focal length). If two files share a name with different extensions (`a.jpg`, `a.png`),
the extension is added to the name (`a_jpg.jpg`, `a_png.png`) so nothing is overwritten.

With `skip_existing` (default), images that already have a depth map in the output are skipped. If
the quota runs out midway, the error says how many were written; running again resumes where it
stopped. The node only re-runs when something changes in the input or output folders. The output
cannot be the input folder itself.

Outputs: `preview` (depth of the first image), `output_folder`, `count` and `info`.

### 3 · Video

**Load Video** → `video` on the **Depth Pro 2 Video** node. It also accepts the `VIDEO` from
**Create Video** (an `IMAGE` sequence + fps, which then gets the video mode's temporal smoothing),
or a path in `video_path` (which takes priority).

The result is `ComfyUI/output/<output_subfolder>/<name>-depth.mp4`: H.264, same fps and frame count
as the original and, with `keep_audio`, the original audio (stream-copied if MP4 accepts the codec,
converted to AAC otherwise, e.g. PCM from a `.mov`). Nothing is overwritten: if the file exists, it
becomes `<name>-depth_1.mp4`. The `depth_video` output (type `VIDEO`) can go to **Save Video**,
**Get Video Components** (frames as `IMAGE`) or other video nodes.

| Field | Default | Effect |
|---|---|---|
| `model` | `depthpro2-l` | the Space's default for video; H+ uses far more quota |
| `max_resolution` | `Original (recomendado)` | `1920`, `1280`, `960`: much faster and cheaper |
| `keep_audio` | on | original audio in the depth MP4s |
| `output_mode` | `color+grayscale` | `color`: Turbo MP4 only; `grayscale`: grayscale MP4 only; or both |
| `invert_gray` | off | in the grayscale MP4, black = near |
| `output_subfolder` | `depthpro2/video` | folder inside `ComfyUI/output` (or a full path) |
| `step_timeout_seconds` | 900 | limit for **each chunk** (queue + GPU), not for the whole video |
| `retries` | 5 | retries per chunk on transient errors |

**Black-and-white video.** The Space's video mode only produces the color MP4. Since it paints each
pixel with a fixed 256-color table (matplotlib's `turbo`, the same one the Space uses) over a scale
fixed on the first frame, the node undoes the table locally, on the CPU, with no GPU cost and no
change to the Space: each color maps back to its 0–255 inverse-depth index (white = near, black =
infinitely far), the same scale as the 16-bit PNGs (index / 256). The result is
`<name>-depth_gray.mp4` (H.264, CRF 16, same fps and audio) and the `depth_video_gray` output. The
conversion uses ffmpeg (`lut3d` filter) when available, otherwise ComfyUI's PyAV. In tests with
4:2:0 H.264 video like the Space's, the error was ±1 level (out of 256) in smooth areas and a few
levels at strong depth edges.

Progress (frames processed, %) is shown on the node's progress bar and in the console. **Cancel**
in ComfyUI also cancels the job on the Space. If the Space stops midway (quota exhausted, for
example), the partial MP4 is saved as `<name>-depth_parcial.mp4` and the error says where.

## Error handling

| Situation | Behavior |
|---|---|
| Space sleeping / building / starting | Waits up to `wake_timeout_seconds`, showing the state |
| Space paused, build/runtime error, not found | Fails immediately with the cause |
| Connection dropped, 502/503/504, full queue, "No GPU was available" | Up to `retries` retries (5 s, 10 s, 20 s …) |
| ZeroGPU quota exhausted | Fails immediately, suggesting a token/PRO/waiting |
| Not enough GPU memory on the Space | Fails immediately, suggesting a smaller model or `max_resolution` |
| Model not loaded on the Space | Fails, listing the available models |
| Space endpoint/parameters changed | Fails, listing the endpoints found |
| Takes longer than `timeout_seconds` | Cancels the job on the Space and fails |

The node's own messages (status, errors, `info`) are in Portuguese.

## Known limitations

- **ZeroGPU quota.** Each image is one GPU call against your daily quota. Per the `app.py`
  estimate, H+ reserves 45 s + 4 s per megapixel (max 120 s); S, 15 s + 1 s/MP. Large batches use
  up the quota quickly; for many images prefer S/B or a lower `max_resolution`.
- **Single queue.** The Space's image and video-chunk endpoints have `concurrency_limit=1`: calls
  from ComfyUI and from the web page wait for each other.
- **EXIF/focal length.** In the image node, ComfyUI provides pixels without EXIF, so the Space
  estimates the focal length with the model (FOV). The sequence node sends the original files and
  does not have this limitation.
- **Transparency.** The alpha channel is dropped; the Space works in RGB.
- **Metric depth.** ComfyUI has no standard type for meters, so `depth` is the normalized inverse
  depth (the format ControlNet and previews expect). Real meters are in the NPZ (`save_npz`, keys
  `depth` and `focallength_px`).
- **Upload.** Images are sent as lossless PNG; large photos (8–12 MP) mean 15–35 MB uploads.
- **Grayscale video is 8-bit.** The grayscale MP4 is reconstructed from the Turbo video, so it has
  256 levels and small errors at edges, where H.264 blurs color. For 16 bits per frame, extract the
  frames and use the sequence node (each frame becomes an independent call, without temporal
  smoothing, and costs more quota).
- **Grayscale conversion without ffmpeg.** The ffmpeg path was tested end to end; the PyAV-only path
  uses the same (tested) table, but its encoding step could not be tested. On a long video, the
  conversion takes a few minutes on the CPU.
- **Long videos.** Up to 40 min (the Space's limit), but it takes hours and a lot of quota; ComfyUI
  stays busy with this node until it finishes. If the Space restarts midway, the job is lost (the
  error says so) and must be run again.
- **Video transformations.** A `VIDEO` trimmed/cropped in ComfyUI is re-encoded to MP4 before
  upload; the output video is always MP4, even if the input is `.mov`/`.mkv`.
- **Slow first call.** With the Space asleep, waking up and loading the 4 models takes minutes.
- **Validation.** The nodes were tested against a simulated Space with the same API as `app.py`
  (image and video endpoints, parameters, session state, generator and files) and with real MP4s for
  audio; the first real run confirms network and quota.
- **License.** Depth Pro 2 weights are licensed by Apple for non-commercial research only (see below).

## License

- **This repository** (the ComfyUI nodes): MIT, see [`LICENSE`](LICENSE). It contains no
  Apple code and no model weights; it only talks to a Hugging Face Space through its Gradio API.
- **Depth Pro 2 code** (Apple): runs inside the Space, which installs Apple's official `depth_pro_2`
  package. It is under Apple's license, in the
  [`LICENSE`](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE) file of the
  official repository.
- **Model weights** (Apple): downloaded by the Space from Apple's official sources (the
  `apple/DepthPro2-*` repositories on the Hugging Face Hub, or Apple's CDN) and not redistributed
  here. They are released under the Apple Machine Learning Research Model license
  ([`LICENSE_MODEL`](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL)),
  which permits **non-commercial scientific research and academic use only**. Every depth map these
  nodes return comes from those weights, so read `LICENSE_MODEL` before any other use.

This project is independent and is not affiliated with, sponsored or endorsed by Apple.

## Credits

Depth Pro 2 is by Apple ML Research:
[Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth](https://arxiv.org/abs/2611.26603)
· [official code](https://github.com/apple-aiml-research/ml-depth-pro-2).

```bibtex
@article{DepthPro2:2026:arxiv,
  title   = {Depth Pro 2: Sharp and Temporally Consistent Metric Monocular Depth},
  author  = {Peiyun Hu and Marko Mihajlovic and Lyndon Duong and Lahav Lipson and Wei Dong and Ama{\"e}l Delaunoy and Stephan R. Richter and Vladlen Koltun},
  journal = {arXiv preprint arXiv:2611.26603},
  year    = {2026}
}
```

Also used:

- [Turbo colormap](https://research.google/blog/turbo-an-improved-rainbow-colormap-for-visualization/)
  by Google (Apache-2.0), as sampled by matplotlib: the 256-color table the Space uses for depth
  video, embedded in `turbo_gray.py` to convert it back to grayscale.
- [Gradio](https://www.gradio.app/) / `gradio_client`, and Hugging Face
  [Spaces](https://huggingface.co/spaces) with ZeroGPU, which provide the remote GPU.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI).
