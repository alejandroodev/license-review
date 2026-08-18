# Ultralytics YOLO usage in ZClips — technical inventory

Prepared 2026-08-17, re-verified 2026-08-18 against current production source
(not from memory — line numbers checked with `grep` immediately before writing
this file).

## 1. How it is installed

- Declared in `backend/pyproject.toml`: `ultralytics>=8.3.0`
- Installed with `uv sync --frozen` inside our backend Docker image
- **Also declared and installed the same way** in `backend/modal_app.py`, the
  image for our GPU worker on [Modal](https://modal.com/) — same version, same
  weights, same inference code as the backend
- Configured for **offline operation**: `YOLO_OFFLINE=1`, `ULTRALYTICS_OFFLINE=1`,
  `YOLO_CONFIG_DIR=/app/.ultralytics`

## 2. Models in use: three, from three different sources

| File | Size | Role | Origin |
|---|---|---|---|
| `yolov8n-face-lindevs.pt` | 6.3 MB | **face** detection | third-party weights, committed to our repository — see `docs/THIRD_PARTY_FACE_MODEL.md` |
| `yolo11n.pt` | 5.6 MB | **person** detection, used to choose the video layout | committed to our repository |
| `yolov8n.pt` | 6.5 MB | **person** detection (fallback path) | **downloaded at image build time** from `github.com/ultralytics/assets/releases/download/v8.3.0/` |

## 3. Exact points where the library is called

All copied verbatim in `code/yolo-call-sites.py` in this package.

| File:line | What |
|---|---|
| `backend/src/video_utils.py` (`_prepare_ultralytics_env`) | `from ultralytics import settings` — configuration only |
| `backend/src/video_utils.py` (`_get_yolo_face_detector`) | `from ultralytics import YOLO` — loads the face model |
| `backend/src/video_utils.py` (`_get_yolo_person_detector`) | `from ultralytics import YOLO` — loads the person fallback model |
| `backend/src/framing/yolo_layout.py` (`_get_detector`) | `from ultralytics import YOLO` — loads `yolo11n.pt` |

Inference calls: `model.predict(frames, conf=0.35, imgsz=640, verbose=False, device=...)` in
`yolo_layout.py` (person layout), and the equivalent face/person inference
functions in `video_utils.py` (`conf=0.4` for faces, `imgsz=640`).

Modules that consume the resulting `(x, y, w, h)` boxes but never call the
library directly: `framing/{dispatcher,engines,layout,profiles}.py`,
`gameplay_detector.py`, `gpu_service.py`.

## 4. What it is used for

**Server-side** video analysis to reframe clips into a 9:16 vertical format:

- locating a streamer's webcam overlay on top of game footage, including on
  otherwise-static screens (menus, in-game stores) where a naive motion-based
  heuristic alone would miss it;
- counting and positioning people in frame to choose a layout (stack, split
  panels, crop);
- telling a real person apart from a rendered video-game character, so the
  camera doesn't lock onto an in-game model instead of the streamer.

## 5. What we do NOT do

- **No training and no fine-tuning** of any YOLO model. Inference only, on the
  pre-trained weights listed above.
- **No redistribution of the weights** to end users or customers. Weights never
  leave our own servers (our Docker backend and our Modal GPU worker).
- **Nothing runs on the client.** All processing happens on our infrastructure;
  the user receives only the rendered video file.
- **No modification of the ultralytics source.** Used as an unpatched
  dependency via `pip`/`uv`.

## 6. Deployment shape

Commercial SaaS. Two places run the library:

1. **Our own Docker backend** (persistent, always-on).
2. **A GPU worker on Modal** (github.com/modal-labs), a third-party serverless
   GPU platform — same code, same models, invoked per-request for the
   compute-heavy framing analysis.

End users interact with a web application and receive rendered videos; they
never receive models, weights, or raw detection output.

## 7. Status of the feature flags — please read before assuming "opt-in"

`USE_YOLO_FACE` and `USE_YOLO_PERSON` exist and **default to `0`**. We want to
be explicit that this does **not** mean YOLO is off by default in practice:

- **Two call sites load the face/person detector unconditionally**, without
  checking either flag (`video_utils.py`, inside the subject-tracking and
  keyframe-building paths).
- **Two more call sites** (`gameplay_detector.py`, `framing/yolo_layout.py`)
  have **no flag check of any kind** — they always attempt to load and run
  the relevant model when that code path executes.
- A handful of other call sites in `video_utils.py` *do* gate on
  `_yolo_is_enabled()` / `_yolo_person_is_enabled()`.

Net effect: **YOLO is active in production today**, confirmed in our runtime
logs, regardless of the flags' default value. We are stating this plainly so
this inventory does not understate our usage — the flags are a partial,
inconsistently-applied kill switch, not a reliable indicator of whether the
library runs.
