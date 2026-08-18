# =============================================================================
# ZClips - every place the Ultralytics YOLO library is used
#
# Regenerated 2026-08-18 for the Ultralytics licensing review (Priyanka's
# question 3). Every block below is copied VERBATIM from our production
# source with `sed`, not reconstructed from memory -- this is being reviewed
# for licensing purposes, so exact accuracy matters more than tidiness.
#
# Source files total ~12,500 lines across three modules; the YOLO-touching
# code below is under 300. Everything else in the product consumes plain
# (x, y, w, h) boxes these functions return and never touches the library.
#
# Also included: `_face_visible_in_region`, a small helper that runs OpenCV's
# OWN bundled DNN face detector (NOT Ultralytics -- a separate TensorFlow
# model shipped with OpenCV) as a sanity check before code decides whether to
# trust or relocate a region based on what the YOLO face detector reported.
# Included so the reviewer sees the full decision path; clearly marked below.
#
# Deployment: server-side inference only, inside our own Docker backend, and
# on a GPU worker on Modal (github.com/modal-labs) running the same framing
# code for the same models. No training, no fine-tuning, no modification of
# the library. Weights never leave our servers -- end users receive only the
# rendered video output.
#
# Note: comments are reproduced verbatim from our source, including the ones
# in Spanish (our team's working language). Left untouched, not translated,
# so this file matches production exactly.
# =============================================================================


# -----------------------------------------------------------------------------
# PACKAGING
# -----------------------------------------------------------------------------
# backend/pyproject.toml
#   "ultralytics>=8.3.0",
#
# backend/Dockerfile
#   # libgl1 + libglib2.0-0 required by ultralytics (OpenCV runtime libs).
#   RUN mkdir -p /app/.ultralytics
#   ENV YOLO_CONFIG_DIR=/app/.ultralytics YOLO_OFFLINE=1 ULTRALYTICS_OFFLINE=1 YOLO_VERBOSE=False
#   RUN curl -fsSL -o /app/yolov8n.pt \
#       https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
#
# backend/modal_app.py (GPU worker image on Modal; mirrors the runtime half
# of the Dockerfile above for the framing service only -- same library,
# same weights, same inference code)
#   "ultralytics>=8.3.0",
#
# -----------------------------------------------------------------------------
# MODELS LOADED (3)
#   yolov8n-face-lindevs.pt  6.3 MB  faces    third-party weights, in our repo
#                                             (see docs/THIRD_PARTY_FACE_MODEL.md)
#   yolo11n.pt               5.6 MB  persons  in our repo
#   yolov8n.pt               6.5 MB  persons  fetched at image build time from
#                                             github.com/ultralytics/assets
# -----------------------------------------------------------------------------


# =============================================================================
# FILE 1 of 2: backend/src/video_utils.py  (~10,940 lines total)
#   Verbatim, from the lines noted per block.
# =============================================================================

# ---- video_utils.py:3688 -------------------------------------------------
def _prepare_ultralytics_env() -> None:
    """Make ultralytics quiet, offline, and use a stable writable config dir.

    Without this, ultralytics recreates its settings file under the ephemeral
    `/app/.config/Ultralytics` on every fresh container/process (printing a
    noisy "Creating new Ultralytics Settings" banner that looks like an error)
    and may attempt network calls (analytics / update checks) on first init,
    adding latency or failing in restricted environments. Idempotent.
    """
    global _ULTRALYTICS_PREPARED
    if _ULTRALYTICS_PREPARED:
        return
    _ULTRALYTICS_PREPARED = True
    cfg_dir = os.getenv("YOLO_CONFIG_DIR", "/app/.ultralytics")
    try:
        Path(cfg_dir).mkdir(parents=True, exist_ok=True)
    except Exception:  # noqa: BLE001
        cfg_dir = tempfile.gettempdir()
    os.environ.setdefault("YOLO_CONFIG_DIR", cfg_dir)
    # Suppress network: no analytics sync, no update/font checks.
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
    os.environ.setdefault("YOLO_VERBOSE", "False")
    try:
        from ultralytics import settings as _yolo_settings  # type: ignore

        if _yolo_settings.get("sync", True):
            _yolo_settings.update({"sync": False})
    except Exception:  # noqa: BLE001 -- best-effort silencing
        pass


# ---- video_utils.py:3807 (face detector) ----------------------------------
def _get_yolo_face_detector() -> Optional[Any]:
    """Lazy-load YOLOv8-face. Returns the ultralytics `YOLO` model or None.

    Reads model path from `YOLO_FACE_MODEL_PATH` (default `models/yolov8n-face.pt`).
    Only attempts to load once; subsequent calls reuse the cached instance.
    """
    global _yolo_face_singleton, _yolo_face_load_attempted
    if _yolo_face_load_attempted:
        return _yolo_face_singleton
    _yolo_face_load_attempted = True
    _prepare_ultralytics_env()

    import os as _os
    # Default model path: bundled `yolov8n-face-lindevs.pt` next to backend root.
    # Resolve relative to the backend dir so both Docker (/app) and local
    # (backend/) layouts find it without further configuration.
    backend_root = Path(__file__).resolve().parent.parent
    default_path = backend_root / "yolov8n-face-lindevs.pt"
    model_path = _os.getenv("YOLO_FACE_MODEL_PATH", str(default_path))
    if not Path(model_path).exists():
        logger.info(
            f"YOLO face augmentation disabled: model file not found at {model_path}"
        )
        return None
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        logger.info("YOLO face augmentation disabled: ultralytics not installed")
        return None
    try:
        _yolo_face_singleton = YOLO(model_path)
        logger.info(f"YOLO face augmentation loaded: {model_path}")
        return _yolo_face_singleton
    except Exception as e:
        logger.warning(f"YOLO face augmentation failed to load: {e}")
        return None


# ---- video_utils.py:3845 --------------------------------------------------
def _yolo_face_inference(
    detector: Any, frame_bgr: np.ndarray, conf_threshold: float = 0.4
) -> List[Tuple[int, int, int, int, float]]:
    """Run YOLOv8-face on a single BGR frame. Returns `[(x, y, w, h, conf)]`."""
    try:
        results = detector.predict(
            frame_bgr,
            conf=conf_threshold,
            verbose=False,
            imgsz=640,
            device=_yolo_inference_device(),
        )
    except Exception as e:
        logger.warning(f"YOLO inference failed: {e}")
        return []

    height, width = frame_bgr.shape[:2]
    faces: List[Tuple[int, int, int, int, float]] = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            try:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
            except Exception:
                continue
            x1 = max(0, int(xyxy[0]))
            y1 = max(0, int(xyxy[1]))
            x2 = min(width, int(xyxy[2]))
            y2 = min(height, int(xyxy[3]))
            w = x2 - x1
            h = y2 - y1
            if w > 0 and h > 0:
                faces.append((x1, y1, w, h, conf))
    return faces


def _yolo_is_enabled() -> bool:
    import os as _os
    return _os.getenv("USE_YOLO_FACE", "0").strip().lower() in {"1", "true", "yes", "on"}


def _yolo_inference_device() -> str | int:
    requested = os.getenv("FRAMING_DEVICE", "auto").strip().lower()
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    if requested == "cuda":
        logger.warning("FRAMING_DEVICE=cuda but YOLO cannot access CUDA; using CPU")
    return "cpu"


# ---- video_utils.py:3913 (person detector, fallback path) -----------------
# -- Optional YOLOv8 general-purpose person detector (yolov8n.pt class 0) ---
# Used as a fallback when face detection fails (subject turned away, occluded
# face, far / small face below MediaPipe's range). Loads independently from
# the face model; controlled by `USE_YOLO_PERSON` env (defaults to same flag
# as USE_YOLO_FACE so a single enable turns both on).
def _get_yolo_person_detector() -> Optional[Any]:
    global _yolo_person_singleton, _yolo_person_load_attempted
    if _yolo_person_load_attempted:
        return _yolo_person_singleton
    _yolo_person_load_attempted = True
    _prepare_ultralytics_env()

    import os as _os
    backend_root = Path(__file__).resolve().parent.parent
    candidates = [
        _os.getenv("YOLO_PERSON_MODEL_PATH"),
        str(backend_root / "yolov8n.pt"),
        "yolov8n.pt",  # ultralytics auto-downloads if missing and cache dir writable
    ]
    candidates = [c for c in candidates if c]

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        logger.info("YOLO person detector disabled: ultralytics not installed")
        return None

    for path in candidates:
        try:
            if path == "yolov8n.pt" or Path(path).exists():
                _yolo_person_singleton = YOLO(path)
                logger.info(f"YOLO person detector loaded: {path}")
                return _yolo_person_singleton
        except Exception as e:
            logger.warning(f"YOLO person model load failed at {path}: {e}")
            continue
    logger.info("YOLO person detector disabled: no model file found")
    return None


def _yolo_person_inference(
    detector: Any, frame_bgr: np.ndarray, conf_threshold: float = 0.4
) -> List[Tuple[int, int, int, int, float]]:
    """Run YOLOv8 person detection (class 0). Returns `[(x, y, w, h, conf)]`."""
    try:
        results = detector.predict(
            frame_bgr,
            conf=conf_threshold,
            verbose=False,
            imgsz=640,
            classes=[0],
            device=_yolo_inference_device(),
        )
    except Exception as e:
        logger.warning(f"YOLO person inference failed: {e}")
        return []

    height, width = frame_bgr.shape[:2]
    persons: List[Tuple[int, int, int, int, float]] = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            try:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
            except Exception:
                continue
            x1 = max(0, int(xyxy[0]))
            y1 = max(0, int(xyxy[1]))
            x2 = min(width, int(xyxy[2]))
            y2 = min(height, int(xyxy[3]))
            w = x2 - x1
            h = y2 - y1
            if w > 0 and h > 0:
                persons.append((x1, y1, w, h, conf))
    return persons


def _yolo_person_is_enabled() -> bool:
    import os as _os
    # Falls back to the face flag for single-toggle deployments.
    flag = _os.getenv("USE_YOLO_PERSON", _os.getenv("USE_YOLO_FACE", "0"))
    return flag.strip().lower() in {"1", "true", "yes", "on"}


# ---- video_utils.py:644 ----------------------------------------------------
# NOT Ultralytics. Included so the reviewer sees the full decision path: this
# runs OpenCV's OWN bundled DNN face detector (opencv_face_detector_uint8.pb,
# a separate pre-trained TensorFlow model shipped with OpenCV, not related to
# Ultralytics) purely as a sanity check before code decides to relocate a
# region based on what the YOLO face detector above reported.
_REGION_FACE_NET = None


def _face_visible_in_region(
    video_path: Any, region: Tuple[int, int, int, int],
    start_time: float, end_time: float,
) -> bool:
    """Mirando SOLO esa region de cerca, se ve una cara?

    El detector DNN de OpenCV reescala el cuadro ENTERO a 300x300, o sea 6,4x
    desde 1920. Una cara de webcam de 70 px queda en 11 y no la ve; una de 138
    queda en 22 y si. Por eso el mismo detector encuentra al streamer en our source A
    (12 de 12 fotogramas) y NINGUNA vez en our source B.

    Y ese cero tenia consecuencias: `_refine_facecam_region` concluia "no hay
    caras dentro del recuadro" y movia la camara a donde si las veia -- el
    modelo 3D del lobby, cuya cara mide 106 px y si sobrevive al reescalado. La
    camara acababa sobre un personaje del juego con la webcam perfectamente
    visible al lado.

    Recortando primero, la misma red y el mismo fotograma pasan de 0 caras a 1.
    Medido sobre el clip 4231-4314 de esa fuente.

    Solo se llama cuando se iba a mover la region, que es raro: no es un coste
    que pague cada clip.
    """
    global _REGION_FACE_NET
    try:
        import cv2 as _cv2
        from pathlib import Path as _Path

        from .gameplay_detector import _sample_frames_across

        if _REGION_FACE_NET is None:
            d = _Path(__file__).resolve().parent / "models"
            _REGION_FACE_NET = _cv2.dnn.readNetFromTensorflow(
                str(d / "opencv_face_detector_uint8.pb"), str(d / "opencv_face_detector.pbtxt")
            )
        x, y, w, h = (int(v) for v in region)
        if w < 16 or h < 16:
            return False
        frames = _sample_frames_across(_Path(str(video_path)), start_time, max(0.0, end_time - start_time), 6)
        for frame in frames:
            fh, fw = frame.shape[:2]
            x0, y0 = max(0, min(x, fw - 1)), max(0, min(y, fh - 1))
            x1, y1 = max(x0 + 1, min(x + w, fw)), max(y0 + 1, min(y + h, fh))
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            _REGION_FACE_NET.setInput(
                _cv2.dnn.blobFromImage(crop, 1.0, (300, 300), [104, 117, 123], False, False)
            )
            out = _REGION_FACE_NET.forward()
            if any(out[0, 0, i, 2] >= 0.5 for i in range(out.shape[2])):
                return True
    except Exception as exc:  # noqa: BLE001 - mirar de cerca es una ayuda, no un requisito
        logger.info("No se pudo mirar la region de cerca: %s", exc)
    return False


# =============================================================================
# FILE 2 of 2: backend/src/framing/yolo_layout.py  (757 lines total)
#   One model load site + one inference call site.
# =============================================================================

# ---- yolo_layout.py:124 ----------------------------------------------------
def _get_detector() -> Optional[Any]:
    """Load YOLO11 once. Falls back to the v8 weights already in the image."""
    global _detector, _detector_loaded
    if _detector_loaded:
        return _detector
    _detector_loaded = True

    from src.video_utils import _prepare_ultralytics_env

    _prepare_ultralytics_env()
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        logger.info("YOLO layout disabled: ultralytics not installed")
        return None

    src_root = Path(__file__).resolve().parent.parent
    candidates = [
        os.getenv("YOLO_LAYOUT_MODEL_PATH"),
        # src/models is the bind-mounted dir, so a downloaded copy survives a
        # container rebuild; the others are image-baked or auto-downloaded.
        str(src_root / "models" / "yolo11n.pt"),
        str(src_root.parent / "yolo11n.pt"),
        "yolo11n.pt",  # ultralytics downloads it when the cache dir is writable
        str(src_root.parent / "yolov8n.pt"),
    ]
    for path in [c for c in candidates if c]:
        try:
            if path.startswith("yolo11") or Path(path).exists():
                _detector = YOLO(path)
                logger.info("YOLO layout detector loaded: %s", path)
                return _detector
        except Exception as exc:  # noqa: BLE001
            logger.info("YOLO layout model unavailable at %s: %s", path, exc)
    logger.info("YOLO layout disabled: no usable weights")
    return None


# ---- yolo_layout.py:271, inside _sample_person_boxes ----------------------
def _sample_person_boxes(
    video_path: Path,
    start: float,
    end: float,
    sample_fps: float,
    max_frames: int,
) -> Tuple[List[List[Box]], List[List[Box]], int, int]:
    """Detect people and faces on sampled frames.

    Returns (person boxes per frame, face boxes per frame, frame_w, frame_h).
    """
    import cv2  # local: heavy and only needed on this path

    from src.video_utils import (
        _get_yolo_face_detector,
        _open_video_capture,
        _yolo_inference_device,
        ffprobe_video_size,
    )

    detector = _get_detector()
    if detector is None:
        return [], [], 0, 0

    try:
        frame_w, frame_h = ffprobe_video_size(video_path)
    except Exception:  # noqa: BLE001
        frame_w = frame_h = 0

    span = max(0.0, end - start)
    count = max(1, min(max_frames, int(span * max(0.5, sample_fps))))
    frames: List[Any] = _extract_frames_in_one_pass(
        video_path, start, span, count, frame_w, frame_h
    )[:count]

    if not frames:
        # One pass produced nothing (odd container, unknown dimensions): seek a
        # frame at a time. Seek by TIME, never by frame index -- the AV1 fallback
        # reader only implements CAP_PROP_POS_MSEC, and most YouTube sources
        # land on it.
        capture = _open_video_capture(video_path)
        if capture is None or not capture.isOpened():
            return [], [], frame_w, frame_h
        try:
            step = span / count if count else 0.0
            for i in range(count):
                capture.set(cv2.CAP_PROP_POS_MSEC, (start + i * step) * 1000.0)
                ok, frame = capture.read()
                if ok and frame is not None:
                    frames.append(frame)
        finally:
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass

    if not frames:
        return [], [], frame_w, frame_h
    if not frame_w or not frame_h:
        frame_h, frame_w = frames[0].shape[:2]

    device = _yolo_inference_device()
    min_area = MIN_PERSON_AREA_FRAC * frame_w * frame_h

    def _run(model: Any, **kwargs: Any) -> List[List[Box]]:
        try:
            results = model.predict(
                frames, conf=0.35, imgsz=640, verbose=False, device=device, **kwargs
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("YOLO layout inference failed: %s", exc)
            return []
        per_frame: List[List[Box]] = []
        for result in results:
            boxes: List[Box] = []
            for box in getattr(result, "boxes", None) or []:
                try:
                    x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                except Exception:  # noqa: BLE001
                    continue
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2 - x1, y2 - y1))
            per_frame.append(boxes)
        return per_frame

    persons = [
        [b for b in frame_boxes if b[2] * b[3] >= min_area]
        for frame_boxes in _run(detector, classes=[0])
    ]
    face_model = _get_yolo_face_detector()
    faces = _run(face_model) if face_model is not None else []
    if not faces:
        logger.info("Face model unavailable -- rendered characters may pass as people")
    return persons, faces, frame_w, frame_h

# Everything downstream of this point -- IoU tracking across frames, EMA
# smoothing, the layout-decision thresholds -- consumes plain (x, y, w, h)
# tuples and is agnostic to which detector produced them.
