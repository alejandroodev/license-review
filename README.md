# ZClips — Ultralytics licensing review package

Prepared 2026-08-18 in response to Priyanka's email (Ultralytics licensing
team), replying to a request for an Enterprise License quote for ZClips
(zclips.me), a commercial short-form video clipping SaaS.

This package answers her three questions and provides the supporting material
her team asked to review. **Everything here is technical fact, verified
against our running code — not a sales pitch.**

## Contents

```
README.md                          — this file, with drafted answers to the 3 questions
docs/USAGE.md                      — full technical inventory: what's loaded, where, how
docs/THIRD_PARTY_FACE_MODEL.md     — answer to question 3, on yolov8n-face-lindevs.pt
code/yolo-call-sites.py            — every place our code touches `ultralytics`, verbatim
```

`code/yolo-call-sites.py` is **not the whole application**. Our full source is
roughly 12,500 lines across the modules involved; the code that actually
imports or calls `ultralytics` is under 300 lines, all of it in this one file.
Everything else consumes plain `(x, y, w, h)` boxes and never touches the
library.

---

## Answers to your three questions

### 1. Why did you choose Ultralytics for ZClips, and how have the models performed in your testing and production environments so far?

We chose Ultralytics because it's fast and delivers strong detection
performance — both were decisive for us, since our pipeline runs inference on
every sampled frame of every clip we produce, so per-frame latency and
accuracy directly determine how much compute a video costs us and how well
the output is framed.

That performance holds up under our own testing, not just on paper: on a
fixed corpus of real streamer footage, our YOLO-based pipeline reaches 9/9 on
our internal correctness benchmark, with under 1% frame-to-frame drift on
camera geometry. As part of due diligence on this licensing question, we also
benchmarked it directly against an Apache-2.0 alternative (RF-DETR): on the
cases where both detectors agree, YOLO's boxes are highly consistent with the
alternative (IoU 0.87–0.97), which we take as evidence the detections
themselves are accurate rather than an artifact of one model. And on raw
speed, YOLO measured markedly faster than that alternative in our own
benchmarks, on both CPU and GPU — consistent with why we reached for it in
the first place.

### 2. Is ZClips already commercially available? If so, for how long has it been available? If not, when do you expect to begin commercialising it?

ZClips has been available since August 16, 2026 — two days at the time of
writing — to a closed group of users, not yet a general public launch.

### 3. Could you please provide the repository for the third-party face detection model? This will allow our team to review its origin and determine which licence applies and whether it can be covered under the Ultralytics Enterprise License.

See **`docs/THIRD_PARTY_FACE_MODEL.md`** for the full writeup. Short version:

- File: `yolov8n-face-lindevs.pt`
- Repository: **https://github.com/lindevs/yolov8-face**
- That repository states an MIT license, but per its own README the weights
  were produced by fine-tuning **Ultralytics' own AGPL-3.0 YOLOv8 weights** on
  the WIDERFace dataset. We're flagging that provenance chain explicitly
  because we think it's exactly the kind of thing your team needs to see to
  make the call — we are not asserting MIT settles it ourselves.

---

## What we'd like the quote to cover

Three models, so the quote should account for all of them, not just the one
directly named above:

1. `yolov8n-face-lindevs.pt` (faces) — see question 3
2. `yolo11n.pt` (persons, layout decisions) — Ultralytics-trained, no third
   party involved
3. `yolov8n.pt` (persons, fallback path) — also Ultralytics-trained, currently
   **downloaded at Docker image build time** from
   `github.com/ultralytics/assets`; full detail in `docs/USAGE.md` §2

And two deployment surfaces: our own backend (Docker, always-on) and a GPU
worker on Modal (github.com/modal-labs) that runs the same models — see
`docs/USAGE.md` §6.

Happy to answer anything else needed to scope this correctly.
