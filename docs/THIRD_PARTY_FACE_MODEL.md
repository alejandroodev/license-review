# Third-party face detection model — origin and license

Answering question 3 from Ultralytics (Priyanka, licensing inquiry): *"Could you
please provide the repository for the third-party face detection model?"*

## The file in our repository

`yolov8n-face-lindevs.pt`, 6.3 MB, loaded by `_get_yolo_face_detector()` in
`backend/src/video_utils.py` (see `code/yolo-call-sites.py` in this package).

## Origin

**Repository**: [github.com/lindevs/yolov8-face](https://github.com/lindevs/yolov8-face)

Per that repository's README, the models were **trained from scratch by Lindevs**
on the [WIDERFace dataset](http://shuoyang1213.me/WIDERFACE/) using an NVIDIA RTX
4090, using **the official Ultralytics YOLOv8 models as initial weights for
training**.

The repository's own license file states **MIT**.

## Why this needs your review, not just ours

We are flagging the point ourselves rather than assuming MIT settles it: the
repository's MIT license covers Lindevs' own code and their claim over the
resulting weights, but those weights were produced by **fine-tuning Ultralytics'
own AGPL-3.0-licensed YOLOv8 weights** on a different dataset. Whether that
downstream fine-tune is itself subject to the AGPL-3.0 terms on the original
weights — independent of what license the fine-tuning party attached to their
own repository — is exactly the kind of question we understand your team is
positioned to answer, and why we're bringing it to you rather than resolving it
ourselves.

## How we use it

- Inference only, through the standard `ultralytics.YOLO(...)` loader (see
  `_get_yolo_face_detector` in `code/yolo-call-sites.py`).
- No further training or fine-tuning on our side.
- Server-side only; the weights file is never sent to end users.

## Summary for your team

| | |
|---|---|
| File | `yolov8n-face-lindevs.pt` |
| Upstream repo | github.com/lindevs/yolov8-face |
| Upstream repo's stated license | MIT |
| Base weights used for training (per upstream README) | Ultralytics YOLOv8 (AGPL-3.0) |
| Training dataset | WIDERFace |
| Our usage | Inference only, unmodified, server-side |

We're not making a determination here — we're handing you the provenance chain
so your team can. Happy to provide anything else that helps (e.g. we have not
independently verified whether Lindevs holds a commercial/Enterprise license of
their own for the base weights; we simply don't have that information).
