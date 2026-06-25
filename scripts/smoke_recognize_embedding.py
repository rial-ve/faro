"""End-to-end smoke for the on-device path (experiment 004).

Emulates the Flutter pipeline in pure Python so the conversion +
preprocessing path can be measured without a phone:

1. Server-style embedding: full insightface pipeline (5-point landmark
   alignment via buffalo_s, then ONNX MobileFaceNet). What the server
   does behind /v1/recognize.

2. Phone-style embedding: just the bounding box → 1.1x square crop →
   linear resize to 112x112 → RGB normalize to [-1,1] → TFLite
   (the same .tflite the Flutter app bundles). What the app does
   in lib/face/embedder.dart.

Reports:
  - cos(server, phone) on the test image: tells us how much the
    preprocessing divergence (alignment vs no alignment) costs us
    in similarity terms.

If FARO_BASE_URL is set, also posts to the live backend:
  - POST /v1/recognize with the original bytes
  - POST /v1/recognize-embedding with the phone-side vector
  - prints both responses for visual comparison

Usage from the repo root:

    .venv/bin/python scripts/smoke_recognize_embedding.py \\
        [enroll_image] [recognize_image]

Defaults: enroll=test_data/yo.jpg, recognize=test_data/yo2.jpg.

If FARO_BASE_URL + FARO_ADMIN_USERNAME + FARO_ADMIN_PASSWORD are set,
the script also enrolls and posts. Otherwise it runs purely locally.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from PIL import Image, ImageOps

from app.perception.face import MobileFaceNetEmbedder, cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
TFLITE_MODEL = REPO_ROOT / "app-flutter" / "assets" / "models" / "mobilefacenet.tflite"


def _load_rgb(path: Path) -> np.ndarray:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img)


def _largest_face(detector: FaceAnalysis, rgb: np.ndarray):
    faces = detector.get(rgb[:, :, ::-1])
    if not faces:
        sys.exit("No face detected — try a clearer photo.")
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def _phone_style_crop(rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """004 on-device path: bounding box -> 1.1x square crop, no alignment."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w / 2, y1 + h / 2
    side = max(w, h) * 1.1
    half = side / 2
    L = max(0, int(cx - half))
    T = max(0, int(cy - half))
    R = min(rgb.shape[1], int(cx + half))
    B = min(rgb.shape[0], int(cy + half))
    crop = rgb[T:B, L:R]
    return cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)


def _phone_style_align(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """005 on-device path: 5-point similarity warp to the ArcFace template.

    Offline proxy for lib/face/embedder.dart::_alignNormCrop. The Dart code
    solves the same similarity transform by linear least squares and warps by
    hand; it matches this skimage norm_crop at cos >= 0.9998 (verified during
    005), so this row faithfully predicts the aligned on-device embedding —
    modulo the one variable Python can't exercise: ML Kit's landmarks instead
    of insightface's kps."""
    aligned_bgr = face_align.norm_crop(rgb[:, :, ::-1], landmark=kps, image_size=112)
    return aligned_bgr[:, :, ::-1]


def _phone_embed(rgb_crop: np.ndarray, interp: tf.lite.Interpreter) -> np.ndarray:
    normed = (rgb_crop.astype(np.float32) - 127.5) / 127.5
    nhwc = normed[np.newaxis, :, :, :]
    in_info = interp.get_input_details()[0]
    out_info = interp.get_output_details()[0]
    interp.set_tensor(in_info["index"], nhwc.astype(in_info["dtype"]))
    interp.invoke()
    raw = interp.get_tensor(out_info["index"]).reshape(-1).astype(np.float32)
    return raw / (np.linalg.norm(raw) + 1e-12)


def _maybe_post(
    base_url: str,
    user: str,
    password: str,
    enroll_path: Path,
    recognize_path: Path,
    phone_embedding: np.ndarray,
) -> None:
    import requests

    auth = (user, password)
    name = f"smoke_{enroll_path.stem}"

    with enroll_path.open("rb") as f:
        r = requests.post(
            f"{base_url}/v1/persons",
            auth=auth,
            files={"image": (enroll_path.name, f, "image/jpeg")},
            data={"name": name, "description": "smoke test from 004.10"},
            timeout=30,
        )
    if r.status_code not in (200, 201):
        print(f"  enroll failed ({r.status_code}): {r.text}")
        return
    pid = r.json()["id"]
    print(f"  enrolled as id={pid}")

    try:
        with recognize_path.open("rb") as f:
            r1 = requests.post(
                f"{base_url}/v1/recognize",
                auth=auth,
                files={"image": (recognize_path.name, f, "image/jpeg")},
                data={"language": "es"},
                timeout=30,
            )
        print("  /v1/recognize:           ", r1.json())

        r2 = requests.post(
            f"{base_url}/v1/recognize-embedding",
            auth=auth,
            json={"embedding": phone_embedding.tolist(), "language": "es"},
            timeout=30,
        )
        print("  /v1/recognize-embedding: ", r2.json())
    finally:
        requests.delete(f"{base_url}/v1/persons/{pid}", auth=auth, timeout=10)
        print(f"  cleaned up id={pid}")


def main() -> None:
    args = sys.argv[1:]
    enroll_path = Path(args[0] if len(args) > 0 else "test_data/yo.jpg")
    recognize_path = Path(args[1] if len(args) > 1 else "test_data/yo2.jpg")
    if not TFLITE_MODEL.exists():
        sys.exit(
            f"{TFLITE_MODEL} missing — run scripts/convert_mobilefacenet_to_tflite.py first."
        )

    print(f"Enroll image:    {enroll_path}")
    print(f"Recognize image: {recognize_path}")

    print("\n• Loading insightface buffalo_s detector + ONNX recogniser…")
    detector = FaceAnalysis(name="buffalo_s", allowed_modules=["detection"])
    detector.prepare(ctx_id=-1, det_size=(640, 640))

    print("• Loading bundled TFLite (mirrors what the app loads on-device)…")
    interp = tf.lite.Interpreter(model_path=str(TFLITE_MODEL))
    interp.allocate_tensors()

    server_embedder = MobileFaceNetEmbedder()

    def server_embed(path: Path) -> np.ndarray:
        emb = server_embedder.embed(path.read_bytes())
        if emb is None:
            sys.exit(f"Server-side embed failed (no face) for {path}")
        return emb

    def phone_embeds(path: Path) -> tuple[np.ndarray, np.ndarray]:
        """Returns (bbox-crop embedding [004], aligned embedding [005])."""
        rgb = _load_rgb(path)
        face = _largest_face(detector, rgb)
        bbox = tuple(face.bbox.astype(int).tolist())
        bbox_emb = _phone_embed(_phone_style_crop(rgb, bbox), interp)
        align_emb = _phone_embed(_phone_style_align(rgb, face.kps), interp)
        return bbox_emb, align_emb

    print("\nComputing embeddings on (enroll, recognize)…")
    s_enroll = server_embed(enroll_path)
    s_recog = server_embed(recognize_path)
    pb_enroll, pa_enroll = phone_embeds(enroll_path)
    pb_recog, pa_recog = phone_embeds(recognize_path)
    phone_emb = pa_recog  # aligned vector is the 005 wire payload for the POST

    matrix = [
        ("server enroll  vs  server recognize",          cosine_similarity(s_enroll, s_recog)),
        ("server enroll  vs  phone recognize [004 bbox]", cosine_similarity(s_enroll, pb_recog)),
        ("server enroll  vs  phone recognize [005 align]", cosine_similarity(s_enroll, pa_recog)),
        ("phone-align enroll vs phone-align recognize",   cosine_similarity(pa_enroll, pa_recog)),
        ("same photo: bbox crop vs 5-pt align",           cosine_similarity(pb_recog, pa_recog)),
    ]
    print()
    print("Similarity matrix")
    print("-" * 64)
    for label, value in matrix:
        verdict = "MATCH" if value >= 0.45 else "no match"
        print(f"  {label:<46}  {value:+.4f}  {verdict}")
    print()
    print("Reading guide")
    print("-" * 64)
    print(
        "  row 1 — baseline: same person, both server-side. ≥ 0.45 expected.\n"
        "  row 2 — THE deployed shape with the 004 bbox crop (no alignment).\n"
        "          This is the row that sat at ~0.27 and failed the threshold.\n"
        "  row 3 — THE deployed shape with the 005 five-point alignment. The\n"
        "          fix lands here: it should jump back over 0.45, near row 1.\n"
        "  row 4 — aligned phone path consistent with itself.\n"
        "  row 5 — same photo, bbox crop vs aligned. Quantifies the pure\n"
        "          preprocessing delta the alignment recovers."
    )

    base = os.environ.get("FARO_BASE_URL")
    user = os.environ.get("FARO_ADMIN_USERNAME")
    pwd = os.environ.get("FARO_ADMIN_PASSWORD")
    if base and user and pwd:
        print(f"\n— posting to live backend at {base} —")
        _maybe_post(base, user, pwd, enroll_path, recognize_path, phone_emb)
    else:
        print(
            "\nFARO_BASE_URL / FARO_ADMIN_USERNAME / FARO_ADMIN_PASSWORD not set;"
            " skipping live POSTs.\n"
            "To exercise the wire too:\n"
            "  FARO_BASE_URL=http://localhost:8000 \\\n"
            "  FARO_ADMIN_USERNAME=carer FARO_ADMIN_PASSWORD=... \\\n"
            "  .venv/bin/python scripts/smoke_recognize_embedding.py"
        )


if __name__ == "__main__":
    main()
