import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dsn_protocol import encode as e  # noqa: E402
from dsn_protocol import models as m  # noqa: E402


def test_never_upscales_and_keeps_aspect():
    assert e.target_size(640, 360, 1280) == (640, 360)
    assert e.target_size(1920, 1080, 896) == (896, 504)
    assert e.target_size(1080, 1920, 896) == (504, 896)
    assert e.target_size(1920, 1080, None) == (1920, 1080)


def test_encode_is_deterministic_on_one_machine():
    img = e.synthetic_test_image()
    p = m.EncodeParams(codec="jpeg", quality=50, long_edge=640)
    d1, i1 = e.encode_image(img, p)
    d2, i2 = e.encode_image(img, p)
    assert d1 == d2 and i1 == i2
    assert (i1.width, i1.height) == (640, 360)
    assert i1.n_bytes == len(d1) and i1.sha256 == m.sha256_hex(d1)


def test_reference_png_is_lossless():
    img = e.synthetic_test_image(320, 200)
    data, info = e.encode_image(img, m.REFERENCE_ENCODE)
    assert np.array_equal(e.decode_image(data), img)
    assert (info.width, info.height) == (320, 200)


def test_lower_quality_means_fewer_bytes():
    img = e.synthetic_test_image()
    sizes = [e.encode_image(img, m.EncodeParams(codec="jpeg", quality=q))[1].n_bytes for q in (90, 50, 15)]
    assert sizes[0] > sizes[1] > sizes[2]


def test_roi_crop_and_mode_checks():
    img = e.synthetic_test_image()
    p_roi = m.EncodeParams(codec="jpeg", quality=70, long_edge=None, roi_mode="detector_union")
    _, info = e.encode_image(img, p_roi, roi_xywh=(100, 50, 400, 300))
    assert info.roi_xywh == (100, 50, 400, 300)
    assert (info.width, info.height) == (400, 300)
    # detector_union without detections -> full frame, roi recorded as null
    _, info_full = e.encode_image(img, p_roi, roi_xywh=None)
    assert info_full.roi_xywh is None and (info_full.width, info_full.height) == (1280, 720)
    with pytest.raises(ValueError):
        e.encode_image(img, m.EncodeParams(codec="jpeg", quality=70), roi_xywh=(0, 0, 10, 10))
    with pytest.raises(ValueError):
        e.encode_image(img.astype(np.float32), m.EncodeParams(codec="jpeg", quality=70))


def test_roi_from_detections():
    dets = [
        {"category": "door", "conf": 0.9, "xyxy": (100, 100, 200, 400)},
        {"category": "chair", "conf": 0.1, "xyxy": (1000, 600, 1100, 700)},  # below conf_min, ignored
    ]
    roi = e.roi_from_detections(dets, 1280, 720, conf_min=0.25, margin=0.1, min_frac=0.25)
    x, y, w, h = roi
    assert x <= 100 and y <= 100 and x + w >= 200 and y + h >= 400
    assert w >= 0.25 * 1280 - 1 and 0 <= x and x + w <= 1280 and y + h <= 720
    assert e.roi_from_detections([], 1280, 720) is None
    # a box hanging off the frame is shifted inside
    assert e.clamp_roi(-50, -50, 200, 200, 1280, 720) == (0, 0, 200, 200)
    assert e.clamp_roi(1200, 700, 200, 200, 1280, 720) == (1080, 520, 200, 200)


def test_fingerprint_and_compare(tmp_path):
    fp = e.fingerprint("unit")
    keys = [x["variant_key"] for x in fp["entries"]]
    assert "png_ref_src_full" in keys and "jpeg_q15_le640_full" in keys
    same = e.compare_fingerprints(fp, json.loads(json.dumps(fp)))
    assert same["all_jpeg_identical"] and same["max_abs_bytes_diff_pct"] == 0.0
    e.dump(tmp_path / "a")
    e.dump(tmp_path / "b")
    psnrs = e.psnr_between_dumps(tmp_path / "a", tmp_path / "b")
    assert all(v == float("inf") for v in psnrs.values())


def test_cli_fingerprint(tmp_path, capsys):
    out = tmp_path / "fp.json"
    assert e.main(["--fingerprint", "--out", str(out), "--host-label", "unit"]) == 0
    assert json.loads(out.read_text())["host"] == "unit"
