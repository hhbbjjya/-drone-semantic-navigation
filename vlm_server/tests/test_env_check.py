import json
from pathlib import Path

import pytest
import yaml

from vlm_server.stage1.vlm_client import VlmClient
from vlm_server.tests.fake_vlm import FakeVlm
from vlm_server.tools import env_check as ec

NEW_SMI = "| NVIDIA-SMI 616.92                 KMD Version: 616.92        CUDA UMD Version: 13.4     |"
OLD_SMI = "| NVIDIA-SMI 570.86.15    Driver Version: 570.86.15    CUDA Version: 12.8     |"


def test_parse_nvidia_smi_new_and_old_banner():
    assert ec.parse_nvidia_smi_header(NEW_SMI) == {"driver_version": "616.92", "driver_cuda_version": "13.4"}
    assert ec.parse_nvidia_smi_header(OLD_SMI) == {"driver_version": "570.86.15", "driver_cuda_version": "12.8"}
    with pytest.raises(ec.Unavailable):
        ec.parse_nvidia_smi_header("nothing here")


def test_parse_gpu_query():
    g = ec.parse_gpu_query("NVIDIA GeForce RTX 5070 Ti, 616.92, 16303, 2240, 12.0\n")
    assert g == [{"name": "NVIDIA GeForce RTX 5070 Ti", "driver_version": "616.92", "memory_total_mib": 16303, "memory_used_mib": 2240, "compute_cap": "12.0"}]


def test_strictly_increasing():
    assert ec.strictly_increasing([1, 2, 3])
    assert not ec.strictly_increasing([1, 2, 2])
    assert not ec.strictly_increasing([1, None, 3])
    assert not ec.strictly_increasing([1])


def test_summarize_outputs():
    s = ec.summarize_outputs(["a", "a", "b", "a", None])
    assert s == {"n": 5, "n_failed_calls": 1, "n_distinct": 2, "all_identical": False, "inconsistency_rate": 0.4}
    assert ec.summarize_outputs(["x"] * 5)["all_identical"]


def test_probe_image_must_reach_1920(tmp_path):
    import cv2
    import numpy as np

    p = tmp_path / "small.png"
    cv2.imwrite(str(p), np.zeros((720, 1280, 3), np.uint8))
    with pytest.raises(ValueError, match="never upscales"):
        ec.probe_image(p)


def _run(tmp_path, monkeypatch, fake: FakeVlm, extra=()):
    cfg_path = tmp_path / "vlm.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"endpoint_kind": "llamacpp", "base_url": "http://fake:8080/v1", "model_id": "fake-model", "quantization": "q8_0", "image_resize_setting": "--image-max-tokens 9999"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(ec, "make_client", lambda cfg, t: VlmClient(cfg, transport=fake.transport()))
    parity = tmp_path / "parity"
    parity.mkdir()
    rc = ec.main(["--vlm-config", str(cfg_path), "--data-root", str(tmp_path / "data"), "--parity-dir", str(parity), "--latency-repeats", "2", *extra])
    report = json.loads((tmp_path / "data" / "env" / "server_env.json").read_text(encoding="utf-8"))
    return rc, report


def test_full_run_passes_with_honest_server(tmp_path, monkeypatch):
    fake = FakeVlm()
    rc, r = _run(tmp_path, monkeypatch, fake, ["--strict"])
    assert rc == 0, r["problems"]
    tp = r["token_probe"]
    assert [row["long_edge"] for row in tp["rows"]] == list(ec.PROBE_LONG_EDGES)
    assert tp["strictly_increasing"] is True
    assert [row["width"] for row in tp["rows"]] == list(ec.PROBE_LONG_EDGES)
    # the fake counts exactly one token per 32x32 px (+2 markers)
    assert all(row["image_tokens_vs_text_baseline"] == row["expected_qwen3vl_tokens_at_native_res"] + 2 for row in tp["rows"])
    assert r["determinism"]["presence"]["all_identical"]
    assert r["determinism"]["sampler_check"]["temperature_applied"]
    assert r["determinism"]["sampler_check"]["seed_applied"]
    assert r["structured_output"]["canary_schema_enforced"]
    assert r["structured_output"]["presence_parse_failures"] == 0
    assert r["framework"]["model_id_matches"] is True
    assert len(r["latency"]["rows"]) == 8 and r["latency"]["rows"][0]["n"] == 2
    assert r["request_extras"] == {"cache_prompt": False}
    assert r["mock"] is False
    # per-model copy and own fingerprint written
    assert (tmp_path / "data" / "env" / "s0_vlm_fake-model.json").is_file()
    assert (tmp_path / "parity" / "desktop.json").is_file()
    # every request: exactly one image at most, cfg temperature/seed for presence
    for body in fake.requests:
        assert sum(p["type"] == "image_url" for p in body["messages"][0]["content"]) <= 1
        if body.get("response_format", {}).get("json_schema", {}).get("name") == "presence":
            assert body["temperature"] == 0.0 and body["seed"] == 0


def test_hidden_downscale_is_detected(tmp_path, monkeypatch):
    fake = FakeVlm(max_pixels=1280 * 720)
    rc, r = _run(tmp_path, monkeypatch, fake, ["--strict"])
    assert rc == 1
    assert r["token_probe"]["strictly_increasing"] is False
    assert r["token_probe"]["first_non_increasing_long_edge"] == 1600
    assert any(p["item"] == "token_probe" for p in r["problems"])


def test_unenforced_schema_and_wrong_model_are_problems(tmp_path, monkeypatch):
    fake = FakeVlm(enforce_schema=False, model_id="other-model")
    rc, r = _run(tmp_path, monkeypatch, fake)
    assert rc == 0  # not --strict
    items = {p["item"] for p in r["problems"]}
    assert {"structured_output", "framework.model"} <= items


def test_failed_calls_are_recorded_not_retried(tmp_path, monkeypatch):
    fake = FakeVlm(status=503)
    rc, r = _run(tmp_path, monkeypatch, fake)
    n_calls = len(r["vlm_calls"])
    assert n_calls == len(fake.requests)
    assert all(not c["ok"] for c in r["vlm_calls"])
    assert any(p["item"] == "vlm_calls" for p in r["problems"])


def test_parity_compares_with_peer(tmp_path):
    from dsn_protocol import encode

    (tmp_path / "nano.json").write_text(json.dumps(encode.fingerprint("nano")), encoding="utf-8")
    res = ec.encoder_parity("desktop", tmp_path, tmp_path / "nano.json")
    assert res["all_files_identical"] is True


def test_help():
    with pytest.raises(SystemExit) as e:
        ec.main(["--help"])
    assert e.value.code == 0


def test_parse_llamacpp_version():
    assert ec.parse_llamacpp_version("version: 1.1.1-dev (build 13065, commit 5bc3f57a4)\nbuilt with Clang") == {"version": "1.1.1-dev", "build_number": 13065, "build_commit": "5bc3f57a4"}
    assert ec.parse_llamacpp_version("version: 4589 (a1b2c3d)")["build_number"] == 4589
    assert ec.parse_llamacpp_version("garbage")["build_number"] is None


def test_clock_problems_flags_coarse_clocks():
    fine = {"implementation": "x", "nominal_resolution_ms": 0.0001, "measured_step_ms": 0.001}
    coarse = {"implementation": "GetTickCount64()", "nominal_resolution_ms": 15.625, "measured_step_ms": 15.0}
    assert ec.clock_problems({"time": fine, "monotonic": fine}) == []
    msgs = ec.clock_problems({"time": fine, "monotonic": coarse})
    assert len(msgs) == 1 and "mono_ns" in msgs[0]
    assert len(ec.clock_problems({"time": {**fine, "measured_step_ms": None}, "monotonic": fine})) == 1


def test_measured_step_of_a_fake_clock():
    ticks = iter(range(0, 10**12, 2_000_000))
    assert ec.measured_step_ms(lambda: next(ticks)) == 2.0
    assert ec.measured_step_ms(lambda: 5, budget_s=0.01) is None
