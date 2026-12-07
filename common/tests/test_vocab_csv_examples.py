import json
import re
from pathlib import Path

import pytest

from dsn_protocol import csvio, vocab
from dsn_protocol import models as m

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


# ---------------------------------------------------------------- vocabulary
def test_vocabulary_ids_and_schema():
    ids = vocab.vocab_ids()
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in ids)
    schema = vocab.presence_json_schema()
    assert schema["properties"]["objects"]["items"]["properties"]["category"]["enum"] == ids
    assert vocab.text_categories() <= set(ids) and "room_sign" in vocab.text_categories()
    block = vocab.vocabulary_prompt_block()
    assert all(f"- {i}:" in block for i in ids)
    assert set(vocab.yoloe_prompts()) == set(ids)


# ---------------------------------------------------------------- csv logs
def test_csv_round_trip_with_none_enum_bool(tmp_path):
    rid = m.new_run_id(3)
    rows = [
        m.EdgeTxRecord(
            run_id=rid, episode_id="ec3f_corridor_fwd_01", frame_idx=1, selection_id="0123456789ab",
            variant_key="jpeg_q50_le896_full", n_bytes=1000, t_capture_wall_ms=1, t_enqueue_wall_ms=2,
            t1_send_wall_ms=3, t4_ack_wall_ms=90, rtt_ms=87.5, status="ok",
        ),
        m.EdgeTxRecord(
            run_id=rid, episode_id="ec3f_corridor_fwd_01", frame_idx=2, selection_id="0123456789ab",
            variant_key="jpeg_q50_le896_full", n_bytes=1000, t_capture_wall_ms=5, t_enqueue_wall_ms=6,
            status="dropped_stale", error="age 3100 ms > 3000 ms",
        ),
    ]
    path = tmp_path / "edge_tx.csv"
    log = csvio.CsvLog(path, m.EdgeTxRecord)
    for r in rows:
        log.append(r)
    assert csvio.read_csv(path, m.EdgeTxRecord) == rows

    srx = tmp_path / "server_rx.csv"
    slog = csvio.CsvLog(srx, m.ServerRxRecord)
    rec = m.ServerRxRecord(run_id=rid, kind="frame", frame_idx_or_seq=1, bytes_received=1000, sha256_ok=True,
                           t2_headers_wall_ms=10, t2_body_wall_ms=20, t3_reply_wall_ms=21)
    slog.append(rec)
    assert csvio.read_csv(srx, m.ServerRxRecord) == [rec]


def test_radio_csv_handles_multiline_raw(tmp_path):
    path = tmp_path / "radio.csv"
    log = csvio.CsvLog(path, m.RadioStats)
    rec = m.RadioStats(backend="mmcli", t_wall_ms=5, technology="lte", rsrp_dbm=-98.0, rsrq_db=-11.0,
                       sinr_db=7.5, raw="  -----\n  lte | rsrp: -98.00 dBm, rsrq: -11.00 dB\n")
    log.append(rec)
    assert csvio.read_csv(path, m.RadioStats) == [rec]


def test_csv_header_drift_is_an_error(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        csvio.CsvLog(path, m.EdgeTxRecord)


# ---------------------------------------------------------------- examples must stay valid
@pytest.mark.parametrize("name", ["experiment_stage0.yaml", "experiment_stage1.yaml",
                                  "experiment_stage2.yaml", "experiment_stage3.yaml"])
def test_example_configs_validate(name):
    cfg = m.load_experiment_config(EXAMPLES / name)
    assert cfg.stage == int(name[-6])


def test_example_annotation_validates():
    data = json.loads((EXAMPLES / "annotation_example.json").read_text(encoding="utf-8"))
    ann = m.EpisodeAnnotation.model_validate(data)
    assert ann.vocabulary_version == vocab.vocabulary_version()
    assert "room_sign" in ann.categories_at(150)


def test_stage0_example_expands():
    cfg = m.load_experiment_config(EXAMPLES / "experiment_stage0.yaml")
    n = sum(len(s.expand()) for s in cfg.stage0.sweeps)
    assert n == 4 + 4 + 3 + 4
