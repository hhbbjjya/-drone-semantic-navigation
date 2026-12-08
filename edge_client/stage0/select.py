"""Stage 0 keyframe selection (TASK E3): reads cached signals only, never recomputes them.

    python -m edge_client.stage0.select --config common/examples/experiment_stage0.yaml

For every episode in the config:
* every parameter combination of every sweep (SelectionSweep.expand()) -> one
  SelectionResult at data/selections/<episode>/<selection_id>.json;
* budget mode: for every target in ``target_frames`` and every sweep, the main
  threshold (fixed: interval_s, motion: disp_threshold_px, yolo/stereo_hybrid: novelty)
  is bisected for each combination of the sweep's other grid values;
* data/selections/<episode>/sweep_summary.csv with
  selection_id, strategy, params, n_frames, frames_per_min, budget_target.
One stage-0 RunManifest per execution.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from dsn_protocol import (
    FrameSignals,
    SelectionResult,
    SignalsReport,
    Strategy,
    load_experiment_config,
    make_selection_id,
    new_run_id,
)
from dsn_protocol.models import SelectionSweep, canonical_json

from edge_client.runinfo import build_manifest, git_state, host_info, resolve_data_root, write_json_atomic, write_manifest
from edge_client.stage0.strategies import BUDGET_PARAM, SelectionError, budget_search, select_with_stats

log = logging.getLogger("edge_client.stage0.select")

SUMMARY_COLUMNS = ["selection_id", "strategy", "params", "n_frames", "frames_per_min", "budget_target"]


def load_signals(data_root: Path, episode_id: str) -> tuple[SignalsReport, list[FrameSignals]]:
    d = data_root / "signals" / episode_id
    rp, sp = d / "signals_report.json", d / "signals.jsonl"
    if not rp.exists() or not sp.exists():
        raise FileNotFoundError(f"signals for {episode_id} not found in {d}; run python -m edge_client.stage0.extract first")
    report = SignalsReport.model_validate_json(rp.read_text(encoding="utf-8"))
    with open(sp, encoding="utf-8") as f:
        sigs = [FrameSignals.model_validate_json(line) for line in f if line.strip()]
    if len(sigs) != report.n_frames or [s.frame_idx for s in sigs] != list(range(report.n_frames)):
        raise ValueError(f"{sp}: {len(sigs)} lines / frame order do not match signals_report n_frames={report.n_frames}")
    return report, sigs


def _other_grid_combos(sweep: SelectionSweep) -> list[dict[str, Any]]:
    """Expand the sweep with the budget parameter removed from the grid."""
    name = BUDGET_PARAM[sweep.strategy.value]
    grid = {k: v for k, v in sweep.grid.items() if k != name}
    common = {k: v for k, v in sweep.common.items() if k != name}
    return SelectionSweep(strategy=sweep.strategy, grid=grid, common=common).expand()


def make_result(report: SignalsReport, strategy: str, params: dict[str, Any], frames: list[int]) -> SelectionResult:
    sid = make_selection_id(strategy, params, report.signals_version)
    return SelectionResult(
        episode_id=report.episode_id,
        video_sha256=report.video_sha256,
        n_source_frames=report.n_frames,
        fps=report.fps,
        strategy=Strategy(strategy),
        params=params,
        signals_version=report.signals_version,
        selection_id=sid,
        frames=frames,
    )


def select_episode(
    episode_id: str,
    data_root: Path,
    sweeps: list[SelectionSweep],
    target_frames: list[int],
    skip_unavailable: bool = False,
) -> dict[str, Any]:
    report, sigs = load_signals(data_root, episode_id)
    out_dir = data_root / "selections" / episode_id
    out_dir.mkdir(parents=True, exist_ok=True)
    duration_min = report.n_frames / report.fps / 60.0
    rows: list[dict[str, Any]] = []
    stats_log: list[dict[str, Any]] = []
    skipped: list[str] = []

    def emit(strategy: str, params: dict[str, Any], frames: list[int], budget: Optional[int], stats: dict[str, Any]) -> None:
        res = make_result(report, strategy, params, frames)
        write_json_atomic(out_dir / f"{res.selection_id}.json", res.model_dump(mode="json"))
        rows.append({
            "selection_id": res.selection_id,
            "strategy": strategy,
            "params": canonical_json(params),
            "n_frames": len(frames),
            "frames_per_min": round(len(frames) / duration_min, 3) if duration_min > 0 else "",
            "budget_target": "" if budget is None else budget,
        })
        stats_log.append({"selection_id": res.selection_id, "strategy": strategy, "budget_target": budget, **stats})

    for sweep in sweeps:
        strategy = sweep.strategy.value
        try:
            for params in sweep.expand():
                frames, st = select_with_stats(strategy, sigs, params, report.fps)
                emit(strategy, params, frames, None, st.as_dict())
            for target in target_frames:
                for base in _other_grid_combos(sweep):
                    b = budget_search(strategy, sigs, base, report.fps, target)
                    frames, st = select_with_stats(strategy, sigs, b.params, report.fps)
                    if not b.exact:
                        log.warning("%s %s target %d: closest reachable is %d frames (%s=%s)", episode_id, strategy,
                                    target, b.n_frames, BUDGET_PARAM[strategy], b.params[BUDGET_PARAM[strategy]])
                    emit(strategy, b.params, frames, target,
                         {**st.as_dict(), "budget_exact": b.exact, "budget_iterations": b.iterations})
        except SelectionError as e:
            if not skip_unavailable:
                raise
            log.warning("SKIPPED strategy %s for %s: %s", strategy, episode_id, e)
            skipped.append(f"{strategy}: {e}")

    with open(out_dir / "sweep_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    low_valid = [s["n_low_valid"] for s in stats_log if s["strategy"] == "stereo_hybrid"]
    if low_valid:
        log.info("%s stereo_hybrid: %d frames had valid_ratio below valid_ratio_min (yolo trigger only)",
                 episode_id, max(low_valid))
    log.info("%s: %d selections -> %s", episode_id, len(rows), out_dir / "sweep_summary.csv")
    return {"episode_id": episode_id, "signals_version": report.signals_version, "n_selections": len(rows),
            "skipped": skipped, "stats": stats_log}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.stage0.select",
                                 description="Stage 0: keyframe selection sweeps + budget mode on cached signals.")
    ap.add_argument("--config", required=True, type=Path, help="stage-0 experiment YAML")
    ap.add_argument("--data-root", type=Path, help="default: <repo>/data")
    ap.add_argument("--skip-unavailable", action="store_true",
                    help="skip (and record) strategies the signals cannot support instead of failing")
    ap.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(message)s")

    cfg = load_experiment_config(args.config)
    if cfg.stage != 0 or cfg.stage0 is None:
        log.error("select needs a stage-0 config")
        return 2
    data_root = resolve_data_root(args.data_root)
    commit, dirty = git_state()
    run_id = new_run_id(0)
    manifest = build_manifest(run_id, cfg, host=host_info(), git=(commit, dirty), notes="E3 select: started")
    write_manifest(data_root, manifest)
    log.info("run %s", run_id)

    rc = 0
    results: list[dict[str, Any]] = []
    for ep in cfg.episodes:
        try:
            results.append(select_episode(ep, data_root, cfg.stage0.sweeps, cfg.stage0.target_frames,
                                          args.skip_unavailable))
        except (FileNotFoundError, ValueError) as e:
            log.error("%s: %s", ep, e)
            results.append({"episode_id": ep, "error": str(e)})
            rc = 1
    mock = False
    for ep in cfg.episodes:  # selections inherit mock-ness from the signals' detector
        rp = data_root / "signals" / ep / "signals_report.json"
        if rp.exists() and json.loads(rp.read_text(encoding="utf-8")).get("detector", {}).get("mock"):
            mock = True
    notes = {"tool": "edge_client.stage0.select", "skip_unavailable": args.skip_unavailable, "episodes": results}
    manifest = manifest.model_copy(update={"notes": json.dumps(notes, ensure_ascii=False), "mock": mock})
    write_manifest(data_root, manifest)
    if rc == 0:
        log.info("NEXT: sync Stage 0 outputs to the desktop: "
                 "rsync -av data/episodes data/signals data/selections <server>:<repo>/data/")
    return rc


if __name__ == "__main__":
    sys.exit(main())
