"""Keyframe selection strategies (TASK E3). Pure functions over cached FrameSignals.

    select(signals, params, fps) -> list[int]

Common rules (every strategy):
* frame 0 is always selected;
* a frame closer than ``min_gap_s`` to the previous keyframe is never selected;
* a frame whose gap to the previous keyframe is >= ``max_gap_s`` is selected
  (">=" so that no gap ever exceeds max_gap_s);
* otherwise the strategy's own trigger decides.
Gaps are measured in frames / fps. ``min_gap_s`` defaults to 0, ``max_gap_s`` to none.

Triggers:
* fixed: gap >= interval_s.
* motion: sum of ``motion.mean_disp_px`` over the frames after the previous keyframe
  (up to and including this one) >= disp_threshold_px. Null displacements count as 0
  (and are counted in the stats).
* yolo: using boxes with conf >= conf_min only, compared with the previous keyframe:
  a category appears that the keyframe did not have, or some category's total box
  area changes by a relative amount >= novelty (|a - a_kf| / a_kf; a category that
  disappears has relative change 1). Box area as a fraction of the frame equals the
  pixel area divided by a constant, so the relative change is computed on pixel areas.
* stereo_hybrid: if this frame's stereo valid_ratio >= valid_ratio_min, the L1
  distance between its open_ratio_lcr and the reference's >= open_space_delta; or the
  yolo trigger. Reference = open_ratio_lcr of the most recent keyframe that itself had
  valid stereo (none yet -> stereo trigger cannot fire). Regions that are null in
  either vector are skipped in the L1 sum. Frames with low/no stereo use only the yolo
  trigger and are counted in ``n_low_valid``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from dsn_protocol import FrameSignals, Strategy
from dsn_protocol.models import STRATEGY_PARAMS, _check_strategy_params

EPS = 1e-9

# The main threshold searched in budget mode, and whether a larger value selects fewer frames.
BUDGET_PARAM = {"fixed": "interval_s", "motion": "disp_threshold_px", "yolo": "novelty", "stereo_hybrid": "novelty"}


class SelectionError(ValueError):
    """Signals cannot support the requested strategy (e.g. detector was not run)."""


@dataclass
class SelectionStats:
    n_forced_max_gap: int = 0
    n_blocked_min_gap: int = 0
    n_null_motion: int = 0
    n_low_valid: int = 0  # stereo_hybrid: frames where only the yolo trigger was used
    n_stereo_trigger: int = 0
    n_yolo_trigger: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "extra"}
        d.update(self.extra)
        return d


def _areas(sig: FrameSignals, conf_min: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for d in sig.detections or []:
        if d.conf >= conf_min:
            x0, y0, x1, y1 = d.xyxy
            out[d.category] = out.get(d.category, 0.0) + max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return out


def yolo_novel(cur: dict[str, float], ref: dict[str, float], novelty: float) -> bool:
    if set(cur) - set(ref):
        return True
    for cat, a_ref in ref.items():
        a = cur.get(cat, 0.0)
        rel = abs(a - a_ref) / a_ref if a_ref > 0 else (0.0 if a == 0 else float("inf"))
        if rel >= novelty - EPS:
            return True
    return False


def open_l1(a: tuple[Optional[float], ...], b: tuple[Optional[float], ...]) -> Optional[float]:
    terms = [abs(x - y) for x, y in zip(a, b) if x is not None and y is not None]
    return sum(terms) if terms else None


def _stereo_ok(sig: FrameSignals, valid_ratio_min: float) -> bool:
    return sig.stereo is not None and sig.stereo.valid_ratio >= valid_ratio_min


def check_signals(strategy: str, signals: list[FrameSignals]) -> None:
    if strategy in ("yolo", "stereo_hybrid") and all(s.detections is None for s in signals):
        raise SelectionError(f"strategy {strategy!r} needs detections, but the detector was not run on these signals")
    if strategy == "stereo_hybrid" and all(s.stereo is None for s in signals):
        raise SelectionError("strategy 'stereo_hybrid' needs stereo signals, but none were computed (no calibration?)")
    if strategy == "motion" and all(s.motion is None for s in signals):
        raise SelectionError("strategy 'motion' needs motion signals, but none were computed")


def select_with_stats(
    strategy: str, signals: list[FrameSignals], params: dict[str, Any], fps: float
) -> tuple[list[int], SelectionStats]:
    strategy = Strategy(strategy).value
    _check_strategy_params(strategy, params)
    missing = STRATEGY_PARAMS[strategy] - set(params)
    if missing:
        raise ValueError(f"strategy {strategy!r} missing parameter(s) {sorted(missing)}")
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if [s.frame_idx for s in signals] != list(range(len(signals))):
        raise ValueError("signals must be the complete episode, ordered by frame_idx from 0")
    if not signals:
        return [], SelectionStats()
    check_signals(strategy, signals)

    min_gap = float(params.get("min_gap_s", 0.0) or 0.0)
    max_gap = params.get("max_gap_s")
    max_gap = float(max_gap) if max_gap is not None else None
    conf_min = float(params.get("conf_min", 0.0))
    stats = SelectionStats()

    trigger: Callable[[int, int, FrameSignals], bool]
    cum_disp = 0.0
    stereo_ref: Optional[tuple[Optional[float], ...]] = None
    kf_areas: dict[str, float] = {}

    if strategy == "fixed":
        interval = float(params["interval_s"])

        def trigger(i: int, last: int, s: FrameSignals) -> bool:
            return (i - last) / fps >= interval - EPS

    elif strategy == "motion":
        thr = float(params["disp_threshold_px"])

        def trigger(i: int, last: int, s: FrameSignals) -> bool:
            return cum_disp >= thr - EPS

    elif strategy == "yolo":
        nov = float(params["novelty"])

        def trigger(i: int, last: int, s: FrameSignals) -> bool:
            hit = yolo_novel(_areas(s, conf_min), kf_areas, nov)
            stats.n_yolo_trigger += hit
            return hit

    else:  # stereo_hybrid
        nov = float(params["novelty"])
        delta = float(params["open_space_delta"])
        vmin = float(params["valid_ratio_min"])

        def trigger(i: int, last: int, s: FrameSignals) -> bool:
            if _stereo_ok(s, vmin) and stereo_ref is not None:
                assert s.stereo is not None
                dist = open_l1(s.stereo.open_ratio_lcr, stereo_ref)
                if dist is not None and dist >= delta - EPS:
                    stats.n_stereo_trigger += 1
                    return True
            hit = yolo_novel(_areas(s, conf_min), kf_areas, nov)
            stats.n_yolo_trigger += hit
            return hit

    def on_keyframe(s: FrameSignals) -> None:
        nonlocal cum_disp, stereo_ref, kf_areas
        cum_disp = 0.0
        kf_areas = _areas(s, conf_min)
        if strategy == "stereo_hybrid" and _stereo_ok(s, float(params["valid_ratio_min"])):
            assert s.stereo is not None
            stereo_ref = s.stereo.open_ratio_lcr

    frames = [0]
    on_keyframe(signals[0])
    last = 0
    for i in range(1, len(signals)):
        s = signals[i]
        if strategy == "motion":
            if s.motion is None or s.motion.mean_disp_px is None:
                stats.n_null_motion += 1
            else:
                cum_disp += s.motion.mean_disp_px
        if strategy == "stereo_hybrid" and not _stereo_ok(s, float(params["valid_ratio_min"])):
            stats.n_low_valid += 1
        gap = (i - last) / fps
        if gap < min_gap - EPS:
            stats.n_blocked_min_gap += 1
            continue
        if max_gap is not None and gap >= max_gap - EPS:
            stats.n_forced_max_gap += 1
            chosen = True
        else:
            chosen = trigger(i, last, s)
        if chosen:
            frames.append(i)
            last = i
            on_keyframe(s)
    return frames, stats


def select(signals: list[FrameSignals], params: dict[str, Any], fps: float, *, strategy: str) -> list[int]:
    """Unified interface. ``params`` may only hold STRATEGY_PARAMS names (they are hashed into
    selection_id), so the strategy is a keyword argument; ``SELECTORS[strategy]`` gives the
    exact ``select(signals, params, fps)`` signature from the TASK."""
    return select_with_stats(strategy, signals, params, fps)[0]


def make_selector(strategy: str) -> Callable[[list[FrameSignals], dict[str, Any], float], list[int]]:
    """``select(signals, params, fps) -> list[int]`` bound to one strategy (the TASK interface)."""

    def _sel(signals: list[FrameSignals], params: dict[str, Any], fps: float) -> list[int]:
        return select_with_stats(strategy, signals, params, fps)[0]

    _sel.__name__ = f"select_{strategy}"
    return _sel


SELECTORS = {s: make_selector(s) for s in STRATEGY_PARAMS}


# --------------------------------------------------------------------------- #
# Budget mode
# --------------------------------------------------------------------------- #
@dataclass
class BudgetResult:
    params: dict[str, Any]
    n_frames: int
    target: int
    iterations: int
    exact: bool


def _round_sig(x: float, digits: int = 6) -> float:
    return float(f"{x:.{digits}g}")


def budget_search(
    strategy: str,
    signals: list[FrameSignals],
    base_params: dict[str, Any],
    fps: float,
    target: int,
    max_iter: int = 60,
) -> BudgetResult:
    """Bisect the strategy's main threshold so the selection size is closest to ``target``.

    Larger threshold -> fewer frames (monotone for fixed/motion; approximately for
    novelty because min/max gaps interact). The best value seen is returned; ties
    prefer the larger threshold (fewer frames). Thresholds are rounded to 6
    significant digits and the count is recomputed with the rounded value.
    """
    name = BUDGET_PARAM[strategy]
    if target <= 0:
        raise ValueError("target must be > 0")

    def count(v: float) -> int:
        return len(select_with_stats(strategy, signals, {**base_params, name: v}, fps)[0])

    n_total = len(signals)
    if strategy == "fixed":
        lo, hi = 1.0 / fps, max(n_total / fps, 1.0 / fps)
    elif strategy == "motion":
        tot = sum(s.motion.mean_disp_px for s in signals if s.motion and s.motion.mean_disp_px)
        lo, hi = 0.0, max(tot, 1.0) + 1.0
    else:
        lo, hi = 0.0, 1.0
        it = 0
        while count(hi) > target and it < 30:  # grow until the target is bracketed
            hi *= 2.0
            it += 1

    best: Optional[tuple[int, float, int]] = None  # (|n - target|, -v, n)

    def consider(v: float) -> int:
        nonlocal best
        v = _round_sig(v)
        n = count(v)
        key = (abs(n - target), -v, n)
        if best is None or key < best:
            best = key
        return n

    consider(lo)
    consider(hi)
    it = 0
    for it in range(1, max_iter + 1):
        mid = (lo + hi) / 2.0
        n = consider(mid)
        if n == target:
            break
        if n > target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-9 * max(1.0, hi):
            break
    assert best is not None
    v = -best[1]
    return BudgetResult(params={**base_params, name: v}, n_frames=best[2], target=target, iterations=it,
                        exact=best[0] == 0)
