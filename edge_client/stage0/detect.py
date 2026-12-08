"""Detectors for Stage 0 (TASK E2). Swappable behind the :class:`Detector` protocol.

* :class:`YoloeDetector` — open-vocabulary YOLOE (Ultralytics), classes set from
  ``dsn_protocol.vocab.yoloe_prompts()``. Backends: ``tensorrt`` (engine exported on
  THIS Nano) or ``pytorch``. **UNVERIFIED**: torch/ultralytics were not installed when
  this was written, so this class has never been executed. See README_edge.md.
* :class:`DisabledDetector` — explicit ``detector.kind: none``: every frame gets
  ``detections: null`` and the report says backend ``none``. Never chosen silently.
* Tests use a fake detector from ``edge_client/tests``.

Export CLI (UNVERIFIED, needs torch + ultralytics):

    python -m edge_client.stage0.detect --export --extract-config edge_client/configs/extract_default.yaml

If the export fails, set ``detector.backend: pytorch`` in the extract config; the
actual backend is written to signals_report.json ``detector.backend``.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from dsn_protocol import Detection
from dsn_protocol.vocab import vocab_ids, vocabulary_version, yoloe_prompts

from edge_client.runinfo import REPO_ROOT
from edge_client.stage0.params import DetectorParams, load_extract_params

log = logging.getLogger("edge_client.stage0.detect")


class DetectorUnavailable(RuntimeError):
    """The configured detector cannot run here; the message says how to fix it."""


@runtime_checkable
class Detector(Protocol):
    mock: bool

    def describe(self) -> dict[str, Any]:
        """Model file, backend, input size, prompts — goes into SignalsReport.detector."""
        ...

    def detect(self, bgr: np.ndarray) -> Optional[list[Detection]]:
        """Boxes in source pixels (xyxy), vocabulary ids; None = detector not run."""
        ...


def ordered_prompts() -> tuple[list[str], list[str]]:
    """(vocab ids, prompts) in vocabulary.json order; class index i <-> ids[i]."""
    prompts = yoloe_prompts()
    ids = vocab_ids()
    texts = [prompts[i] for i in ids]
    if len(set(texts)) != len(texts):
        raise ValueError("yoloe_prompt values in vocabulary.json must be unique")
    return ids, texts


def _repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


class DisabledDetector:
    mock = False

    def describe(self) -> dict[str, Any]:
        return {"backend": "none", "model_file": None, "imgsz": None, "prompts": None,
                "note": "detector explicitly disabled (detector.kind: none); detections are null"}

    def detect(self, bgr: np.ndarray) -> Optional[list[Detection]]:
        return None


class YoloeDetector:
    """UNVERIFIED (never executed on this machine; torch/ultralytics missing at write time)."""

    mock = False

    def __init__(self, p: DetectorParams):
        self.p = p
        self.ids, self.texts = ordered_prompts()
        try:
            import ultralytics  # noqa: PLC0415
            from ultralytics import YOLO, YOLOE  # noqa: PLC0415
        except ImportError as e:
            raise DetectorUnavailable(
                f"ultralytics cannot be imported ({e}). Install torch for this JetPack first, then "
                "`pip install ultralytics --no-deps` and its missing deps one by one (README_edge.md). "
                "Or set detector.kind: none in the extract config to run without detections (explicit)."
            ) from e
        self._ultralytics_version = getattr(ultralytics, "__version__", None)
        if p.backend == "tensorrt":
            assert p.engine is not None
            engine = _repo_path(p.engine)
            if not engine.exists():
                raise DetectorUnavailable(
                    f"TensorRT engine {engine} not found. Export it on THIS Nano: "
                    "python -m edge_client.stage0.detect --export; if the export fails, set detector.backend: pytorch."
                )
            self.model_file = engine
            self.model = YOLO(str(engine), task="segment")
            names = getattr(self.model, "names", None)
            if names:  # names are stored in the engine metadata at export time
                got = [names[i] for i in range(len(names))]
                if got != self.texts:
                    raise DetectorUnavailable(
                        f"engine class names {got} != current vocabulary prompts {self.texts}; re-export the engine"
                    )
        else:
            weights = _repo_path(p.model)
            self.model_file = weights
            self.model = YOLOE(str(weights) if weights.exists() else p.model)
            self.model.set_classes(self.texts, self.model.get_text_pe(self.texts))
        self._check_cuda()

    @staticmethod
    def _check_cuda() -> None:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise DetectorUnavailable(
                "torch.cuda.is_available() is False: refusing to run YOLOE on the CPU silently. "
                "Install the NVIDIA Jetson torch wheel (README_edge.md) and rerun env_check."
            )

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.p.backend,
            "model_file": str(self.model_file.relative_to(REPO_ROOT)) if self.model_file.is_relative_to(REPO_ROOT)
            else str(self.model_file),
            "imgsz": self.p.imgsz,
            "half": self.p.half,
            "conf_store": self.p.conf_store,
            "prompts": dict(zip(self.ids, self.texts)),
            "vocabulary_version": vocabulary_version(),
            "ultralytics_version": self._ultralytics_version,
        }

    def detect(self, bgr: np.ndarray) -> Optional[list[Detection]]:
        res = self.model.predict(bgr, conf=self.p.conf_store, imgsz=self.p.imgsz, half=self.p.half,
                                 device=self.p.device, verbose=False)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        h, w = bgr.shape[:2]
        out = []
        for (x0, y0, x1, y1), c, k in zip(xyxy, conf, cls):
            out.append(Detection(category=self.ids[k], conf=float(min(max(c, 0.0), 1.0)),
                                 xyxy=(float(max(0, x0)), float(max(0, y0)), float(min(w, x1)), float(min(h, y1)))))
        return out


def build_detector(p: DetectorParams) -> Detector:
    if p.kind == "none":
        log.warning("DETECTOR DISABLED (detector.kind: none): detections will be null; "
                    "yolo/stereo_hybrid selection will refuse to run on these signals")
        return DisabledDetector()
    return YoloeDetector(p)


def export_engine(p: DetectorParams) -> Path:
    """UNVERIFIED. Set the vocabulary classes on the PyTorch model and export a TensorRT engine."""
    from ultralytics import YOLOE  # noqa: PLC0415

    if not p.engine:
        raise ValueError("detector.engine must name the output .engine path")
    ids, texts = ordered_prompts()
    weights = _repo_path(p.model)
    model = YOLOE(str(weights) if weights.exists() else p.model)
    model.set_classes(texts, model.get_text_pe(texts))
    produced = Path(model.export(format="engine", imgsz=p.imgsz, half=p.half, device=p.device))
    target = _repo_path(p.engine)
    target.parent.mkdir(parents=True, exist_ok=True)
    if produced.resolve() != target.resolve():
        produced.replace(target)
    log.info("exported %s for classes %s", target, ids)
    return target


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m edge_client.stage0.detect",
                                 description="YOLOE helper: export the TensorRT engine for the vocabulary (UNVERIFIED).")
    ap.add_argument("--export", action="store_true", help="export detector.engine from detector.model")
    ap.add_argument("--extract-config", type=Path, help="default: edge_client/configs/extract_default.yaml")
    ap.add_argument("--image", type=Path, help="run the configured detector on one image and print the boxes")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    params = load_extract_params(args.extract_config).detector
    if args.export:
        try:
            export_engine(params)
        except Exception as e:  # noqa: BLE001 - report any export failure with the fix
            log.error("TensorRT export failed: %s. Set detector.backend: pytorch to use PyTorch inference "
                      "(it will be recorded as the backend in signals_report.json).", e)
            return 1
    if args.image:
        import cv2  # noqa: PLC0415

        img = cv2.imread(str(args.image))
        if img is None:
            log.error("cannot read %s", args.image)
            return 2
        det = build_detector(params)
        for d in det.detect(img) or []:
            print(d.model_dump_json())
    if not args.export and not args.image:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
