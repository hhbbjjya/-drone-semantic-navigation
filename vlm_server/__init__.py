"""vlm_server: desktop side (RTX 5070 Ti) of the 4G -> VLM experiments.

See vlm_server/TASK_vlm_server.md. Every CLI runs from the repo root as
``python -m vlm_server.<module>``.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
DEFAULT_DATA_ROOT = REPO_ROOT / "data"
