"""Caminhos do projeto. Dados brutos podem ficar fora do repositório (variável RAW_DIR)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
RAW = Path(os.environ.get("RAW_DIR", DATA / "raw"))
