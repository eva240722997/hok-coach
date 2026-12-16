from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("HOK_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "data"
INBOX = DATA / "inbox"
VIDEOS = DATA / "videos"
ASSETS = DATA / "assets"
KB = ROOT / "kb"
