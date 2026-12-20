"""Vercel entrypoint: the web API (src/recommender/web.py). The static page is in public/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))  # the package is not installed on Vercel

from recommender.web import create_app  # noqa: E402

app = create_app()
