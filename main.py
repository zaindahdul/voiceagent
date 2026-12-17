"""Entry point for hosting on Vercel, which looks for `app` in a root-level main.py.

Locally, run `python -m receptionist` instead.
"""

import os

# Hosted defaults (see receptionist/config.py): call logs go to the temp directory,
# and calls end cleanly just before the platform's connection limit.
os.environ.setdefault("HOSTED", "1")

from receptionist.server import app  # noqa: E402,F401
