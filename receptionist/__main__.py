"""`python -m receptionist` starts the local server."""

from __future__ import annotations

import uvicorn

from .config import get_settings


def main() -> None:
    settings = get_settings()
    print(f"\n  AI receptionist test page:  http://localhost:{settings.port}\n")
    for engine, status in settings.engine_status().items():
        mark = "ready" if status["ready"] else "needs " + ", ".join(status["missing"])
        print(f"    {engine:<12} {mark}")
    if settings.mock:
        print("\n  MOCK=1: providers are simulated (beeps instead of a voice).")
    print()
    uvicorn.run("receptionist.server:app", host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
