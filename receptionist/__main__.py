"""`python -m receptionist` starts the local server and opens the test page.

Only the standard library is imported at the top of this file. Everything the
server needs is checked first, so starting it with the wrong Python (one without
the project's packages) is fixed or explained here, not left as a traceback
printed underneath a link that does not work.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# What requirements.txt installs, as {name to import: name to install}.
REQUIRED = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "websockets": "websockets",
    "dotenv": "python-dotenv",
    "openai": "openai",
    "anthropic": "anthropic",
}
ENGINE_NAMES = {"live": "GPT-Live", "live-claude": "GPT-Live + Claude", "cascade": "Cascade"}
# Set on the copy started inside .venv, so a broken .venv is reported instead of retried forever.
RELAUNCHED = "RECEPTIONIST_RELAUNCHED"


def missing_packages() -> list[str]:
    """Packages from requirements.txt that the running Python cannot import."""
    return [package for module, package in REQUIRED.items() if importlib.util.find_spec(module) is None]


def project_venv_python() -> Path | None:
    """The interpreter of the project's own `.venv`, when there is one."""
    for candidate in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    return None


def listening(host: str, port: int) -> bool:
    """True when something already answers on the port the server wants."""
    target = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
    try:
        with socket.create_connection((target, port), timeout=0.5):
            return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m receptionist", description="Run the AI receptionist test bench.")
    parser.add_argument("--mock", action="store_true", help="no API keys needed: simulated providers, beeps instead of a voice")
    parser.add_argument("--port", type=int, help="port to serve on (default 8000, or PORT in .env)")
    parser.add_argument("--no-browser", action="store_true", help="do not open the page in the browser")
    args = parser.parse_args(argv)

    missing = missing_packages()
    if missing:
        venv = project_venv_python()
        if venv and not os.environ.get(RELAUNCHED) and not _running_in(venv):
            _say(f"This Python is missing {', '.join(missing)}. Starting with the project's .venv instead.")
            return _run([str(venv), "-m", "receptionist", *argv])
        _explain_missing(missing, venv)
        return 1

    # Settings are read from the environment the first time they are asked for.
    if args.mock:
        os.environ["MOCK"] = "1"
    if args.port:
        os.environ["PORT"] = str(args.port)
    from .config import get_settings

    settings = get_settings()
    url = f"http://localhost:{settings.port}"
    if listening(settings.host, settings.port):
        _say(
            f"Port {settings.port} is already in use, most likely by a copy of this server that is still running.",
            f"Open {url}, or start this one on another port:  python -m receptionist --port {settings.port + 1}",
        )
        return 1

    import uvicorn

    from .server import app

    _announce(settings, url)
    if not args.no_browser and sys.stdout.isatty():
        threading.Thread(target=_open_when_up, args=(settings.host, settings.port, url), daemon=True).start()
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")
    return 0


def _announce(settings, url: str) -> None:
    # Only what the page offers (ENGINES in config.py), so a key for something else is not asked for.
    status = {engine: state for engine, state in settings.engine_status().items() if engine in settings.offered_engines}
    lines = [f"AI receptionist test bench:  {url}", ""]
    if settings.mock:
        lines.append("Mock mode: providers are simulated (beeps instead of a voice).")
    else:
        for engine, state in status.items():
            mark = "ready" if state["ready"] else "needs " + ", ".join(state["missing"])
            lines.append(f"  {ENGINE_NAMES.get(engine, engine):<19}{mark}")
        if not any(state["ready"] for state in status.values()):
            lines.append("")
            lines.append("No call can be placed yet: add what is missing to .env and restart,")
            lines.append("or try the page with no keys:  python -m receptionist --mock")
    lines.append("")
    lines.append("Press Ctrl+C to stop.")
    _say(*lines)


def _open_when_up(host: str, port: int, url: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if listening(host, port):
            webbrowser.open(url)
            return
        time.sleep(0.2)


def _running_in(venv_python: Path) -> bool:
    return Path(sys.prefix).resolve() == venv_python.parent.parent.resolve()


def _run(command: list[str]) -> int:
    child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, RELAUNCHED: "1"})
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue  # Ctrl+C reaches the child as well: wait for it to shut down


def _explain_missing(missing: list[str], venv: Path | None) -> None:
    venv_python = ".venv\\Scripts\\python" if os.name == "nt" else ".venv/bin/python"
    steps = [f"    {venv_python} -m pip install -r requirements.txt"]
    if not venv:
        steps.insert(0, "    python -m venv .venv")
    _say(
        f"Can't start: {'the project .venv' if venv else 'this Python'} is missing {', '.join(missing)}.",
        "",
        "Install what the server needs, from the project folder:",
        *steps,
        "then run  python -m receptionist  again.",
    )


def _say(*lines: str) -> None:
    print("\n" + "\n".join("  " + line if line else "" for line in lines) + "\n", flush=True)


if __name__ == "__main__":
    sys.exit(main())
