"""`python -m receptionist`: starting with the wrong Python is fixed or explained, never a traceback."""

from __future__ import annotations

import socket
from pathlib import Path

from receptionist import __main__ as launcher


def test_everything_the_server_imports_is_checked():
    # The suite itself runs on a complete install, so nothing may be reported missing here.
    assert launcher.missing_packages() == []


def test_missing_packages_are_explained_without_starting(monkeypatch, capsys):
    monkeypatch.delenv(launcher.RELAUNCHED, raising=False)
    monkeypatch.setattr(launcher, "missing_packages", lambda: ["fastapi", "openai"])
    monkeypatch.setattr(launcher, "project_venv_python", lambda: None)

    assert launcher.main([]) == 1

    out = capsys.readouterr().out
    assert "fastapi, openai" in out and "pip install -r requirements.txt" in out
    # The link must not be printed for a server that never started.
    assert "localhost" not in out


def test_falls_back_to_the_project_venv(monkeypatch, capsys):
    venv_python = Path("somewhere") / ".venv" / "Scripts" / "python.exe"
    started = []
    monkeypatch.delenv(launcher.RELAUNCHED, raising=False)
    monkeypatch.setattr(launcher, "missing_packages", lambda: ["fastapi"])
    monkeypatch.setattr(launcher, "project_venv_python", lambda: venv_python)
    monkeypatch.setattr(launcher, "_run", lambda command: started.append(command) or 0)

    assert launcher.main(["--mock"]) == 0

    assert started == [[str(venv_python), "-m", "receptionist", "--mock"]]
    assert ".venv" in capsys.readouterr().out


def test_a_broken_venv_is_reported_not_retried(monkeypatch, capsys):
    monkeypatch.setenv(launcher.RELAUNCHED, "1")
    monkeypatch.setattr(launcher, "missing_packages", lambda: ["fastapi"])
    monkeypatch.setattr(launcher, "project_venv_python", lambda: Path(".venv") / "bin" / "python")
    monkeypatch.setattr(launcher, "_run", lambda command: (_ for _ in ()).throw(AssertionError("relaunched again")))

    assert launcher.main([]) == 1
    assert "the project .venv is missing fastapi" in capsys.readouterr().out


def test_a_port_in_use_is_noticed():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        port = taken.getsockname()[1]
        assert launcher.listening("127.0.0.1", port)
    assert not launcher.listening("127.0.0.1", port)
