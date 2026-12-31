"""Guard: the kit must work with sockets blocked (stdlib, offline)."""
import os
import socket
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_no_network_needed(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)

    from survey_weighting.estimators import build_report
    from survey_weighting.generator import generate_population

    report = build_report(generate_population())
    assert set(report["cases"]) == {"observed", "mnar"}


def test_no_third_party_imports():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    allowed = {"argparse", "json", "os", "sys", "random", "io", "contextlib"}
    for dirpath, _dirs, files in os.walk(os.path.join(root, "survey_weighting")):
        for name in files:
            if not name.endswith(".py"):
                continue
            with open(os.path.join(dirpath, name)) as fh:
                for line in fh:
                    line = line.strip()
                    if line.startswith(("import ", "from ")):
                        token = line.split()[1]
                        if token.startswith("."):
                            continue  # relative import inside the package
                        module = token.split(".")[0]
                        assert module in allowed or module.startswith("survey_weighting") or module == "__future__", (
                            f"unexpected import {module!r} in {name}"
                        )
