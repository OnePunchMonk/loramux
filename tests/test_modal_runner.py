"""Test remote failure handling without importing Modal or provisioning resources."""
import ast
from pathlib import Path
import subprocess

import pytest


def _helper(name, namespace):
    tree = ast.parse((Path(__file__).parents[1] / "modal_app.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "modal_app.py", "exec"), namespace)
    return namespace[name]


def test_failed_remote_bench_persists_and_propagates():
    events = []
    def fail(cmd):
        events.append("run")
        raise subprocess.CalledProcessError(7, cmd)
    class Volume:
        def reload(self):
            events.append("reload")
    fn = _helper("_run_bench", {"results_vol": Volume(), "_run": fail,
                              "_persist_results": lambda: events.append("persist")})
    with pytest.raises(subprocess.CalledProcessError):
        fn("bench.killtest", "run --only k1a")
    assert events == ["reload", "run", "persist"]
