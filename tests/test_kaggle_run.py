"""Every Kaggle notebook is valid Python, defines every name it uses, and runs real
modules with real arguments (a Stowaway session once failed with NameError)."""
import ast
import builtins
import importlib

from scripts.kaggle_run import FAMILIES, JOBS, notebook_source
from experiments.finetune import bases


def test_every_notebook_defines_what_it_uses():
    for job in JOBS:
        tree = ast.parse(notebook_source(job, "abc1234"))
        bound = {a.asname or a.name.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
        bound |= {t.id for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.For))
                  for t in ast.walk(n.targets[0] if isinstance(n, ast.Assign) else n.target)
                  if isinstance(t, ast.Name)}
        bound |= {t.id for n in ast.walk(tree) if isinstance(n, ast.comprehension)
                  for t in ast.walk(n.target) if isinstance(t, ast.Name)}
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        assert used <= bound | set(dir(builtins)), (job, used - bound)


def test_commands_name_real_modules_and_bases():
    families = bases()
    assert set(FAMILIES) == set(families)
    for job, spec in JOBS.items():
        for cmd in spec["commands"]:
            assert cmd[0] == "-m"
            importlib.import_module(cmd[1])
            if cmd[1] == "experiments.finetune":
                assert cmd[2] in families and cmd[3] in families[cmd[2]]
        for s in spec["sources"]:
            assert s in JOBS


def test_every_job_is_defined_before_the_command_line_runs():
    """The CLI dispatches at `if __name__ == "__main__":`; a job added below it exists on import but not
    on the command line (2026-11-28: `status` on the H16d jobs raised KeyError)."""
    import subprocess
    import sys
    from pathlib import Path
    from scripts import kaggle_run
    root = Path(kaggle_run.__file__).resolve().parent.parent
    code = ("import runpy, sys; sys.argv = ['kaggle_run', 'noop']\n"
            "g = runpy.run_path('scripts/kaggle_run.py', run_name='not_main')\n"
            "print(len(g['JOBS']))")
    n = int(subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True).stdout)
    src = (root / "scripts" / "kaggle_run.py").read_text(encoding="utf-8")
    after_main = src.split('\nif __name__ == "__main__":', 1)[1]
    assert "JOBS[" not in after_main and "GPU_ASSIGN[" not in after_main
    assert n == len(kaggle_run.JOBS)
