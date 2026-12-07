import subprocess
from pathlib import Path


def test_completed_run_keeps_six_fields_and_shows_the_business_result_once():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        ["node", "tests/test_result_panel.mjs"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
