import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("script", "expected_options"),
    [
        ("track_from_video.py", ("input_data", "--prediction_video")),
        ("src/train.py", ("--data_name", "--weights_path")),
        ("src/track.py", ("--dataset", "--tracker")),
        ("src/eval.py", ("--model_path", "--data_name")),
        ("src/predict.py", ("--model_path", "--data_path")),
    ],
)
def test_script_help(script, expected_options):
    project_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, script, "--help"],
        cwd=project_root,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
    for option in expected_options:
        assert option in result.stdout
