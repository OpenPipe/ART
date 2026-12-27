import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("suppress_warnings", ["0", "1"])
def test_core_model_import_with_litellm_warning_setting(suppress_warnings: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from art import TrainableModel; "
            "from art.utils.output_dirs import get_model_dir; "
            "model = TrainableModel(name='model', run_name='run', project='project', base_model='test/model'); "
            "assert get_model_dir(model, 'root') == 'root/project/models/run'",
        ],
        env={
            **os.environ,
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "SUPPRESS_LITELLM_SERIALIZATION_WARNINGS": suppress_warnings,
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
