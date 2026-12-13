from pathlib import Path


def test_ready_for_review_reuse_has_stable_source_provenance() -> None:
    workflow = (
        Path(__file__).parents[2] / ".github/workflows/trainer-rank-gpu.yml"
    ).read_text()

    assert "github.event.action == 'ready_for_review'" in workflow
    assert "pull?.head?.repo?.full_name" in workflow
    assert "pull?.head?.ref" in workflow
    assert "pull?.head?.sha" in workflow
    assert "pull?.base?.sha" in workflow
    assert "identity.every(value =>" in workflow
    assert "typeof value === 'string' && value.length > 0" in workflow
    assert "run.head_repository?.full_name === pull.head.repo.full_name" in workflow
    assert "run.head_branch === pull.head.ref" in workflow
    assert "run.head_sha === pull.head.sha" in workflow
    assert "run.path === '.github/workflows/trainer-rank-gpu.yml'" in workflow
    assert "run.pull_requests" not in workflow


def test_ready_for_review_reuse_requires_exact_base_artifact_and_gpu_job() -> None:
    workflow = (
        Path(__file__).parents[2] / ".github/workflows/trainer-rank-gpu.yml"
    ).read_text()

    assert "job.name === 'Run on 2x H200' && job.conclusion === 'success'" in workflow
    assert "!artifact.expired" in workflow
    assert (
        "`trainer-rank-result-${run.id}-${run.run_attempt}-${pull.base.sha}`"
        in workflow
    )


def test_cpu_enclosure_probe_gates_gpu_and_failure_gate():
    import os
    import subprocess

    import yaml

    workflow = yaml.safe_load(
        (
            Path(__file__).parents[2] / ".github/workflows/trainer-rank-gpu.yml"
        ).read_text()
    )
    jobs = workflow["jobs"]
    probe = jobs["api-enclosure"]
    assert probe["runs-on"] == "ubuntu-latest" and "environment" not in probe
    assert probe["timeout-minutes"] == 3
    assert "api-enclosure" in jobs["validate"]["needs"]
    assert jobs["validate"]["env"]["SKYPILOT_DISABLE_LOCAL_API_SERVER"] == "1"
    gate = jobs["gate"]["steps"][0]["run"]
    # Even a previously reusable success must fail if the CPU enclosure fails.
    result = subprocess.run(
        ["bash", "-c", gate],
        env={
            **os.environ,
            "ENCLOSURE_RESULT": "failure",
            "CLASSIFY_RESULT": "success",
            "REQUIRED": "true",
            "REUSED": "true",
            "REUSED_RUN": "42",
            "RESULT": "success",
        },
        capture_output=True,
        timeout=5,
    )
    assert result.returncode == 1
    assert b"enclosure qualification failed" in result.stderr


def test_gpu_validation_classifies_megatron_runtime_paths(tmp_path: Path) -> None:
    import os
    import subprocess

    import yaml

    workflow = yaml.safe_load(
        (
            Path(__file__).parents[2] / ".github/workflows/trainer-rank-gpu.yml"
        ).read_text()
    )
    steps = workflow["jobs"]["classify"]["steps"]
    script = next(step["run"] for step in steps if step.get("id") == "changes")

    # Exercise the workflow's shell and grep dialect with only the Git diff faked.
    git = tmp_path / "git"
    git.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  cat-file) exit 0 ;;\n"
        '  diff) printf "%s\\n" "$CHANGED" ;;\n'
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    git.chmod(0o755)
    required = [
        "src/art/trainer_rank/_impl.py",
        "src/art/megatron/prefix_tree_state.py",
        "src/art/megatron/training/finalize_grads.py",
        "src/art/megatron/lora.py",
        "src/art/megatron/lm_head_lora.py",
        "src/art/megatron/selective_lm_head.py",
        "src/art/megatron/dsv41/lora.py",
        "src/art/megatron/inkling2/lora_vllm.py",
        "src/art/megatron/kernels/cute_grouped_lora_quack.py",
        "src/art/megatron/weights/lora_publish.py",
        "src/art/megatron/weights/adapter_export.py",
        "src/art/megatron/model_support/handlers/qwen4.py",
        "src/art/megatron/model_support/registry.py",
    ]
    unrelated = [
        "tests/unit/test_lm_head_lora.py",
        "src/art/megatron/model_support_tools/example.py",
        "src/art/megatron/flora.py",
        "src/art/megatron/qwen4/lora.py.bak",
        "src/art/megatron/weights/conversion_tasks.py",
        "src/art/other/lora.py",
    ]
    for label, critical in (("false", []), ("true", required)):
        output, summary = tmp_path / label, tmp_path / f"{label}.md"
        subprocess.run(
            ["bash", "-c", script],
            env={
                **os.environ,
                "PATH": f"{tmp_path}:{os.environ['PATH']}",
                "EVENT_NAME": "pull_request",
                "BASE_SHA": "base",
                "HEAD_SHA": "head",
                "CHANGED": "\n".join(unrelated + critical),
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(summary),
            },
            check=True,
            timeout=5,
        )
        assert f"required={label}" in output.read_text().splitlines()
        paths = summary.read_text().splitlines()
        assert set(paths).intersection(unrelated + required) == set(critical)
