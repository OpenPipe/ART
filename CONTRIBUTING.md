## Contributing to ART

Clone the repository:

```bash
git clone https://github.com/OpenPipe/ART.git
cd ART
```

Install the dependencies:

```bash
uv sync --group dev
```

### Code Quality Checks (prek)

This project uses [prek](https://github.com/j178/prek) to run local checks (ruff, pyright, uv.lock sync, and unit tests). Before submitting a pull request, please ensure your code passes all quality checks:

```bash
# Install git hooks (optional but recommended)
uv run prek install

# Run all checks against all files (formatting, linting, typecheck, uv.lock, tests)
uv run prek run --all-files
```

You can also run individual hooks:

```bash
uv run prek run ruff
uv run prek run ruff-format
uv run prek run pyright
uv run prek run uv-lock-check
uv run prek run pytest
```

These checks are automatically run in CI for all pull requests. If your PR fails these checks, re-run the corresponding `prek` hook locally and commit any fixes.

### TrainerRank GPU Validation

GPU validation uses two H200s on free `cks-wb3` Kubernetes infrastructure by default.
Set the repository Actions variable `TRAINER_RANK_GPU_CONTEXT` to `ext-collab2`
to place required PR GPU jobs there instead; unset it to restore the default.
This selects infrastructure without reserving capacity or changing validation.
To select `ext-collab2` for a manual validation of a branch:

```bash
gh workflow run trainer-rank-gpu.yml --ref BRANCH -f context=ext-collab2
```

The manual input takes precedence over the repository variable. These are the
only supported contexts; there is no automatic fallback. The default
uses `CKS_WB3_KUBECONFIG`; `ext-collab2` uses the existing `GPU_IMAGE_KUBECONFIG`
secret and requires its `skypilot-workload` service account. The selected infrastructure
is recorded in the job's owner and result receipts. Source checks, time limits,
job-status validation, and teardown apply equally to both contexts.

To make a manual branch validation eligible for reuse when its PR becomes ready,
also pass `-f base_sha=EXACT_PR_BASE_SHA`. This records the base before GPU work.
The ready-for-review check verifies the same source, branch, base, workflow,
runtime input files, supported producer context, successful native and gate jobs,
artifact digest, and cleanup receipts for that run attempt. Either supported
context can qualify regardless of the current default. Missing or mismatched
evidence falls back to normal GPU validation. Existing PR-event reuse is unchanged.
Old manual artifacts and runs without `base_sha` cannot qualify retroactively.
Runtime input identity does not prove identical resolved images behind mutable
container tags; reuse retains the original run's qualification limits.

### CI uv Cache

The PR `prek` workflow uses a prebuilt full `uv` cache (stored as a GitHub release asset) to avoid rebuilding heavy dependencies on every run.

The cache is keyed by a fingerprint computed from `pyproject.toml`, `uv.lock`, the base Docker image, and the Python version. When dependencies change, the fingerprint changes and CI automatically rebuilds the cache using Docker Buildx and uploads it for future runs. The first CI run after a dependency change will be slower while the cache is built.

To manually rebuild the cache (e.g., if the automatic build fails), run:

```bash
bash scripts/ci/build_and_push_uv_cache.sh
```

This requires GitHub CLI authentication (`gh auth login`) and should be run in an environment compatible with CI (same base CUDA image/toolchain).

### Release Process

Configure the `pypi` and `gpu-image` GitHub environments for main only,
require independent review and prevent self-review. Bind the PyPI trusted
publisher to `pypi` and keep GPU image credentials in `gpu-image`.
For a manual PyPI retry, select main
and supply the version currently in `pyproject.toml`. The workflow builds
from that revision and does not accept artifacts from other workflow runs.

To create a new release:

1. **Review merged PRs since the last release**:
   - Go to the [pull requests page](https://github.com/OpenPipe/ART/pulls?q=is%3Apr+is%3Amerged+sort%3Aupdated-desc)
   - Review PRs merged since the last release to understand what changed
   - Note any breaking changes, new features, or important bug fixes

2. **Create a draft release**:
   - Go to [Actions](https://github.com/OpenPipe/ART/actions/workflows/create-draft-release.yml)
   - Click "Run workflow"
   - Select the version bump type:
     - `patch`: Bug fixes and minor changes (0.3.13 → 0.3.14)
     - `minor`: New features and non-breaking changes (0.3.13 → 0.4.0)  
     - `major`: Breaking changes (0.3.13 → 1.0.0)

3. **Edit the draft release notes**:
   - Go to the [releases page](https://github.com/OpenPipe/ART/releases)
   - Click "Edit" on the draft release
   - Add release highlights, breaking changes, and curated changelog
   - The auto-generated PR list provides a starting point, but manual curation improves clarity

4. **Finalize the release**:
   - Review and merge the automatically created release PR
   - This will automatically:
     - Create the git tag
     - Publish the curated release notes
     - Build and publish the package to PyPI

Then follow the GPU training instructions below.

### GPU Training (Local or Cloud VM)

Copy the `.env.example` file to `.env` and set the environment variables:

```bash
cp .env.example .env
```

Make sure you're on a machine with at least one H100 or A100-80GB GPU. Machines equipped with lower-end GPUs may work, but training will be slower.

If you're using a cloud VM, you can SSH into the machine using either VSCode or the command line.

### Connecting via Command Line

Simply run:

```bash
ssh art
```

### Connecting via VSCode

1. **Install the Remote-SSH extension on your local machine**

   - Open the extensions view by clicking on the Extensions icon in the Activity Bar on the left.
   - Search for **"Remote-SSH"** and install it.

2. **Configure default extensions for your remote host**

   - In your VSCode settings, find **"Remote.SSH: Default Extensions"**
   - Add the following extensions:
     - `ms-python.python`
     - `ms-toolsai.jupyter`
     - `eamodio.gitlens`
     - `charliermarsh.ruff`

3. **Connect to the host**

   - Open the command palette and run **"Remote-SSH: Connect to Host..."**
   - Select `art`

4. **Set up the host**

   - Click **"Open Folder"**
     - Select **"sky_workdir"**
     - Click **OK**

5. **Run a notebook**
   - Find `2048.ipynb` and run it!

### "2048" example

Now you can run the "2048" example in `/examples/2048/2048.ipynb`.

It has been tested with the `Qwen/Qwen2.5-14B-Instruct` model on a 1xH100 instance.

You can monitor training progress with Weights & Biases at https://wandb.ai/your-wandb-organization/agent-reinforcement-training.

You should see immediate improvement in `val/reward` after one step.

If you run into any issues, the training output is set to maximum verbosity. Copying the outputs such as the vLLM or torchtune logs, or copying/screenshotting the plotted packed tensors, may help me debug the issue.

### Cleaning Up

When you're done, you can tear down the cluster with:

```bash
uv run sky down art
```

### Adding Docs

We use Astro to build our public docs from this repository.

1. Open `docs/` and run `pnpm install --frozen-lockfile` with Node.js 22.12+.
2. Run `pnpm dev` to preview the docs locally.
3. Add a `.mdx` page under `docs/src/content/docs` with a title and description.
4. Add the page to `docs/src/navigation.ts` and put images in `docs/public/images`.
5. Run `pnpm build` to check the site and generate its Pagefind search index.
6. Verify the page in your browser and submit a PR.

The Docs workflow validates changes on PRs and deploys merges to `main` to the
CoreWeave Cloudflare Worker. See `docs/README.md` for deployment configuration.

When you're done, shut down your GPU instance (if using a cloud VM) or stop the local training process.
