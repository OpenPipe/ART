## uv package manager by default

This project uses the `uv` package manager.

- To add a dependency, run `uv add <package>`.
- To run a script, run `uv run <script>`.
- To examine dependencies, consult the `pyproject.toml` file.

## Testing

- Always run tests before committing. The test command is `uv run prek run --all-files`.

## Megatron model support & shared trainer runtime

- **Preserve existing model contracts on shared handlers**: Handlers like `qwen3_moe`, `qwen3_5`, and `nemotron_h` serve multiple models and callers (`per_expert`, partial `target_modules` subsets, stock vLLM / Serverless Inference). Keep existing default `ModelSupportSpec.default_target_modules` and `per_expert` export formats working unless explicitly removing a model; gate new wire formats (e.g. `shared_outer` 3D `w1`/`w2`) on opt-in config or the new model spec.
- **Audit all callers of shared runtime modules**: Before finalizing edits to `routed_experts.py`, `trainer_rank/_impl.py`, `lora.py`, `lora_publish.py`, `adapter_export.py`, or `vision.py`, search for callers in both ART and `coreweave/serverless-training`. For example, `stark/src/stark/trainer/wave_engine.py` imports `prepare_routes` directly. Check interactions with sibling models — including looped models (`inkling2`, e.g. `art_num_route_layers`), batch grouping keys (`_group_active_request_indices`), and partial PP stages.
- **Do not rely on `SKIPPED` Megatron tests**: Never open or update a PR when newly added or modified `megatron`-gated unit tests were only skipped locally (e.g. on macOS without `megatron`). Run the affected tests plus cross-model suites (`test_trainer_rank_routed_experts.py`, `test_lora_layouts.py`, `test_trainer_rank_lora_export_config.py`, `test_model_support_import_boundary.py`) inside `megatron_runtime/.venv` before pushing.

## Releases

- If asked to help with a release, refer to the checklist in CONTRIBUTING.md. Be sure to first share a draft of the release notes with the user before actually publishing the release to GitHub.
- To trigger the release workflow via GitHub CLI: `gh workflow run create-draft-release.yml --field version_type=patch` (use `minor` or `major` instead of `patch` as needed)

## Documentation

- All documentation is in the `docs` directory. Pages are in `docs/src/content/docs`.
- Use Node.js 22.12+ and pnpm. Run `pnpm install --frozen-lockfile` and `pnpm build` from `docs/` to validate changes.
- If you add a new page, be sure to add it to the sidebar in `docs/src/navigation.ts`.
- If you move a page, be sure to update the sidebar in `docs/src/navigation.ts` and check for any broken links.

### Adding images

- Add images to the `docs/public/images` directory
- If the image is a png, first convert it to webp using `magick <input.png> <output.webp>`. Do not include the original png in the repo.
- Use the `<Frame>` tag to add images with captions as seen in the page `checkpoint-forking.mdx`.

### Adding notes

- Add notes using the `<Note>` tag as seen in the page `ruler.mdx`
