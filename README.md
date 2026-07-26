# MLX Conversion Toolkit

This folder is a small, local library for converting LM Studio MLX model folders into safer variants.

Main use case:
- Remove unsupported modalities from a model folder
- Rewrite metadata and templates
- Repack remaining tensors into new shards
- Validate the result in LM Studio

## Why this exists

The source model here was multimodal, but the target runtime use is text-only. The toolkit makes that conversion repeatable and easy to inspect later.

It is also a reference for future updates, so the exact commands and paths are documented here.

## Repo Layout

All paths below are relative to this folder:

- `toolkit.py` - CLI entrypoint
- `cli.py` - argparse command wiring
- `commands.py` - `inspect`, `convert`, `validate`, `benchmark`
- `convert.py` - manifest-driven repack and rewrite logic
- `model_inspect.py` - modality and cache-support inspection
- `manifest.py` - manifest loader with JSON Schema validation
- `runtime_tools.py` - shared helpers for JSON, safetensors, and `lms`
- `exceptions.py` - typed exception hierarchy
- `manifest.schema.json` - manifest shape (Draft 2020-12)
- `manifest.example.json` - working example for Qwen3.5 text-only conversion

## Source And Target Paths

Example conversion used in this library:

- Source: `../lmstudio-community/Qwen3.5-9B-MLX-4bit`
- Target: `../lmstudio-community/Qwen3.5-9B-MLX-4bit-TextOnly`
- LM Studio model id: `qwen3.5-9b-mlx-textonly`

## What The Example Manifest Does

The example manifest removes the vision side of the model and keeps the text path:

- removes vision-related config keys
- removes tokenizer vision tokens and fields
- removes vision shard tensors
- rewrites the chat template to strip multimodal branches
- repacks only `language_model.` tensors
- runs validation load and benchmark after conversion

The manifest file is here:

- `manifest.example.json`

## Manifest Transform Types

| Transform | Purpose |
|-----------|---------|
| `remove_modality` | Remove vision/audio/video tensors and associated config files |
| `rewrite_template` | Strip multimodal branches from chat template |
| `rewrite_metadata` | Add/remove arbitrary keys in config/tokenizer configs |
| `repack_weights` | Keep only specified tensor prefixes (e.g., `language_model.`) |
| `validate_load` | Run `lms load` after conversion (deferred) |
| `benchmark_chat` | Run `lms chat --stats` after conversion (deferred) |

## Exact Commands

Run these from this folder:

```bash
uv run --with safetensors --with torch --with numpy --with jsonschema python toolkit.py inspect manifest.example.json
uv run --with safetensors --with torch --with numpy --with jsonschema python toolkit.py convert manifest.example.json --force
uv run --with safetensors --with torch --with numpy --with jsonschema python toolkit.py validate manifest.example.json
uv run --with safetensors --with torch --with numpy --with jsonschema python toolkit.py benchmark manifest.example.json
```

## What Each Command Means

- `inspect` reads the source model folder and reports tensors, shards, and modality signals
- `convert` creates the target folder from the manifest rules (includes deferred validation/benchmark)
- `validate` runs `lms load <model-id>` against the output model
- `benchmark` runs `lms chat <model-id> -p ... --stats -y`

## Key Features

- **Schema validation**: Manifests validated against `manifest.schema.json` on load
- **Auto prefix detection**: If `repack_weights.keep_prefixes` omitted, infers from weight map (e.g., `language_model.`)
- **Tokenizer.json support**: Copied as-is (many models use this instead of/in addition to `tokenizer_config.json`)
- **Generation config preserved**: `generation_config.json` copied without modification
- **Typed exceptions**: `SourceNotFoundError`, `TargetExistsError`, `ManifestError`, etc.
- **Audio/video detection**: Inspection distinguishes vision vs audio tensors and files

## Local Backend Fix For q8 Cache Reuse

There is a separate LM Studio backend issue outside this library.

Relevant vendored file (path changes per LM Studio version):

- `/Users/vivek/.lmstudio/extensions/backends/vendor/_amphibian/app-mlx-generate-mac26-arm64@31/lib/python3.11/site-packages/mlx_engine/cache_wrapper.py`

Current problem:

- BF16 stores a prompt checkpoint
- q8 previously skipped that checkpoint because of this gate:

```python
if self._draft_model is None and self._kv_cache_qtn_params["kv_bits"] is None:
```

Why that matters:

- Qwen3.5 hybrid caches need a checkpoint boundary to reuse shared prefixes
- when q8 skips checkpointing, cache reuse degrades and the prompt is recomputed
- symptom: `Prompt cache: using 0/... tokens from cache` on every request

Fix applied (edit `update_cache()` in `cache_wrapper.py`):

```python
checkpoint_prefix_len = None
# Only checkpoint the main-model path.
# Quantized KV cache should still be allowed to store a prompt checkpoint,
# otherwise hybrid caches cannot reuse the shared prefix on q8 models.
if self._draft_model is None:
    checkpoint_prefix_len = total_prompt_tokens - self._checkpoint_tail_tokens
    # Skip checkpoints that are already cached or would be empty.
    if checkpoint_prefix_len <= cached_tokens:
        checkpoint_prefix_len = None
    if checkpoint_prefix_len is not None and checkpoint_prefix_len <= 0:
        checkpoint_prefix_len = None
```

After applying the fix:
1. Fully quit LM Studio
2. Reopen LM Studio
3. Load the model and repeat the same prompt twice
4. The second request should show cached token reuse (e.g., `Prompt cache: using 11/12 tokens from cache`)

## Prompt Cache History Capacity

The prompt cache stores up to N snapshots for prefix reuse across turns. Default is 10, which at 32k context with q8 uses ~1.2 GB per snapshot (~12 GB total).

**To reduce memory**, edit `mlx_engine/model_kit/model_kit.py` where `CacheWrapper` is created:

```python
self.cache_wrapper = CacheWrapper(
    self.model,
    max_kv_size,
    kv_bits=kv_bits,
    kv_group_size=kv_group_size,
    quantized_kv_start=quantized_kv_start,
    chunk_size=prefill_step_size,
    history_capacity=6,  # Reduced from default 10
)
```

At 32k context q8:
- 10 snapshots = ~12 GB extra
- 6 snapshots = ~7 GB extra
- Each snapshot = active KV cache size (~1.2 GB)

Adjust based on your RAM budget and conversation length needs.

## Safety Notes

- This toolkit does not mutate the source model folder.
- The backend patch is local and can be overwritten by LM Studio updates.
- If an update rewrites the vendored backend, search for the checkpoint gate above and reapply the same logic.

## Dependencies

The scripts expect these runtime packages when run with `uv`:

- `safetensors`
- `torch`
- `numpy`
- `jsonschema` (for manifest validation)

## Reference Output

The expected output model folder for the example is:

- `../lmstudio-community/Qwen3.5-9B-MLX-4bit-TextOnly`
