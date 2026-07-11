from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from typing import Any

from exceptions import ManifestError, SourceNotFoundError, TargetExistsError
from manifest import Manifest
from runtime_tools import hardlink_or_copy, read_json, require_runtime, strip_multimodal_template, tensor_nbytes_from_slice, write_json


def remove_tensor_keys(tokenizer: dict[str, Any], rules: dict[str, Any]) -> None:
    for key in rules.get("remove_tokenizer_keys", []):
        tokenizer.pop(key, None)
    ms = tokenizer.get("model_specific_special_tokens")
    if isinstance(ms, dict):
        for key in rules.get("remove_tokenizer_keys", []):
            ms.pop(key, None)
        if not ms:
            tokenizer.pop("model_specific_special_tokens", None)
    add = tokenizer.get("additional_special_tokens")
    if isinstance(add, list):
        tokenizer["additional_special_tokens"] = [x for x in add if x not in set(rules.get("remove_tokenizer_keys", []))]


def remove_config_keys(config: dict[str, Any], rules: dict[str, Any]) -> None:
    for key in rules.get("remove_config_keys", []):
        config.pop(key, None)


def apply_rewrite_metadata(data: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    for key in rules.get("remove_keys", []):
        data.pop(key, None)
    for key, value in rules.get("set_keys", {}).items():
        data[key] = value
    return data


def convert_manifest(manifest: Manifest, force: bool = False) -> dict[str, Any]:
    _, torch, safe_open = require_runtime()
    if not manifest.source.exists():
        raise SourceNotFoundError(f"source missing: {manifest.source}")
    if manifest.target.exists() and any(manifest.target.iterdir()) and not force:
        raise TargetExistsError(f"target exists and is not empty: {manifest.target} (use --force)")
    if manifest.target.exists() and force:
        shutil.rmtree(manifest.target)
    manifest.target.mkdir(parents=True, exist_ok=True)

    source_files = {p.name: p for p in manifest.source.iterdir() if p.is_file()}
    index_path = manifest.source / "model.safetensors.index.json"
    if not index_path.exists():
        raise ManifestError("missing model.safetensors.index.json")
    source_index = read_json(index_path)
    weight_map: dict[str, str] = source_index["weight_map"]

    removed_tensor_prefixes: list[str] = []
    removed_tensor_keys: list[str] = []
    keep_prefixes: list[str] = []
    rewrite_template = False
    remove_files: list[str] = []

    for transform in manifest.transforms:
        t = transform["type"]
        rules = transform.get("rules", {})
        if t == "remove_modality":
            removed_tensor_prefixes.extend(rules.get("remove_tensor_prefixes", []))
            removed_tensor_keys.extend(rules.get("remove_tensor_keys", []))
            remove_files.extend(transform.get("files", []))
            if transform.get("modality") == "vision":
                remove_files.extend(["processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"])
            elif transform.get("modality") == "audio":
                remove_files.extend(["preprocessor_config.json"])
            elif transform.get("modality") == "video":
                remove_files.extend(["video_preprocessor_config.json"])
        elif t == "rewrite_template":
            rewrite_template = True
        elif t == "rewrite_metadata":
            pass
        elif t == "repack_weights":
            keep_prefixes.extend(rules.get("keep_prefixes", []))
        elif t == "validate_load":
            # Deferred: run after conversion completes
            pass
        elif t == "benchmark_chat":
            # Deferred: run after conversion completes
            pass

    # Copy additional model files that should be preserved as-is
    for extra_file in ("tokenizer.json", "generation_config.json"):
        src = manifest.source / extra_file
        if src.exists():
            hardlink_or_copy(src, manifest.target / extra_file)

    for name in remove_files:
        path = manifest.target / name
        if path.exists():
            path.unlink()

    keep_copy = {
        name
        for name in source_files
        if not name.endswith(".safetensors") and name != "model.safetensors.index.json"
    }
    for name in keep_copy:
        hardlink_or_copy(source_files[name], manifest.target / name)

    # Copy tokenizer.json as-is if present (many models use this instead of/in addition to tokenizer_config.json)
    if (manifest.source / "tokenizer.json").exists():
        hardlink_or_copy(manifest.source / "tokenizer.json", manifest.target / "tokenizer.json")

    # Copy generation_config.json as-is if present
    if (manifest.source / "generation_config.json").exists():
        hardlink_or_copy(manifest.source / "generation_config.json", manifest.target / "generation_config.json")

    if (manifest.source / "config.json").exists():
        config = read_json(manifest.source / "config.json")
        for transform in manifest.transforms:
            if transform["type"] in {"remove_modality", "rewrite_metadata"}:
                remove_config_keys(config, transform.get("rules", {}))
                config = apply_rewrite_metadata(config, transform.get("rules", {}))
        write_json(manifest.target / "config.json", config, indent=4)

    if (manifest.source / "tokenizer_config.json").exists():
        tok = read_json(manifest.source / "tokenizer_config.json")
        for transform in manifest.transforms:
            if transform["type"] == "remove_modality":
                remove_tensor_keys(tok, transform.get("rules", {}))
                for key in transform.get("rules", {}).get("remove_tokenizer_fields", []):
                    tok.pop(key, None)
            if transform["type"] == "rewrite_metadata":
                tok = apply_rewrite_metadata(tok, transform.get("rules", {}))
        if rewrite_template and (manifest.source / "chat_template.jinja").exists():
            template = strip_multimodal_template((manifest.source / "chat_template.jinja").read_text())
            tok["chat_template"] = template
        write_json(manifest.target / "tokenizer_config.json", tok, indent=2)

    # tokenizer.json is handled separately above (copied as-is)

    if rewrite_template and (manifest.source / "chat_template.jinja").exists():
        template = strip_multimodal_template((manifest.source / "chat_template.jinja").read_text())
        (manifest.target / "chat_template.jinja").write_text(template)

    # Use manifest-specified keep_prefixes, or auto-detect from first layer type if not provided
    if not keep_prefixes:
        # Try to infer from weight_map keys
        first_key = next(iter(weight_map), "")
        if first_key:
            # Extract prefix up to first dot (e.g., "model." or "language_model.")
            inferred = first_key.split(".", 1)[0] + "."
            keep_prefixes = [inferred]
        else:
            keep_prefixes = ["language_model."]

    new_index_map: dict[str, str] = {}
    total_size = 0
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        shard_keys = [k for k, v in weight_map.items() if v == shard]
        kept_keys = [
            k for k in shard_keys
            if not any(k == x for x in removed_tensor_keys)
            and not any(k.startswith(p) for p in removed_tensor_prefixes)
            and any(k.startswith(p) for p in keep_prefixes)
        ]
        src_shard = manifest.source / shard
        dst_shard = manifest.target / shard
        if len(kept_keys) == len(shard_keys):
            hardlink_or_copy(src_shard, dst_shard)
            with safe_open(str(src_shard), framework="pt") as f:
                for key in shard_keys:
                    new_index_map[key] = shard
                    total_size += tensor_nbytes_from_slice(f.get_slice(key))
            continue

        entries: list[tuple[str, str, list[int], int]] = []
        with safe_open(str(src_shard), framework="pt") as f:
            for key in f.keys():
                if key not in kept_keys:
                    continue
                sl = f.get_slice(key)
                nbytes = tensor_nbytes_from_slice(sl)
                entries.append((key, sl.get_dtype(), list(sl.get_shape()), nbytes))

        header: dict[str, Any] = {"__metadata__": {"format": "mlx"}}
        offset = 0
        for key, dtype, shape, nbytes in entries:
            header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
            new_index_map[key] = shard
            total_size += nbytes

        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tmp = dst_shard.with_suffix(".tmp")
        with safe_open(str(src_shard), framework="pt") as f, open(tmp, "wb") as out:
            out.write(struct.pack("<Q", len(header_bytes)))
            out.write(header_bytes)
            for key, _, _, _ in entries:
                tensor = f.get_tensor(key)
                out.write(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        os.replace(tmp, dst_shard)

    index_out = {"metadata": {"total_size": total_size}, "weight_map": new_index_map}
    write_json(manifest.target / "model.safetensors.index.json", index_out, indent=4)

    # Execute deferred transforms
    for transform in manifest.transforms:
        t = transform["type"]
        if t == "validate_load":
            cmd = transform.get("command") or f"lms load {manifest.lms_model_id}"
            result = subprocess.run(cmd, shell=True, check=True, text=True, capture_output=True)
            print(result.stdout, end="")
            print(result.stderr, end="", flush=True)
        elif t == "benchmark_chat":
            cmd = transform.get("command") or f"lms chat {manifest.lms_model_id} -p \"Say hello in one sentence.\" --stats -y"
            result = subprocess.run(cmd, shell=True, check=True, text=True, capture_output=True)
            print(result.stdout, end="")
            print(result.stderr, end="", flush=True)

    return {
        "target": str(manifest.target),
        "lms_model_id": manifest.lms_model_id,
        "total_size": total_size,
        "total_size_gib": round(total_size / 1024**3, 3),
        "files": sorted(p.name for p in manifest.target.iterdir() if p.is_file()),
    }
