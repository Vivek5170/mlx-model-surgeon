from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from runtime_tools import read_json, require_runtime


@dataclass
class ModelReport:
    source: str
    files: list[str]
    has_vision: bool
    has_audio: bool
    has_video: bool
    cache_quantization_supported: str
    cache_quantization_reasons: list[str]
    tensor_counts: dict[str, int]
    shard_counts: dict[str, int]


def inspect_model(source: Path) -> ModelReport:
    _, _, safe_open = require_runtime()
    files = sorted(p.name for p in source.iterdir() if p.is_file())
    tensor_counts = {"language": 0, "vision": 0, "audio": 0, "other": 0}
    shard_counts: dict[str, int] = {}
    cache_reasons: list[str] = []
    idx = source / "model.safetensors.index.json"
    if idx.exists():
        index = read_json(idx)
        for tensor_name, shard_name in index["weight_map"].items():
            shard_counts[shard_name] = shard_counts.get(shard_name, 0) + 1
            if tensor_name.startswith("vision_tower."):
                tensor_counts["vision"] += 1
            elif tensor_name.startswith("audio_tower.") or tensor_name.startswith("audio_encoder."):
                tensor_counts["audio"] += 1
            elif tensor_name.startswith("language_model."):
                tensor_counts["language"] += 1
            else:
                tensor_counts["other"] += 1
    has_vision = any("vision" in f or "image" in f for f in files) or tensor_counts["vision"] > 0
    has_audio = any("audio" in f for f in files) or tensor_counts["audio"] > 0
    has_video = any("video" in f for f in files)  # video is typically a separate modality
    cache_supported = "unknown"
    cfg_path = source / "config.json"
    if cfg_path.exists():
        cfg = read_json(cfg_path)
        text_cfg = cfg.get("text_config", {}) if isinstance(cfg.get("text_config"), dict) else {}
        layer_types = text_cfg.get("layer_types", []) if isinstance(text_cfg, dict) else []
        if has_vision:
            cache_supported = "no"
            cache_reasons.append("vision assets or vision tensors are present")
        if has_audio:
            cache_supported = "no"
            cache_reasons.append("audio assets or audio tensors are present")
        if "linear_attention" in layer_types:
            cache_supported = "likely-no"
            cache_reasons.append("text_config uses linear_attention layers")
        if text_cfg.get("mamba_ssm_dtype") is not None:
            cache_supported = "likely-no"
            cache_reasons.append("text_config includes mamba_ssm_dtype")
        if not cache_reasons:
            cache_supported = "likely-yes"
            cache_reasons.append("no obvious multimodal or hybrid-cache blockers found")
    return ModelReport(str(source), files, has_vision, has_audio, has_video, cache_supported, cache_reasons, tensor_counts, shard_counts)
