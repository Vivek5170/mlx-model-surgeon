from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


def require_runtime() -> tuple[Any, Any, Any]:
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        from safetensors import safe_open  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime guidance
        raise SystemExit(
            "Missing runtime deps. Run with: uv run --with safetensors --with torch --with numpy python toolkit.py ..."
        ) from exc
    return np, torch, safe_open


def read_json(path: Path):
    import json

    return json.loads(path.read_text())


def write_json(path: Path, data, indent: int = 4) -> None:
    import json

    path.write_text(json.dumps(data, indent=indent, ensure_ascii=False) + "\n")


def slugify(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[^a-z0-9.]+", "-", name)
    name = re.sub(r"-+", "-", name).strip("-")
    return name


def hardlink_or_copy(src: Path, dst: Path) -> None:
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def tensor_nbytes_from_slice(sl: Any) -> int:
    dtype = sl.get_dtype()
    item_sizes = {
        "BF16": 2,
        "F16": 2,
        "F32": 4,
        "F64": 8,
        "I8": 1,
        "I16": 2,
        "I32": 4,
        "I64": 8,
        "U8": 1,
        "U16": 2,
        "U32": 4,
        "U64": 8,
        "BOOL": 1,
    }
    n = 1
    for dim in sl.get_shape():
        n *= dim
    return n * item_sizes[dtype]


def strip_multimodal_template(template: str) -> str:
    """Remove vision/audio/video branches from chat templates.
    
    Currently handles Qwen-style templates with image_count namespace.
    Extend this for other template patterns as needed.
    """
    # Qwen/VL-style: removes image_count namespace and vision branches
    replacement = """{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- if 'text' in item %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type.') }}
    {%- endif %}
{%- endmacro %}
"""
    return re.sub(
        r"\{%- set image_count = namespace\(value=0\) %\}.*?\{%- endmacro %\}\n",
        replacement,
        template,
        count=1,
        flags=re.S,
    )


def run_lms(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["lms", *args], check=True, text=True, capture_output=True)
