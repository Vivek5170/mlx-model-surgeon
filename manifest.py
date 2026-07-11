from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from exceptions import ManifestError
from runtime_tools import read_json, slugify


SCHEMA_PATH = Path(__file__).with_name("manifest.schema.json")
_SCHEMA = read_json(SCHEMA_PATH)


@dataclass
class Manifest:
    name: str
    source: Path
    target: Path
    lms_model_id: str
    adapters: list[str]
    transforms: list[dict[str, Any]]

    @classmethod
    def load(cls, path: Path) -> "Manifest":
        data = read_json(path)
        cls._validate(data)
        return cls(
            name=data["name"],
            source=Path(data["source"]),
            target=Path(data["target"]),
            lms_model_id=data.get("lms_model_id") or slugify(data["target"].name),
            adapters=list(data.get("adapters", [])),
            transforms=list(data["transforms"]),
        )

    @classmethod
    def _validate(cls, data: dict[str, Any]) -> None:
        try:
            jsonschema.validate(instance=data, schema=_SCHEMA)
        except jsonschema.ValidationError as exc:
            raise ManifestError(f"Manifest validation failed: {exc.message}") from exc
