from __future__ import annotations


class ToolkitError(Exception):
    """Base exception for toolkit errors."""

    pass


class ManifestError(ToolkitError):
    """Raised when manifest is invalid or missing required fields."""

    pass


class SourceNotFoundError(ToolkitError):
    """Raised when source model directory doesn't exist."""

    pass


class TargetExistsError(ToolkitError):
    """Raised when target directory exists and is not empty."""

    pass


class ConversionError(ToolkitError):
    """Raised when conversion fails."""

    pass