"""Shared public exceptions without dependencies on a particular model frontend."""


class ConversionError(ValueError):
    """An unsupported or inconsistent checkpoint, with an actionable diagnostic."""


class NoIntegerPath(ConversionError):
    """A valid graph has no usable integer connection for this candidate."""
