"""Exceptions for expected failures, which the CLI reports as one line instead of a traceback."""

from collections.abc import Generator
from contextlib import contextmanager


class UsageError(ValueError):
    """Invalid arguments, specification or input file."""


class ModelLoadError(OSError):
    """A model or tokenizer could not be loaded (bad id or revision, offline Hub, bad files)."""

    def __init__(self, model_id: str) -> None:
        super().__init__(
            f"Could not load '{model_id}'. Check the id, your network, or pass a local "
            "checkpoint directory."
        )


@contextmanager
def user_input() -> Generator[None]:
    """Mark ``ValueError``/``OSError`` raised while checking user input as :class:`UsageError`."""
    try:
        yield
    except (UsageError, ModelLoadError):
        raise
    except (ValueError, OSError) as exc:
        raise UsageError(str(exc)) from exc
