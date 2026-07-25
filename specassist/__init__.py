"""spec-assistant-3gpp: a citation-first retrieval assistant over 3GPP specs.

The package deliberately keeps the Claude client lazy so that ``build``,
``search``, ``why`` and ``eval`` all work with no API key present — only the
answering path needs credentials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from anthropic import Anthropic

__version__ = "0.1.0"

#: The single model identifier used by every Claude call in this package.
MODEL = "claude-opus-4-8"

_client: "Anthropic | None" = None


def get_client() -> "Anthropic":
    """Return a lazily constructed, process-wide Anthropic client.

    The client is built on first use so that importing the package — and every
    offline command — works without ``ANTHROPIC_API_KEY`` being set.

    Returns:
        The shared :class:`anthropic.Anthropic` instance.
    """
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()
    return _client


__all__ = ["MODEL", "__version__", "get_client"]
