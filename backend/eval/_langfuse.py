"""Langfuse observability helper (development_guide §7.5).

Langfuse SDK is optional — if `LANGFUSE_PUBLIC_KEY` is empty or the SDK is
not installed, every helper here degrades to a no-op so the eval harness
still runs offline (e.g. CI without secrets).

Two surfaces:
- `observed_run(experiment, variant, **metrics)` — log a single dataset_run
  metric blob (used by ablations).
- `langfuse_observe` — re-export the `@observe()` decorator (or a no-op).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)


def _enabled() -> bool:
    s = get_settings()
    return bool(s.langfuse_public_key and s.langfuse_secret_key)


# ---------------------------------------------------------------------------
# decorator
# ---------------------------------------------------------------------------
try:
    from langfuse.decorators import observe as _real_observe  # type: ignore
except Exception:  # pragma: no cover
    _real_observe = None


def langfuse_observe(*args: Any, **kwargs: Any) -> Callable[[Callable], Callable]:
    """Drop-in replacement for `langfuse.decorators.observe`."""
    if _real_observe is not None and _enabled():
        return _real_observe(*args, **kwargs)

    def deco(fn: Callable) -> Callable:
        return fn

    return deco


# ---------------------------------------------------------------------------
# experiment metric logging
# ---------------------------------------------------------------------------
def log_experiment(
    *,
    experiment: str,
    variant: str,
    metrics: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Log a one-shot ablation result.

    Strategy: open a Langfuse trace named `<experiment>:<variant>`, attach
    the metric blob as `output`, and emit a score per leaf numeric metric.
    Falls back to logger.info when Langfuse is not configured.
    """
    if not _enabled():
        logger.info("[ablation %s | %s] %s", experiment, variant, metrics)
        return

    try:
        from langfuse import Langfuse  # type: ignore

        client = Langfuse()
        trace = client.trace(  # type: ignore[attr-defined]
            name=f"{experiment}:{variant}",
            metadata={"experiment": experiment, "variant": variant, **(metadata or {})},
            output=metrics,
            tags=[experiment, variant],
        )
        for k, v in _flatten_numeric(metrics).items():
            trace.score(name=k, value=float(v))
        client.flush()
    except Exception as e:  # pragma: no cover - network/config fragility
        logger.warning("Langfuse log_experiment failed: %s", e)


def _flatten_numeric(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Walk a nested metric dict, surface every numeric leaf as `a.b.c=val`."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(_flatten_numeric(v, key))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out
