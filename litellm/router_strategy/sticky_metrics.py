"""Prometheus metrics for ``sticky-least-busy``, under the fork's names and labels so existing
dashboards keep working."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

if TYPE_CHECKING:
    from prometheus_client import Counter as PrometheusCounter
    from prometheus_client import Gauge

Decision: TypeAlias = Literal["sticky", "override", "least_busy"]
_STRATEGY: Final = "consistent_hashing"


@dataclass(frozen=True, slots=True)
class _Instruments:
    decisions: "PrometheusCounter"
    seen_load: "Gauge"
    fallbacks: "PrometheusCounter"


@cache
def _instruments() -> _Instruments | None:
    try:
        # prometheus-client ships only in the proxy-runtime extra, so a plain litellm[proxy] install lands here
        from prometheus_client import Counter, Gauge
    except ImportError:
        return None
    return _Instruments(
        decisions=Counter(
            "litellm_sticky_routing_decisions_total",
            "Routing decisions made by sticky-least-busy strategy",
            ["model_group", "deployment_id", "decision", "strategy"],
        ),
        seen_load=Gauge(
            "litellm_sticky_routing_redis_count",
            "Redis in-flight count per deployment as seen by routing at decision time",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        fallbacks=Counter(
            "litellm_sticky_routing_fallback_total",
            "Fallback events in sticky routing",
            ["model_group", "reason", "strategy"],
        ),
    )


def record_decision(
    model_group: str, deployment_ids: Sequence[str], loads: Sequence[int], picked: int, decision: Decision
) -> None:
    instruments: Final = _instruments()
    if instruments is None:
        return
    for deployment_id, load in zip(deployment_ids, loads, strict=True):
        instruments.seen_load.labels(model_group, deployment_id).set(load)
    instruments.decisions.labels(model_group, deployment_ids[picked], decision, _STRATEGY).inc()


def record_unreadable_shared_counts(model_group: str) -> None:
    instruments: Final = _instruments()
    if instruments is None:
        return
    instruments.fallbacks.labels(model_group, "redis_unavailable", _STRATEGY).inc()
