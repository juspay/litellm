"""Prometheus metrics for ``sticky-least-busy`` and ``sticky-least-busy-weighted``, under the fork's names
and labels so existing dashboards keep working. Each strategy has its own metric names."""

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


@dataclass(frozen=True, slots=True)
class _WeightedInstruments:
    weight: "Gauge"
    normalized_load: "Gauge"
    healthy_count: "Gauge"
    reference_load: "Gauge"
    threshold_load: "Gauge"
    effective_threshold: "Gauge"


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What one weighted pick saw: per-deployment weights and normalized loads, and the group's
    reference load, overload threshold and the imbalance threshold chosen for its size."""

    weights: tuple[float, ...]
    normalized_loads: tuple[float, ...]
    reference_load: float
    threshold_load: float
    effective_threshold: float


@cache
def _instruments(weighted: bool) -> _Instruments | None:
    try:
        # prometheus-client ships only in the proxy-runtime extra, so a plain litellm[proxy] install lands here
        from prometheus_client import Counter, Gauge
    except ImportError:
        return None
    prefix: Final = "litellm_sticky_weighted_routing" if weighted else "litellm_sticky_routing"
    return _Instruments(
        decisions=Counter(
            f"{prefix}_decisions_total",
            "Routing decisions made by sticky-least-busy strategy",
            ["model_group", "deployment_id", "decision", "strategy"],
        ),
        seen_load=Gauge(
            f"{prefix}_redis_count",
            "Redis in-flight count per deployment as seen by routing at decision time",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        fallbacks=Counter(
            f"{prefix}_fallback_total",
            "Fallback events in sticky routing",
            ["model_group", "reason", "strategy"],
        ),
    )


@cache
def _weighted_instruments() -> _WeightedInstruments | None:
    try:
        from prometheus_client import Gauge
    except ImportError:
        return None
    return _WeightedInstruments(
        weight=Gauge(
            "litellm_sticky_weighted_deployment_weight",
            "Configured capacity weight used by the weighted sticky router",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        normalized_load=Gauge(
            "litellm_sticky_weighted_normalized_load",
            "Capacity-normalized load used by the weighted sticky router",
            ["model_group", "deployment_id"],
            multiprocess_mode="livemax",
        ),
        healthy_count=Gauge(
            "litellm_sticky_weighted_healthy_deployments_count",
            "Healthy deployments available to the weighted sticky router",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        reference_load=Gauge(
            "litellm_sticky_weighted_reference_load",
            "Reference load used for weighted sticky overload decisions",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        threshold_load=Gauge(
            "litellm_sticky_weighted_threshold_load",
            "Load threshold above which a sticky deployment is overridden",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
        effective_threshold=Gauge(
            "litellm_sticky_weighted_effective_imbalance_threshold",
            "Effective imbalance threshold chosen for a model group by healthy deployment count",
            ["model_group"],
            multiprocess_mode="livemax",
        ),
    )


def record_decision(
    weighted: bool,
    model_group: str,
    deployment_ids: Sequence[str],
    loads: Sequence[int],
    picked: int,
    decision: Decision,
) -> None:
    instruments: Final = _instruments(weighted)
    if instruments is None:
        return
    for deployment_id, load in zip(deployment_ids, loads, strict=True):
        instruments.seen_load.labels(model_group, deployment_id).set(load)
    instruments.decisions.labels(model_group, deployment_ids[picked], decision, _STRATEGY).inc()


def record_weighted_snapshot(model_group: str, deployment_ids: Sequence[str], snapshot: Snapshot) -> None:
    instruments: Final = _weighted_instruments()
    if instruments is None:
        return
    for deployment_id, weight, load in zip(deployment_ids, snapshot.weights, snapshot.normalized_loads, strict=True):
        instruments.weight.labels(model_group, deployment_id).set(weight)
        instruments.normalized_load.labels(model_group, deployment_id).set(load)
    instruments.healthy_count.labels(model_group).set(len(deployment_ids))
    instruments.reference_load.labels(model_group).set(snapshot.reference_load)
    instruments.threshold_load.labels(model_group).set(snapshot.threshold_load)
    instruments.effective_threshold.labels(model_group).set(snapshot.effective_threshold)


def record_unreadable_shared_counts(weighted: bool, model_group: str) -> None:
    instruments: Final = _instruments(weighted)
    if instruments is None:
        return
    instruments.fallbacks.labels(model_group, "redis_unavailable", _STRATEGY).inc()
