"""Check a profile against held-out runs: for every executed batch, what would the profile have predicted, and how
far off was it? Reported per victim, size and partner condition, with coverage (how many batches had any usable
estimate at all) next to error, so a good number on the easy cells cannot hide the cells with no estimate."""

import statistics
from dataclasses import dataclass

from adaptive_inference_serving.profile.aggregate import _condition
from adaptive_inference_serving.profile.keys import BatchObservation, Estimate, Missing
from adaptive_inference_serving.serving.estimates import CostModel


@dataclass(frozen=True, slots=True)
class PredictionRow:
    victim: str
    victim_samples: int
    partner: str | None
    partner_samples: int | None
    batches: int
    estimated: bool  # a high-confidence record existed for this condition
    p95_coverage: float | None  # share of batches whose service was at or under the predicted p95 (target: about 0.95)
    median_rel_error_p50: float | None  # median |observed - predicted p50| / predicted p50
    solo_only_rel_error_p50: float | None  # the same error if the partner were ignored (solo p50 as the prediction)
    reason: str


def evaluate_predictions(cost: CostModel, runs: list[list[BatchObservation]]) -> tuple[list[PredictionRow], dict]:
    groups: dict[tuple, list[BatchObservation]] = {}
    unclassified = 0
    for observations in runs:
        for o in observations:
            cond = _condition(o)
            if cond is None:
                unclassified += 1
                continue
            groups.setdefault((o.model_id, o.samples, cond[0], cond[1]), []).append(o)
    rows = []
    def order(item: tuple) -> tuple:
        (model, samples, partner, partner_samples), _ = item
        return model, samples, partner is not None, partner or "", partner_samples or 0  # solo row first

    for (model, samples, partner, partner_samples), obs in sorted(groups.items(), key=order):
        est = (cost.solo(model, samples) if partner is None
               else cost.pair(model, samples, partner, partner_samples))
        if isinstance(est, Missing) or est.confidence != "high":
            reason = est.reason if isinstance(est, Missing) else f"low_confidence:{est.record_id}"
            rows.append(PredictionRow(model, samples, partner, partner_samples, len(obs), False, None, None, None, reason))
            continue
        service = [o.service_ns for o in obs]
        under = sum(s <= est.p95_ns for s in service) / len(service)
        err = statistics.median(abs(s - est.p50_ns) / est.p50_ns for s in service)
        baseline = None
        if partner is not None:
            solo = cost.solo(model, samples)
            if isinstance(solo, Estimate) and solo.p50_ns:
                baseline = statistics.median(abs(s - solo.p50_ns) / solo.p50_ns for s in service)
        rows.append(PredictionRow(model, samples, partner, partner_samples, len(obs), True, under, err, baseline,
                                  est.record_id))
    total = sum(r.batches for r in rows)
    summary = {"batches": total, "unclassified_partial_overlap": unclassified,
               "coverage": (sum(r.batches for r in rows if r.estimated) / total) if total else None}
    return rows, summary
