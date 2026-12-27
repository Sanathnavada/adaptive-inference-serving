"""Staged execution: a worker can run a forward pass as a few stages and wait between them, so a held batch gives the GPU to
urgent work after at most one stage (plus the lookahead) instead of after the whole batch. Pure logic, no torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StagingSpec:
    stages: int  # target stages per forward pass; a model with fewer units gets fewer
    lookahead_stages: int  # stages kept queued on the GPU beyond the running one
    hold_max_ms: float  # a held batch resumes after this long even if the hold persists
    classes: tuple[str, ...]  # traffic classes whose batches run staged


def plan_stages(unit_times_ms: list[float], stages: int) -> list[tuple[int, int]]:
    """Split consecutive units into at most `stages` groups so the longest group is as short as possible. Returns half-open
    (start, end) unit ranges that cover every unit once, in order."""
    if not unit_times_ms or any(t <= 0 for t in unit_times_ms):
        raise ValueError(f"unit times must be a non-empty list of positive numbers, got {unit_times_ms}")
    if stages < 1:
        raise ValueError(f"stages must be at least 1, got {stages}")
    n, k = len(unit_times_ms), min(stages, len(unit_times_ms))
    prefix = [0.0]
    for t in unit_times_ms:
        prefix.append(prefix[-1] + t)
    inf = float("inf")
    # best[j][i]: smallest possible longest group when the first i units form j groups
    best = [[inf] * (n + 1) for _ in range(k + 1)]
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0.0
    for j in range(1, k + 1):
        for i in range(j, n + 1):
            for m in range(j - 1, i):
                longest = max(best[j - 1][m], prefix[i] - prefix[m])
                if longest < best[j][i]:
                    best[j][i], cut[j][i] = longest, m
    ranges, i = [], n
    for j in range(k, 0, -1):
        m = cut[j][i]
        ranges.append((m, i))
        i = m
    return ranges[::-1]
