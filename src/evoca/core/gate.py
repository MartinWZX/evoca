"""Statistical and constrained promotion gates."""

from __future__ import annotations

import random

from evoca.core.types import EvalResult, GateDecision


class PairedBootstrapGate:
    """Statistical promotion gate using mean delta, paired bootstrap, and holdout guard."""

    def __init__(
        self,
        min_delta: float = 0.01,
        bootstrap_samples: int = 1000,
        bootstrap_prob: float = 0.90,
        max_holdout_regression: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.min_delta = min_delta
        self.bootstrap_samples = bootstrap_samples
        self.bootstrap_prob = bootstrap_prob
        self.max_holdout_regression = max_holdout_regression
        self.seed = seed

    def evaluate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
        candidate_holdout: EvalResult | None = None,
        champion_holdout: EvalResult | None = None,
    ) -> GateDecision:
        dev_delta = candidate_dev.mean - champion_dev.mean
        shared_keys = sorted(set(candidate_dev.per_task) & set(champion_dev.per_task))

        if shared_keys:
            diffs = [candidate_dev.per_task[k] - champion_dev.per_task[k] for k in shared_keys]
            rng = random.Random(self.seed)
            n = len(diffs)
            positive_count = 0
            for _ in range(self.bootstrap_samples):
                sample_mean = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                if sample_mean > 0.0:
                    positive_count += 1
            prob = positive_count / self.bootstrap_samples
        else:
            prob = 1.0 if dev_delta > 0 else 0.0

        holdout_delta = 0.0
        holdout_ok = True
        if candidate_holdout is not None and champion_holdout is not None:
            holdout_delta = candidate_holdout.mean - champion_holdout.mean
            holdout_ok = holdout_delta >= -self.max_holdout_regression

        passed = dev_delta >= self.min_delta and prob >= self.bootstrap_prob and holdout_ok
        reasons: list[str] = []
        if dev_delta < self.min_delta:
            reasons.append(f"dev_delta {dev_delta:.4f} < {self.min_delta:.4f}")
        if prob < self.bootstrap_prob:
            reasons.append(f"bootstrap P(diff>0) {prob:.3f} < {self.bootstrap_prob:.3f}")
        if not holdout_ok:
            reasons.append(
                f"holdout_delta {holdout_delta:.4f} < -{self.max_holdout_regression:.4f}"
            )
        reason = "通过统计门控" if passed else "; ".join(reasons)
        return GateDecision(
            passed=passed,
            reason=reason,
            dev_delta=dev_delta,
            bootstrap_prob=prob,
            holdout_delta=holdout_delta,
        )


class ConstrainedGate:
    """Constrained gate for L5 infra optimization (throughput gain + latency + quality)."""

    def __init__(
        self,
        min_throughput_gain: float = 0.05,
        max_p95_ratio: float = 1.50,
        max_quality_drop: float = 0.02,
    ) -> None:
        self.min_throughput_gain = min_throughput_gain
        self.max_p95_ratio = max_p95_ratio
        self.max_quality_drop = max_quality_drop

    def evaluate(
        self,
        candidate_dev: EvalResult,
        champion_dev: EvalResult,
    ) -> GateDecision:
        cand_tput = float(candidate_dev.metrics.get("throughput_c8", 0.0))
        champ_tput = float(champion_dev.metrics.get("throughput_c8", 0.0))
        cand_p95 = float(candidate_dev.metrics.get("p95_c8_s", 0.0))
        champ_p95 = float(champion_dev.metrics.get("p95_c8_s", 0.0))
        cand_qual = float(candidate_dev.metrics.get("quality_acc", candidate_dev.mean))
        champ_qual = float(champion_dev.metrics.get("quality_acc", champion_dev.mean))

        tput_gain = (
            (cand_tput - champ_tput) / champ_tput
            if champ_tput > 0
            else (1.0 if cand_tput > 0 else 0.0)
        )
        p95_ratio = cand_p95 / champ_p95 if champ_p95 > 0 else 1.0
        qual_delta = cand_qual - champ_qual

        passed = (
            tput_gain >= self.min_throughput_gain
            and p95_ratio <= self.max_p95_ratio
            and qual_delta >= -self.max_quality_drop
        )
        reasons: list[str] = []
        if tput_gain < self.min_throughput_gain:
            reasons.append(f"吞吐提升 {tput_gain:.2%} < {self.min_throughput_gain:.2%}")
        if p95_ratio > self.max_p95_ratio:
            reasons.append(f"P95 延迟比 {p95_ratio:.2f} > {self.max_p95_ratio:.2f}")
        if qual_delta < -self.max_quality_drop:
            reasons.append(f"质量下降 {-qual_delta:.3f} > {self.max_quality_drop:.3f}")
        reason = "通过约束门控" if passed else "; ".join(reasons)
        return GateDecision(
            passed=passed,
            reason=reason,
            dev_delta=tput_gain,
            bootstrap_prob=1.0 if passed else 0.0,
            holdout_delta=qual_delta,
            details={
                "throughput_gain": tput_gain,
                "p95_ratio": p95_ratio,
                "quality_delta": qual_delta,
            },
        )
