#!/usr/bin/env python3
"""Strictly validate and analyze the seven-run cache-capacity A/B JSONL.

Each run must declare binarySha256 and windowStepsRequested. Every rank must
declare measuredSteps. Analysis is refused unless all seven runs and every
correctness/resource invariant are present and valid.
"""

import argparse
import json
import math
from pathlib import Path
import re
import statistics
import sys

EXPECTED = (
    (1, "a", 2240),
    (2, "b", 3200),
    (3, "a", 2240),
    (4, "b", 3200),
    (5, "a", 2240),
    (6, "b", 3200),
    (7, "a", 2240),
)
REPEAT_SPAN_TOKENS_PER_SECOND = 0.119414
PHYSICAL_FOOTPRINT_LIMIT_BYTES = 5_368_709_120
MEASURED_STEPS = 47
GENERATED_TOKENS = 64
FROZEN_TOKENS = [
    5513, 6, 220, 220, 104980, 109120, 112723, 271, 248068, 198, 760, 1156,
    369, 9859, 728, 1092, 264, 1248, 886, 314, 7132, 36412, 1414, 3254, 13,
    6558, 728, 22903, 411, 1414, 15060, 13, 271, 21765, 506, 279, 1414, 11,
    424, 7701, 310, 381, 264, 6379, 4055, 492, 22026, 314, 5587, 494, 5081,
    4237, 5757, 321, 15005, 9238, 3658, 440, 15019, 3665, 11, 4055, 4105, 11,
]
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARIES = ROOT / ".runtime/agents/cache-capacity-ab/run-summaries.jsonl"
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}\Z")
RETRY_REASON_PREFIX = "attempt 1 produced no result JSON; "


class AnalysisError(Exception):
    def __init__(self, errors):
        if isinstance(errors, str):
            errors = [errors]
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON number {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _required(record, key, context, errors):
    if key not in record:
        errors.append(f"{context}: missing required field {key!r}")
        return None
    return record[key]


def _integer(value, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return minimum is None or value >= minimum


def _finite_number(value, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    return minimum is None or value >= minimum


def _load_jsonl(path):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise AnalysisError(f"cannot read {path}: {error}") from error
    if not text.strip():
        raise AnalysisError(f"{path}: no run summaries")

    runs = []
    errors = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            errors.append(f"{path}: line {line_number}: blank JSONL record")
            continue
        try:
            record = json.loads(
                line,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_unique_object,
            )
        except (json.JSONDecodeError, ValueError) as error:
            errors.append(f"{path}: line {line_number}: malformed JSON: {error}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{path}: line {line_number}: summary must be a JSON object")
            continue
        record["_line"] = line_number
        runs.append(record)
    return runs, errors


def _validate_run(run, position, errors):
    expected = EXPECTED[position] if position < len(EXPECTED) else None
    context = f"line {run['_line']}"
    run_number = _required(run, "run", context, errors)
    if run_number is not None:
        context = f"run {run_number!r} (line {run['_line']})"
        if not _integer(run_number, 1):
            errors.append(f"{context}: run must be a positive integer")
    if expected is not None:
        expected_run, expected_arm, expected_capacity = expected
        if run_number != expected_run:
            errors.append(f"{context}: expected run {expected_run} in A,B,A,B,A,B,A order")
        arm = _required(run, "arm", context, errors)
        if arm != expected_arm:
            errors.append(f"{context}: expected arm {expected_arm!r}, got {arm!r}")
        capacity = _required(run, "cacheCapacity", context, errors)
        if capacity != expected_capacity or not _integer(capacity):
            errors.append(
                f"{context}: expected cacheCapacity {expected_capacity}, got {capacity!r}"
            )
    else:
        _required(run, "arm", context, errors)
        _required(run, "cacheCapacity", context, errors)
        errors.append(f"{context}: unexpected run beyond the seven-arm experiment")

    binary_sha = _required(run, "binarySha256", context, errors)
    if binary_sha is not None and (
        not isinstance(binary_sha, str) or not SHA256_PATTERN.fullmatch(binary_sha)
    ):
        errors.append(f"{context}: binarySha256 must be 64 lowercase hexadecimal characters")
    binary_commit = _required(run, "binaryCommit", context, errors)
    if binary_commit is not None and (
        not isinstance(binary_commit, str) or not COMMIT_PATTERN.fullmatch(binary_commit)
    ):
        errors.append(f"{context}: binaryCommit must be 40 lowercase hexadecimal characters")

    attempt = _required(run, "attempt", context, errors)
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt not in (1, 2):
        errors.append(f"{context}: attempt must be 1 or 2")
    retry_reason = run.get("retryReason")
    if attempt == 2:
        if retry_reason is None:
            _required(run, "retryReason", context, errors)
        elif (
            not isinstance(retry_reason, str)
            or not retry_reason.startswith(RETRY_REASON_PREFIX)
            or any(
                f"rank {rank}: run failed:" not in retry_reason
                for rank in range(4)
            )
        ):
            errors.append(f"{context}: attempt 2 requires failed-attempt-1 retryReason evidence")
    elif "retryReason" in run:
        errors.append(f"{context}: attempt 1 must not declare retryReason")

    preflight = _required(run, "binaryPreflight", context, errors)
    if not isinstance(preflight, dict):
        if preflight is not None:
            errors.append(f"{context}: binaryPreflight must be an object")
    else:
        expected_label = (
            f"run{run_number}-attempt2" if attempt == 2 else f"run{run_number}"
        )
        expected_labels = {expected_label, f"run{run_number}-attempt1"} if attempt == 1 else {expected_label}
        if preflight.get("label") not in expected_labels:
            errors.append(f"{context}: binaryPreflight label does not match run and attempt")
        if preflight.get("passed") is not True:
            errors.append(f"{context}: binaryPreflight passed must be true")
        if preflight.get("nodes") != [0, 1, 2, 3]:
            errors.append(f"{context}: binaryPreflight must prove all four nodes")
        if not isinstance(preflight.get("source"), str) or not preflight.get("source"):
            errors.append(f"{context}: binaryPreflight source must be a nonempty string")

    if _required(run, "promptTokenCount", context, errors) != 256:
        errors.append(f"{context}: promptTokenCount must be 256")
    if _required(run, "mtpK", context, errors) != 0:
        errors.append(f"{context}: mtpK must be zero")
    if _required(run, "warmupStepsRequested", context, errors) != 16:
        errors.append(f"{context}: warmupStepsRequested must be 16")
    if _required(run, "windowComplete", context, errors) is not True:
        errors.append(f"{context}: windowComplete must be true")
    requested = _required(run, "windowStepsRequested", context, errors)
    if requested != MEASURED_STEPS or not _integer(requested):
        errors.append(f"{context}: windowStepsRequested must be {MEASURED_STEPS}")

    rate = _required(run, "slowestRankTokensPerSecond", context, errors)
    if rate is not None and not _finite_number(rate, 0):
        errors.append(f"{context}: slowestRankTokensPerSecond must be finite and positive")
    elif rate == 0:
        errors.append(f"{context}: slowestRankTokensPerSecond must be positive")
    max_ns = _required(run, "maxMeasuredNanoseconds", context, errors)
    if max_ns is not None and not _integer(max_ns, 1):
        errors.append(f"{context}: maxMeasuredNanoseconds must be a positive integer")
    mean_experts = _required(run, "meanExpertsLoadSeconds", context, errors)
    if mean_experts is not None and not _finite_number(mean_experts, 0):
        errors.append(f"{context}: meanExpertsLoadSeconds must be finite and nonnegative")
    max_footprint = _required(run, "maxPhysicalFootprintBytes", context, errors)
    if max_footprint is not None and not _integer(max_footprint, 1):
        errors.append(f"{context}: maxPhysicalFootprintBytes must be a positive integer")

    ranks = _required(run, "ranks", context, errors)
    if not isinstance(ranks, list) or len(ranks) != 4:
        errors.append(f"{context}: ranks must contain exactly four rank objects")
        return

    measured_ns_values = []
    expert_values = []
    footprint_values = []
    digests = []
    for rank_index, rank in enumerate(ranks):
        rank_context = f"{context} rank {rank_index}"
        if not isinstance(rank, dict):
            errors.append(f"{rank_context}: rank summary must be an object")
            continue
        actual_rank = _required(rank, "rank", rank_context, errors)
        if actual_rank != rank_index or not _integer(actual_rank):
            errors.append(f"{rank_context}: ranks must be ordered and numbered 0,1,2,3")

        tokens = _required(rank, "generatedTokens", rank_context, errors)
        if not isinstance(tokens, list) or len(tokens) != GENERATED_TOKENS:
            errors.append(f"{rank_context}: generatedTokens must contain exactly 64 token IDs")
        elif any(not _integer(token, 0) for token in tokens):
            errors.append(f"{rank_context}: generatedTokens must contain nonnegative integer IDs")

        measured_ns = _required(rank, "measuredNanoseconds", rank_context, errors)
        if not _integer(measured_ns, 1):
            errors.append(f"{rank_context}: measuredNanoseconds must be a positive integer")
        else:
            measured_ns_values.append(measured_ns)
        measured_steps = _required(rank, "measuredSteps", rank_context, errors)
        if measured_steps != MEASURED_STEPS or not _integer(measured_steps):
            errors.append(f"{rank_context}: measuredSteps must be {MEASURED_STEPS}")
        first_position = _required(rank, "firstMeasuredPosition", rank_context, errors)
        if first_position != 272 or not _integer(first_position):
            errors.append(f"{rank_context}: firstMeasuredPosition must be 272")

        footprint = _required(rank, "peakPhysicalFootprintBytes", rank_context, errors)
        if not _integer(footprint, 1):
            errors.append(f"{rank_context}: peakPhysicalFootprintBytes must be a positive integer")
        else:
            footprint_values.append(footprint)
            if footprint > PHYSICAL_FOOTPRINT_LIMIT_BYTES:
                errors.append(
                    f"{rank_context}: peakPhysicalFootprintBytes {footprint} exceeds "
                    f"{PHYSICAL_FOOTPRINT_LIMIT_BYTES} bytes/node"
                )

        for field in ("initialSwapUsedBytes", "finalSwapUsedBytes", "hostPagesSwappedOut"):
            value = _required(rank, field, rank_context, errors)
            if value != 0 or not _integer(value):
                errors.append(f"{rank_context}: {field} must be zero")

        experts = _required(rank, "expertsLoadSeconds", rank_context, errors)
        if not _finite_number(experts, 0):
            errors.append(f"{rank_context}: expertsLoadSeconds must be finite and nonnegative")
        else:
            expert_values.append(experts)
        digest = _required(rank, "runDigest", rank_context, errors)
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            errors.append(f"{rank_context}: runDigest must be 64 lowercase hexadecimal characters")
        else:
            digests.append(digest)

    if len(digests) == 4 and len(set(digests)) != 1:
        errors.append(f"{context}: rank runDigest values differ within the run")
    if len(measured_ns_values) == 4:
        actual_max_ns = max(measured_ns_values)
        if max_ns != actual_max_ns:
            errors.append(
                f"{context}: maxMeasuredNanoseconds {max_ns!r} != rank maximum {actual_max_ns}"
            )
        if _finite_number(rate, 0) and rate > 0:
            expected_rate = MEASURED_STEPS * 1_000_000_000 / actual_max_ns
            if not math.isclose(rate, expected_rate, rel_tol=1e-12, abs_tol=1e-12):
                errors.append(
                    f"{context}: slowestRankTokensPerSecond {rate} != {expected_rate} "
                    "from 47 steps and the slowest rank"
                )
    if len(footprint_values) == 4 and max_footprint != max(footprint_values):
        errors.append(
            f"{context}: maxPhysicalFootprintBytes {max_footprint!r} != "
            f"rank maximum {max(footprint_values)}"
        )
    if len(expert_values) == 4 and _finite_number(mean_experts, 0):
        actual_mean = math.fsum(expert_values) / 4
        if not math.isclose(mean_experts, actual_mean, rel_tol=1e-12, abs_tol=1e-12):
            errors.append(
                f"{context}: meanExpertsLoadSeconds {mean_experts} != rank mean {actual_mean}"
            )


def _validate_tokens(runs, errors):
    for run in runs:
        ranks = run.get("ranks")
        if not isinstance(ranks, list):
            continue
        for rank_index, rank in enumerate(ranks):
            if not isinstance(rank, dict):
                continue
            tokens = rank.get("generatedTokens")
            if not isinstance(tokens, list) or len(tokens) != GENERATED_TOKENS:
                continue
            if any(not _integer(token, 0) for token in tokens):
                continue
            if tokens != FROZEN_TOKENS:
                errors.append(
                    f"run {run.get('run')!r} rank {rank_index}: generatedTokens differ "
                    "from the frozen 64-token baseline"
                )


def _validate_repeated_arm_digests(runs, errors):
    for arm, capacity in (("a", 2240), ("b", 3200)):
        digests = {
            rank["runDigest"]
            for run in runs
            if run.get("arm") == arm and isinstance(run.get("ranks"), list)
            for rank in run["ranks"]
            if isinstance(rank, dict)
            and isinstance(rank.get("runDigest"), str)
            and SHA256_PATTERN.fullmatch(rank["runDigest"])
        }
        if len(digests) > 1:
            errors.append(
                f"repeated {arm} arm at cacheCapacity {capacity}: runDigest values differ"
            )


def analyze_file(path):
    path = Path(path)
    runs, errors = _load_jsonl(path)
    if len(runs) != len(EXPECTED):
        errors.append(f"{path}: expected 7 summaries, found {len(runs)}")

    seen = set()
    present = set()
    for position, run in enumerate(runs):
        run_number = run.get("run")
        identity = (run_number, run.get("arm"), run.get("cacheCapacity"))
        if identity in seen:
            errors.append(f"run {run_number!r}: duplicate run/arm/capacity summary")
        seen.add(identity)
        if _integer(run_number, 1):
            present.add(run_number)
        _validate_run(run, position, errors)

    for run_number, arm, capacity in EXPECTED:
        if run_number not in present:
            errors.append(f"run {run_number}: missing {arm} arm at cacheCapacity {capacity}")

    binaries = {
        (run["binarySha256"], run["binaryCommit"])
        for run in runs
        if isinstance(run.get("binarySha256"), str)
        and SHA256_PATTERN.fullmatch(run["binarySha256"])
        and isinstance(run.get("binaryCommit"), str)
        and COMMIT_PATTERN.fullmatch(run["binaryCommit"])
    }
    if len(binaries) > 1:
        errors.append(f"same-binary validation failed: found binary identities {sorted(binaries)}")

    _validate_tokens(runs, errors)
    _validate_repeated_arm_digests(runs, errors)
    if errors:
        raise AnalysisError(errors)

    by_run = {run["run"]: run for run in runs}
    pairs = []
    for a_index, b_index in ((1, 2), (3, 4), (5, 6)):
        a = by_run[a_index]
        b = by_run[b_index]
        a_rate = a["slowestRankTokensPerSecond"]
        b_rate = b["slowestRankTokensPerSecond"]
        a_experts = a["meanExpertsLoadSeconds"]
        b_experts = b["meanExpertsLoadSeconds"]
        pairs.append({
            "aRun": a_index,
            "bRun": b_index,
            "aTokensPerSecond": a_rate,
            "bTokensPerSecond": b_rate,
            "deltaBMinusATokensPerSecond": b_rate - a_rate,
            "deltaBMinusAPercent": (b_rate - a_rate) / a_rate * 100,
            "aMeanExpertsLoadSeconds": a_experts,
            "bMeanExpertsLoadSeconds": b_experts,
            "deltaBMinusAMeanExpertsLoadSeconds": b_experts - a_experts,
        })

    deltas = [pair["deltaBMinusATokensPerSecond"] for pair in pairs]
    expert_deltas = [pair["deltaBMinusAMeanExpertsLoadSeconds"] for pair in pairs]
    mean_delta = statistics.fmean(deltas)
    rates_a = [by_run[index]["slowestRankTokensPerSecond"] for index in (1, 3, 5, 7)]
    rates_b = [by_run[index]["slowestRankTokensPerSecond"] for index in (2, 4, 6)]
    a_repeat_span = max(rates_a) - min(rates_a)
    b_repeat_span = max(rates_b) - min(rates_b)
    decision_span = max(REPEAT_SPAN_TOKENS_PER_SECOND, a_repeat_span, b_repeat_span)
    all_expert_pairs_improve = all(delta < 0 for delta in expert_deltas)
    if (
        all(delta > 0 for delta in deltas)
        and mean_delta > decision_span
        and all_expert_pairs_improve
    ):
        verdict = "wins"
        reason = (
            "all three interleaved deltas are positive, their mean exceeds the historical "
            "and fresh A/B repeat spans, and experts.load improves in every pair"
        )
    elif all(delta < 0 for delta in deltas) and mean_delta < -decision_span:
        verdict = "loses"
        reason = "all three interleaved deltas are negative beyond the historical and fresh A/B repeat spans"
    else:
        verdict = "inconclusive"
        if all(delta > 0 for delta in deltas) and mean_delta > decision_span and not all_expert_pairs_improve:
            reason = "experts.load does not improve in every pair; do not adopt B"
        else:
            reason = (
                "the interleaved effect is not reproducibly beyond the historical and fresh "
                "A/B repeat spans with experts.load improvement in every pair; do not adopt B"
            )
    return {
        "schemaVersion": 1,
        "source": str(path),
        "configuration": {
            "order": [
                {"run": index, "arm": arm, "cacheCapacity": capacity}
                for index, arm, capacity in EXPECTED
            ],
            "binarySha256": next(iter(binaries))[0],
            "binaryCommit": next(iter(binaries))[1],
            "promptTokenCount": 256,
            "mtpK": 0,
            "warmupStepsRequested": 16,
            "firstMeasuredPosition": 272,
            "measuredStepsPerRank": MEASURED_STEPS,
            "generatedTokensPerRank": GENERATED_TOKENS,
            "physicalFootprintLimitBytesPerNode": PHYSICAL_FOOTPRINT_LIMIT_BYTES,
        },
        "validation": {
            "evidenceValid": True,
            "completeSevenArmOrder": True,
            "sameBinaryAcrossAllRuns": True,
            "binaryIdentityCorroboratedByFourNodePreflightEvidence": True,
            "allWindows47Of47After16WarmupStepsStartingAtPosition272": True,
            "exactFrozen64TokenBaselineEqualityWithinRunsAndRepeatedArms": True,
            "identicalRunDigestWithinEachRepeatedArm": True,
            "k0Identity": True,
            "attemptsLimitedToOneOrTwoAndRetriesJustified": True,
            "allInitialAndFinalSwapAndHostPagesSwappedOutZero": True,
            "allPhysicalFootprintsWithinLimit": True,
        },
        "runs": [
            {
                "run": run["run"],
                "arm": run["arm"],
                "cacheCapacity": run["cacheCapacity"],
                "attempt": run["attempt"],
                "binaryCommit": run["binaryCommit"],
                "binaryPreflight": run["binaryPreflight"],
                **(
                    {"retryReason": run["retryReason"]}
                    if run["attempt"] == 2 else {}
                ),
                "slowestRankTokensPerSecond": run["slowestRankTokensPerSecond"],
                "meanExpertsLoadSeconds": run["meanExpertsLoadSeconds"],
                "maxPhysicalFootprintBytes": run["maxPhysicalFootprintBytes"],
            }
            for run in runs
        ],
        "pairedAnalysis": {
            "knownRepeatSpanTokensPerSecond": REPEAT_SPAN_TOKENS_PER_SECOND,
            "decisionRepeatSpanTokensPerSecond": decision_span,
            "pairs": pairs,
            "meanDeltaBMinusATokensPerSecond": mean_delta,
            "medianDeltaBMinusATokensPerSecond": statistics.median(deltas),
            "meanDeltaBMinusAMeanExpertsLoadSeconds": statistics.fmean(expert_deltas),
            "allExpertsLoadPairsImprove": all_expert_pairs_improve,
            "baselineLastMinusFirstTokensPerSecond": rates_a[-1] - rates_a[0],
            "aObservedRepeatSpanTokensPerSecond": a_repeat_span,
            "bObservedRepeatSpanTokensPerSecond": b_repeat_span,
        },
        "verdict": {
            "b": verdict,
            "reason": reason,
            "adopt3200Slots": verdict == "wins",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="?", type=Path, default=DEFAULT_SUMMARIES)
    arguments = parser.parse_args(argv)
    try:
        report = analyze_file(arguments.summaries)
    except AnalysisError as error:
        report = {
            "schemaVersion": 1,
            "source": str(arguments.summaries),
            "validation": {"evidenceValid": False, "errors": error.errors},
            "verdict": {
                "b": "inconclusive",
                "reason": "missing, malformed, incomplete, or invalid evidence; no performance decision is permitted",
                "adopt3200Slots": False,
            },
        }
        print(f"CACHE_CAPACITY_AB_INVALID: {len(error.errors)} error(s)", file=sys.stderr)
        for message in error.errors:
            print(f"  - {message}", file=sys.stderr)
        json.dump(report, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return 2

    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
