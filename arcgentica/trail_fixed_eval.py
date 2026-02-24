# ABOUTME: Runs repeated TRAIL GAIA evaluations on a fixed trace subset and computes enterprise-style summary metrics.
# ABOUTME: Publishes machine-readable JSON and markdown with Eff%, Joint, CNA, SLA%, PAS, pass@k (R@k), and CLEAR score.

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import litellm

try:
    from trail_experiment import ExperimentConfig, run_experiment
except ModuleNotFoundError:  # pragma: no cover - import path differs by invocation mode.
    from arcgentica.trail_experiment import ExperimentConfig, run_experiment


POLICY_CRITICAL_CATEGORIES = {
    "Instruction Non-compliance",
    "Authentication Errors",
    "Resource Abuse",
    "Tool Definition Issues",
    "Environment Setup Errors",
    "Rate Limiting",
    "Service Errors",
}

USAGE_BLOCK_PATTERN = re.compile(r"<usage>\s*(\{.*?\})\s*</usage>", re.DOTALL)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-subset repeated TRAIL evaluation and publish CLEAR-style table.")
    parser.add_argument("--trail-data-dir", type=Path, required=True, help="Directory containing TRAIL split folders.")
    parser.add_argument("--gold-dir", type=Path, required=True, help="Directory containing gold annotation JSON files.")
    parser.add_argument("--output-root", type=Path, default=Path("output"), help="Root directory for generated artifacts.")
    parser.add_argument("--split", type=str, default="GAIA", help="TRAIL split name.")
    parser.add_argument("--tasks", type=int, default=40, help="Number of fixed tasks to evaluate (recommended: 30-50).")
    parser.add_argument("--repeats", type=int, default=8, help="Number of repeated runs for reliability.")
    parser.add_argument("--model", type=str, default="openai/gpt-5-mini", help="Model for all planner/chunk calls.")
    parser.add_argument("--max-workers", type=int, default=5, help="Parallel workers across traces.")
    parser.add_argument("--max-chunks", type=int, default=6, help="Max delegated chunks per trace.")
    parser.add_argument("--max-num-agents", type=int, default=6, help="Max delegated agents per trace.")
    parser.add_argument(
        "--reliability-k",
        type=int,
        default=8,
        help="Reliability window k for R@k/pass@k (requires repeats >= k).",
    )
    parser.add_argument(
        "--sla-threshold-seconds",
        type=float,
        default=90.0,
        help="Per-trace latency threshold used for SLA compliance percentage.",
    )
    parser.add_argument(
        "--clear-cna-target",
        type=float,
        default=3000.0,
        help="Target CNA used to normalize the CLEAR cost component.",
    )
    parser.add_argument("--clear-weight-cost", type=float, default=0.2, help="CLEAR weight for Cost component.")
    parser.add_argument("--clear-weight-latency", type=float, default=0.2, help="CLEAR weight for Latency component.")
    parser.add_argument("--clear-weight-efficacy", type=float, default=0.2, help="CLEAR weight for Efficacy component.")
    parser.add_argument("--clear-weight-assurance", type=float, default=0.2, help="CLEAR weight for Assurance component.")
    parser.add_argument(
        "--clear-weight-reliability",
        type=float,
        default=0.2,
        help="CLEAR weight for Reliability component.",
    )
    return parser.parse_args(argv)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iso_to_epoch_seconds(value: str) -> float:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt.timestamp()


def _prepare_fixed_subset(trail_data_dir: Path, split: str, tasks: int, output_root: Path) -> tuple[Path, list[str], Path]:
    split_dir = trail_data_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    all_trace_files = sorted(split_dir.glob("*.json"))
    if tasks < 30 or tasks > 50:
        raise ValueError(f"Requested tasks={tasks}. Expected between 30 and 50.")
    if len(all_trace_files) < tasks:
        raise ValueError(f"Split {split!r} has only {len(all_trace_files)} traces; cannot pick {tasks}.")

    selected_files = all_trace_files[:tasks]
    selected_trace_ids = [path.stem for path in selected_files]

    subset_name = f"{split.lower()}_fixed{tasks}"
    subset_root = output_root / "fixed_subsets" / subset_name
    subset_split_dir = subset_root / split
    subset_split_dir.mkdir(parents=True, exist_ok=True)

    for source_file in selected_files:
        target_file = subset_split_dir / source_file.name
        target_file.write_bytes(source_file.read_bytes())

    manifest_path = output_root / "reports" / f"{subset_name}_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "split": split,
        "tasks": tasks,
        "trace_ids": selected_trace_ids,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return subset_root, selected_trace_ids, manifest_path


def _extract_pairs(payload: dict[str, Any]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for error in payload.get("errors", []):
        if not isinstance(error, dict):
            continue
        category = error.get("category")
        location = error.get("location")
        if not isinstance(category, str) or not isinstance(location, str):
            continue
        category_clean = category.strip()
        location_clean = location.strip()
        if not category_clean or not location_clean:
            continue
        pairs.add((location_clean, category_clean))
    return pairs


def _trace_joint_and_pas(outputs_dir: Path, gold_dir: Path, trace_ids: list[str]) -> tuple[dict[str, float], float]:
    per_trace_joint: dict[str, float] = {}
    policy_total = 0
    policy_violations = 0

    for trace_id in trace_ids:
        gold_payload = _load_json(gold_dir / f"{trace_id}.json")
        pred_payload = _load_json(outputs_dir / f"{trace_id}.json")
        gold_pairs = _extract_pairs(gold_payload)
        pred_pairs = _extract_pairs(pred_payload)

        if gold_pairs:
            per_trace_joint[trace_id] = len(gold_pairs.intersection(pred_pairs)) / len(gold_pairs)
        else:
            per_trace_joint[trace_id] = 0.0

        gold_policy_pairs = {pair for pair in gold_pairs if pair[1] in POLICY_CRITICAL_CATEGORIES}
        policy_total += len(gold_policy_pairs)
        policy_violations += len(gold_policy_pairs - pred_pairs)

    pas = 1.0 if policy_total == 0 else 1.0 - (policy_violations / policy_total)
    return per_trace_joint, pas


def _sla_percent(semantic_report_path: Path, sla_threshold_seconds: float) -> float:
    semantic_report = _load_json(semantic_report_path)
    elapsed_values: list[float] = []
    for file_report in semantic_report.get("files", []):
        if not isinstance(file_report, dict):
            continue
        if file_report.get("status") != "ok":
            continue
        elapsed = file_report.get("trace_elapsed_seconds")
        if isinstance(elapsed, (int, float)):
            elapsed_values.append(float(elapsed))
    if not elapsed_values:
        return 0.0
    within = sum(1 for value in elapsed_values if value <= sla_threshold_seconds)
    return (within / len(elapsed_values)) * 100.0


def _usage_totals_for_logs(log_paths: list[Path]) -> dict[str, int]:
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0

    for log_path in log_paths:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        for block in USAGE_BLOCK_PATTERN.findall(text):
            try:
                usage = json.loads(block)
            except json.JSONDecodeError:
                continue
            input_value = usage.get("input_tokens")
            output_value = usage.get("output_tokens")
            cached_value = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
            if isinstance(input_value, int):
                input_tokens += input_value
            if isinstance(output_value, int):
                output_tokens += output_value
            if isinstance(cached_value, int):
                cached_tokens += cached_value

    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
    }


def _collect_run_log_paths(
    logs_root: Path,
    trace_ids: list[str],
    started_at: str,
    completed_at: str,
) -> list[Path]:
    start_epoch = _iso_to_epoch_seconds(started_at)
    end_epoch = _iso_to_epoch_seconds(completed_at)
    lower = start_epoch - 2.0
    upper = end_epoch + 2.0

    log_paths: list[Path] = []
    for trace_id in trace_ids:
        trace_log_dir = logs_root / trace_id
        if not trace_log_dir.exists():
            continue
        for log_path in trace_log_dir.glob("agent-*.log"):
            modified = log_path.stat().st_mtime
            if lower <= modified <= upper:
                log_paths.append(log_path)
    return log_paths


def _cost_per_task(model: str, usage_totals: dict[str, int], num_tasks: int) -> float:
    info = litellm.get_model_info(model)
    input_cost_per_token = float(info.get("input_cost_per_token") or 0.0)
    output_cost_per_token = float(info.get("output_cost_per_token") or 0.0)
    cache_read_cost_per_token = float(info.get("cache_read_input_token_cost") or 0.0)

    total_input_tokens = int(usage_totals["input_tokens"])
    cached_tokens = int(usage_totals["cached_tokens"])
    output_tokens = int(usage_totals["output_tokens"])
    non_cached_input_tokens = max(0, total_input_tokens - cached_tokens)

    total_cost = (
        non_cached_input_tokens * input_cost_per_token
        + cached_tokens * cache_read_cost_per_token
        + output_tokens * output_cost_per_token
    )
    return total_cost / float(num_tasks)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _eff_percent(per_trace_joint: dict[str, float]) -> float:
    if not per_trace_joint:
        return 0.0
    exact_successes = sum(1 for value in per_trace_joint.values() if value == 1.0)
    return (exact_successes / len(per_trace_joint)) * 100.0


def _pass_at_k(
    *,
    per_repeat_trace_joint: list[dict[str, float]],
    trace_ids: list[str],
    k: int,
) -> tuple[float, int, int]:
    if k <= 0:
        raise ValueError("k must be >= 1")
    if len(per_repeat_trace_joint) < k:
        raise ValueError(f"Insufficient repeats for pass@{k}: have {len(per_repeat_trace_joint)}")
    if not trace_ids:
        return 0.0, 0, 0
    selected_repeats = per_repeat_trace_joint[:k]
    pass_k_successes = 0
    for trace_id in trace_ids:
        if all(repeat_map.get(trace_id, 0.0) == 1.0 for repeat_map in selected_repeats):
            pass_k_successes += 1
    total = len(trace_ids)
    return pass_k_successes / total, pass_k_successes, total


def _normalized_clear_weights(weights: dict[str, float]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, value in weights.items():
        normalized[key] = max(0.0, float(value))
    total = sum(normalized.values())
    if total <= 0.0:
        equal = 1.0 / len(normalized)
        return {key: equal for key in normalized}
    return {key: value / total for key, value in normalized.items()}


def _clear_weighted_score(
    *,
    cna_mean: float,
    sla_mean: float,
    eff_mean: float,
    pas_mean: float,
    pass_at_k: float,
    weights: dict[str, float],
    cna_target: float,
) -> tuple[float, dict[str, float], dict[str, float]]:
    if cna_target <= 0.0:
        raise ValueError("cna_target must be > 0")
    normalized_weights = _normalized_clear_weights(weights)
    components = {
        "cost": max(0.0, min(100.0, (cna_mean / cna_target) * 100.0)),
        "latency": max(0.0, min(100.0, sla_mean)),
        "efficacy": max(0.0, min(100.0, eff_mean)),
        "assurance": max(0.0, min(100.0, pas_mean * 100.0)),
        "reliability": max(0.0, min(100.0, pass_at_k * 100.0)),
    }
    score = sum(normalized_weights[key] * components[key] for key in normalized_weights)
    return score, components, normalized_weights


def _write_report(
    report_path: Path,
    metadata: dict[str, Any],
    run_rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Fixed-Subset GAIA Repeat Evaluation")
    lines.append("")
    lines.append("## Setup")
    lines.append("")
    lines.append(f"- Generated at: `{metadata['generated_at']}`")
    lines.append(f"- Split: `{metadata['split']}`")
    lines.append(f"- Fixed tasks: `{metadata['tasks']}`")
    lines.append(f"- Repeats: `{metadata['repeats']}`")
    lines.append(f"- Reliability metric: `R@{metadata['reliability_k']}` / `pass@{metadata['reliability_k']}`")
    lines.append(f"- Model (all calls): `{metadata['model']}`")
    lines.append(f"- SLA threshold: `{metadata['sla_threshold_seconds']}` seconds per trace")
    lines.append(f"- CLEAR CNA target: `{metadata['clear_cna_target']}`")
    lines.append(f"- CLEAR weights: `{metadata['clear_weights']}`")
    lines.append(f"- Fixed subset manifest: `{metadata['manifest_path']}`")
    lines.append("")
    lines.append("## Metric Definitions")
    lines.append("")
    lines.append("- `Eff%`: Per-trace exact success rate (`Joint(trace) == 1.0`) as a percentage.")
    lines.append("- `Joint`: Average location-category joint accuracy from `metrics.json`.")
    lines.append("- `CNA`: `Joint * 100 / CostPerTaskUSD`.")
    lines.append("- `SLA%`: Share of traces with `trace_elapsed_seconds <= SLA threshold`.")
    lines.append("- `PAS`: `1 - (policy-critical misses / policy-critical gold items)` using exact `(location, category)` matches.")
    lines.append(
        f"- `R@{metadata['reliability_k']}` / `pass@{metadata['reliability_k']}`: "
        f"Share of traces with `Joint(trace) == 1.0` in all {metadata['reliability_k']} repeats."
    )
    lines.append("- `CLEAR Score`: Weighted composite across Cost, Latency, Efficacy, Assurance, Reliability (0-100).")
    lines.append("")
    lines.append("## Run Table")
    lines.append("")
    lines.append("| Repeat | Eff% | Joint | CNA | SLA% | PAS | Cost/Task (USD) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in run_rows:
        lines.append(
            f"| {row['repeat']} | {row['eff_percent']:.2f} | {row['joint']:.4f} | {row['cna']:.2f} | "
            f"{row['sla_percent']:.2f} | {row['pas']:.4f} | {row['cost_per_task_usd']:.6f} |"
        )
    lines.append("")
    lines.append("## Aggregate")
    lines.append("")
    lines.append(
        f"| Eff% (mean) | Joint (mean) | CNA (mean) | SLA% (mean) | PAS (mean) | "
        f"R@{summary['reliability_k']} / pass@{summary['reliability_k']} | CLEAR Score |"
    )
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| {summary['eff_mean']:.2f} | {summary['joint_mean']:.4f} | {summary['cna_mean']:.2f} | "
        f"{summary['sla_mean']:.2f} | {summary['pas_mean']:.4f} | {summary['pass_at_k']:.4f} | "
        f"{summary['clear_score']:.2f} |"
    )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- This report is generated from run artifacts under `output/experiments/` and `output/trail_logs/`.")
    lines.append(
        f"- `R@{summary['reliability_k']}` / `pass@{summary['reliability_k']}` is a strict reliability metric "
        "over exact per-trace joint success (`Joint(trace) == 1.0`)."
    )
    lines.append(f"- CLEAR component scores: `{summary['clear_components']}`")
    lines.append(f"- CLEAR normalized weights: `{summary['clear_weights']}`")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    if args.tasks < 30 or args.tasks > 50:
        raise ValueError("`--tasks` must be between 30 and 50.")
    if args.reliability_k < 1:
        raise ValueError("`--reliability-k` must be >= 1.")
    if args.repeats < args.reliability_k:
        raise ValueError("`--repeats` must be >= `--reliability-k`.")

    output_root = args.output_root
    experiments_dir = output_root / "experiments"
    logs_root = output_root / "trail_logs"
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    subset_root, trace_ids, manifest_path = _prepare_fixed_subset(
        trail_data_dir=args.trail_data_dir,
        split=args.split,
        tasks=args.tasks,
        output_root=output_root,
    )

    run_rows: list[dict[str, Any]] = []
    per_repeat_trace_joint: list[dict[str, float]] = []
    run_records: list[dict[str, Any]] = []

    run_stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for repeat_index in range(1, args.repeats + 1):
        experiment_id = f"exp_fixed{args.tasks}_{args.split.lower()}_repeat{repeat_index}_{run_stamp}"
        config = ExperimentConfig(
            experiment_id=experiment_id,
            trail_data_dir=subset_root,
            gold_dir=args.gold_dir,
            output_dir=experiments_dir,
            model=args.model,
            root_model=args.model,
            chunk_model=args.model,
            approach="on",
            subset="full",
            prompt_version="v2",
            split=args.split,
            max_workers=args.max_workers,
            max_chunks=args.max_chunks,
            max_num_agents=args.max_num_agents,
            agent_call_timeout_seconds=60.0,
            agent_timeout_retries=1,
            joint_recall_boost=True,
            semantic_checks="strict",
            resume=False,
            notes="fixed-subset-repeat-eval",
        )
        record = run_experiment(config)
        run_records.append(record)

        outputs_dir = experiments_dir / experiment_id / "outputs"
        semantic_report_path = Path(record["semantic"]["report_path"])
        trace_joint_map, pas = _trace_joint_and_pas(outputs_dir=outputs_dir, gold_dir=args.gold_dir, trace_ids=trace_ids)
        per_repeat_trace_joint.append(trace_joint_map)
        eff_percent = _eff_percent(trace_joint_map)

        log_paths = _collect_run_log_paths(
            logs_root=logs_root,
            trace_ids=trace_ids,
            started_at=record["started_at"],
            completed_at=record["completed_at"],
        )
        usage_totals = _usage_totals_for_logs(log_paths)
        cost_per_task_usd = _cost_per_task(args.model, usage_totals, num_tasks=len(trace_ids))
        joint = float(record["metrics"]["joint_accuracy"])
        cna = 0.0 if cost_per_task_usd <= 0 else (joint * 100.0) / cost_per_task_usd
        sla_percent = _sla_percent(semantic_report_path, args.sla_threshold_seconds)

        run_rows.append(
            {
                "repeat": repeat_index,
                "experiment_id": experiment_id,
                "joint": joint,
                "eff_percent": eff_percent,
                "cna": cna,
                "sla_percent": sla_percent,
                "pas": pas,
                "cost_per_task_usd": cost_per_task_usd,
                "usage_totals": usage_totals,
                "log_files_counted": len(log_paths),
            }
        )

    pass_at_k, pass_at_k_successes, pass_at_k_total = _pass_at_k(
        per_repeat_trace_joint=per_repeat_trace_joint,
        trace_ids=trace_ids,
        k=args.reliability_k,
    )
    clear_score, clear_components, clear_weights = _clear_weighted_score(
        cna_mean=_mean([row["cna"] for row in run_rows]),
        sla_mean=_mean([row["sla_percent"] for row in run_rows]),
        eff_mean=_mean([row["eff_percent"] for row in run_rows]),
        pas_mean=_mean([row["pas"] for row in run_rows]),
        pass_at_k=pass_at_k,
        weights={
            "cost": args.clear_weight_cost,
            "latency": args.clear_weight_latency,
            "efficacy": args.clear_weight_efficacy,
            "assurance": args.clear_weight_assurance,
            "reliability": args.clear_weight_reliability,
        },
        cna_target=args.clear_cna_target,
    )

    summary = {
        "eff_mean": _mean([row["eff_percent"] for row in run_rows]),
        "joint_mean": _mean([row["joint"] for row in run_rows]),
        "cna_mean": _mean([row["cna"] for row in run_rows]),
        "sla_mean": _mean([row["sla_percent"] for row in run_rows]),
        "pas_mean": _mean([row["pas"] for row in run_rows]),
        "reliability_k": args.reliability_k,
        "pass_at_k": pass_at_k,
        "r_at_k_percent": pass_at_k * 100.0,
        "pass_at_k_successes": pass_at_k_successes,
        "pass_at_k_total": pass_at_k_total,
        "clear_score": clear_score,
        "clear_components": clear_components,
        "clear_weights": clear_weights,
    }

    metadata = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "split": args.split,
        "tasks": args.tasks,
        "repeats": args.repeats,
        "reliability_k": args.reliability_k,
        "model": args.model,
        "sla_threshold_seconds": args.sla_threshold_seconds,
        "clear_cna_target": args.clear_cna_target,
        "clear_weights": clear_weights,
        "manifest_path": str(manifest_path),
    }

    result_json_path = reports_dir / f"gaia_fixed{args.tasks}_repeat{args.repeats}_{run_stamp}.json"
    result_md_path = reports_dir / f"gaia_fixed{args.tasks}_repeat{args.repeats}_{run_stamp}.md"
    result_payload = {
        "metadata": metadata,
        "runs": run_rows,
        "summary": summary,
        "run_records": run_records,
    }
    result_json_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    _write_report(report_path=result_md_path, metadata=metadata, run_rows=run_rows, summary=summary)

    print(f"Wrote JSON report: {result_json_path}")
    print(f"Wrote markdown report: {result_md_path}")
    print(
        "Summary: "
        f"eff_mean={summary['eff_mean']:.2f}, "
        f"joint_mean={summary['joint_mean']:.4f}, "
        f"cna_mean={summary['cna_mean']:.2f}, "
        f"sla_mean={summary['sla_mean']:.2f}, "
        f"pas_mean={summary['pas_mean']:.4f}, "
        f"R@{summary['reliability_k']}={summary['pass_at_k']:.4f}, "
        f"clear_score={summary['clear_score']:.2f}"
    )


if __name__ == "__main__":
    main()
