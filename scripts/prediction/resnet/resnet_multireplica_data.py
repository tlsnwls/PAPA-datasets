#!/usr/bin/env python3
"""Load and curate fixed-replica ResNet pressure traces.

The module keeps each run as an independent sequence. Histories and future
labels are never allowed to cross a run boundary, Pod reset, or missing tick.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


CADENCE_SECONDS = 20.0
HISTORY_STEPS = 3
EMA_HALF_LIFE_SECONDS = 40.0
PRESSURE_THRESHOLD = 0.24
MAX_HTTP_FAILURE_RATE = 0.005
SUPPORTED_OLD_SCHEMAS = {
    "resnet-capacity-scan-v1",
    "resnet-c1-transition-probe-v1",
    "resnet-c1-transition-probe-v2-continuous",
}


@dataclass(frozen=True)
class TraceRow:
    epoch: float
    psi: float
    throttle: float
    phase: str


@dataclass
class TraceSequence:
    source: str
    session: str
    run_id: str
    workload_group: str
    family: str
    replicas: int
    rows: list[TraceRow]
    target_indices: set[int]
    eligible: bool
    reject_reasons: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Sample:
    source: str
    session: str
    run_id: str
    workload_group: str
    family: str
    replicas: int
    phase: str
    source_epoch: float
    target_epoch: float
    current_psi: float
    x: tuple[float, ...]
    y: float


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def accepted_attempt(condition_dir: Path) -> tuple[Path, dict] | None:
    wrapper_path = condition_dir / "result.json"
    if not wrapper_path.is_file():
        return None
    wrapper = read_json(wrapper_path)
    started = wrapper.get("started_utc")
    valid: list[tuple[Path, dict]] = []
    for result_path in sorted(condition_dir.glob("attempt*/result.json")):
        result = read_json(result_path)
        if started is not None and result.get("started_utc") == started:
            return result_path.parent, result
        if result.get("technical_valid"):
            valid.append((result_path.parent, result))
    if valid:
        return valid[-1]
    attempts = sorted(condition_dir.glob("attempt*/result.json"))
    if not attempts:
        return None
    return attempts[-1].parent, read_json(attempts[-1])


def prometheus_series(document: dict, signal: str) -> dict[str, dict[float, float]]:
    output: dict[str, dict[float, float]] = {}
    for series in document["results"][signal]["data"]["result"]:
        pod = series.get("metric", {}).get("pod")
        if pod:
            output[pod] = {
                round(float(epoch), 3): float(value)
                for epoch, value in series.get("values", [])
            }
    return output


def load_c0_rows(attempt: Path, result: dict) -> tuple[list[TraceRow], set[int], str | None]:
    path = attempt / "prometheus.json"
    if not path.is_file():
        return [], set(), "prometheus_missing"
    try:
        document = read_json(path)
        psi = prometheus_series(document, "psi")
        throttle = prometheus_series(document, "throttle")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return [], set(), "prometheus_schema_error"
    pods = sorted(set(psi) & set(throttle))
    if not pods or set(psi) != set(throttle):
        return [], set(), "pod_set_mismatch"
    timestamps = sorted(set().union(*(set(values) for values in psi.values())))
    alpha = 1.0 - 2.0 ** (-CADENCE_SECONDS / EMA_HALF_LIFE_SECONDS)
    ema: dict[str, float] = {}
    rows: list[TraceRow] = []
    targets: set[int] = set()
    start = float(result["measurement_start_epoch"])
    end = float(result["measurement_end_epoch"])
    for epoch in timestamps:
        for pod in pods:
            if epoch in psi[pod]:
                raw = psi[pod][epoch]
                ema[pod] = raw if pod not in ema else alpha * raw + (1.0 - alpha) * ema[pod]
        complete = all(epoch in psi[p] and epoch in throttle[p] and p in ema for p in pods)
        if not complete:
            continue
        phase = "measurement" if start - 0.5 <= epoch <= end + 0.5 else "history_fill"
        rows.append(TraceRow(
            epoch=epoch,
            psi=max(ema[p] for p in pods),
            throttle=sum(throttle[p][epoch] for p in pods) / len(pods),
            phase=phase,
        ))
        if phase == "measurement":
            targets.add(len(rows) - 1)
    return rows, targets, None


def controller_ticks(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    ticks: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        pressure = item.get("pressure") or {}
        if item.get("event") != "tick" or item.get("sample_valid") is not True:
            continue
        if pressure.get("telemetry_complete") is False:
            continue
        if finite(item.get("epoch")) is None:
            continue
        if finite(pressure.get("psi_ema_max_hl40")) is None:
            continue
        if finite(pressure.get("throttle_mean")) is None:
            continue
        ticks.append(item)
    return sorted(ticks, key=lambda row: float(row["epoch"]))


def load_c1_rows(attempt: Path, result: dict) -> tuple[list[TraceRow], set[int], str | None]:
    ticks = controller_ticks(attempt / "papa-controller.jsonl")
    if not ticks:
        return [], set(), "controller_trace_missing"
    try:
        baseline_start = float(result["baseline_start_epoch"])
        baseline_end = float(result["baseline_end_epoch"])
        step_start = float(result["step_start_epoch"])
        step_end = float(result["step_end_epoch"])
    except (KeyError, TypeError, ValueError):
        return [], set(), "phase_epochs_missing"
    rows: list[TraceRow] = []
    targets: set[int] = set()
    for item in ticks:
        epoch = float(item["epoch"])
        if baseline_start - 0.5 <= epoch <= baseline_end + 0.5:
            phase = "baseline"
        elif step_start - 0.5 <= epoch <= step_end + 0.5:
            phase = "step"
        else:
            phase = "history_fill"
        pressure = item["pressure"]
        rows.append(TraceRow(
            epoch=epoch,
            psi=float(pressure["psi_ema_max_hl40"]),
            throttle=float(pressure["throttle_mean"]),
            phase=phase,
        ))
        if phase in {"baseline", "step"}:
            targets.add(len(rows) - 1)
    return rows, targets, None


def load_new_rows(attempt: Path, result: dict) -> tuple[list[TraceRow], set[int], str | None]:
    ticks = controller_ticks(attempt / "controller.jsonl")
    if not ticks:
        return [], set(), "controller_trace_missing"
    start = float(result["load_start_epoch"])
    end = float(result["load_end_epoch"])
    rows: list[TraceRow] = []
    targets: set[int] = set()
    for item in ticks:
        epoch = float(item["epoch"])
        phase = "dynamic" if start - 0.5 <= epoch < end - 0.5 else "history_fill"
        pressure = item["pressure"]
        rows.append(TraceRow(
            epoch=epoch,
            psi=float(pressure["psi_ema_max_hl40"]),
            throttle=float(pressure["throttle_mean"]),
            phase=phase,
        ))
        if phase == "dynamic":
            targets.add(len(rows) - 1)
    return rows, targets, None


def monitor_quality(path: Path, replicas: int) -> dict:
    if not path.is_file():
        return {"monitor_present": False, "restart_max": None, "fixed_fraction": None}
    total = ok = fixed = 0
    restart_max = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        total += 1
        if item.get("ok") is not True:
            continue
        ok += 1
        required_counts = [item.get("desired"), item.get("current")]
        optional_counts = [
            item.get(key) for key in ("ready", "available", "updated")
            if item.get(key) is not None
        ]
        if (
            all(value == replicas for value in required_counts + optional_counts)
            and len(item.get("pods") or []) == replicas
        ):
            fixed += 1
        for pod in item.get("pods") or []:
            restart_max = max(restart_max, int(pod.get("restarts") or 0))
    return {
        "monitor_present": True,
        "monitor_rows": total,
        "monitor_ok_fraction": ok / total if total else 0.0,
        "fixed_fraction": fixed / ok if ok else 0.0,
        "restart_max": restart_max,
    }


def service_quality(result: dict, fields: Iterable[str]) -> dict:
    requests = failures = contract_failures = dropped = 0.0
    found = False
    for field_name in fields:
        service = result.get(field_name)
        if not isinstance(service, dict):
            continue
        found = True
        counters = service.get("counters") or {}
        requests += float(counters.get("requests_started", 0.0) or 0.0)
        failures += float(counters.get("http_status_failures", 0.0) or 0.0)
        contract_failures += float(
            counters.get("response_contract_failures", 0.0)
            or counters.get("application_validation_failures", 0.0)
            or 0.0
        )
        dropped += float(service.get("dropped_iterations", 0.0) or 0.0)
    return {
        "service_present": found,
        "requests_started": requests,
        "http_status_failures": failures,
        "http_failure_rate": None if requests <= 0 else failures / requests,
        "response_contract_failures": contract_failures,
        "dropped_iterations": dropped,
    }


def workload_group_old(schema: str, condition: dict) -> tuple[str, str]:
    replicas = int(condition.get("replicas") or 0)
    if schema == "resnet-capacity-scan-v1":
        rate = float(condition.get("logical_rps") or 0.0)
        return "steady", f"steady:r{replicas}:rps{rate:.6g}"
    baseline = float(condition.get("baseline_rps") or 0.0)
    step = float(condition.get("step_rps") or 0.0)
    baseline_seconds = int(condition.get("baseline_seconds") or 0)
    step_seconds = int(condition.get("step_seconds") or 0)
    return "dynamic", (
        f"dynamic:r{replicas}:{baseline:.6g}to{step:.6g}:"
        f"b{baseline_seconds}:s{step_seconds}"
    )


def crossing_counts(sequence: TraceSequence, threshold: float = PRESSURE_THRESHOLD) -> tuple[int, int]:
    selected = [sequence.rows[index] for index in sorted(sequence.target_indices)]
    up = down = 0
    for before, after in zip(selected, selected[1:]):
        if abs(after.epoch - before.epoch - CADENCE_SECONDS) > 2.0:
            continue
        up += int(before.psi < threshold <= after.psi)
        down += int(before.psi >= threshold > after.psi)
    return up, down


def load_old_sequences(old_root: Path) -> list[TraceSequence]:
    sequences: list[TraceSequence] = []
    wrappers = sorted(
        path for path in old_root.rglob("result.json")
        if not any(part.startswith("attempt") for part in path.parts)
        and "blocks" not in path.parts
        and "multireplica_training" not in path.parts
    )
    for wrapper_path in wrappers:
        try:
            wrapper = read_json(wrapper_path)
        except (OSError, json.JSONDecodeError):
            continue
        schema = wrapper.get("schema")
        if schema not in SUPPORTED_OLD_SCHEMAS:
            continue
        accepted = accepted_attempt(wrapper_path.parent)
        if accepted is None:
            continue
        attempt, result = accepted
        condition = result.get("condition") or {}
        replicas = int(condition.get("replicas") or 0)
        try:
            relative = wrapper_path.relative_to(old_root)
            source, session = relative.parts[:2]
        except (ValueError, IndexError):
            source, session = wrapper_path.parent.name, "unknown"
        if schema == "resnet-capacity-scan-v1":
            rows, targets, load_error = load_c0_rows(attempt, result)
            service = service_quality(result, ("service",))
        else:
            rows, targets, load_error = load_c1_rows(attempt, result)
            service = service_quality(result, ("baseline_service", "step_service"))
        family, workload_group = workload_group_old(schema, condition)
        monitor = monitor_quality(attempt / "replica-monitor.jsonl", replicas)
        reasons: list[str] = []
        if result.get("technical_valid") is not True:
            reasons.append("technical_invalid")
        if load_error:
            reasons.append(load_error)
        if not targets:
            reasons.append("no_target_rows")
        if monitor.get("restart_max") not in (None, 0):
            reasons.append("restart_nonzero")
        if monitor.get("fixed_fraction") is not None and monitor["fixed_fraction"] < 0.999:
            reasons.append("replicas_not_fixed")
        rate = service["http_failure_rate"]
        if rate is None:
            reasons.append("request_count_missing")
        elif rate > MAX_HTTP_FAILURE_RATE:
            reasons.append("http_failure_rate_above_0p5_percent")
        if service["response_contract_failures"] != 0:
            reasons.append("response_contract_failure")
        if service["dropped_iterations"] != 0:
            reasons.append("dropped_iterations_nonzero")
        condition_name = str(condition.get("condition") or wrapper_path.parent.name)
        sequence = TraceSequence(
            source=source,
            session=session,
            run_id=f"{source}:{session}:{condition_name}",
            workload_group=workload_group,
            family=family,
            replicas=replicas,
            rows=rows,
            target_indices=targets,
            eligible=not reasons,
            reject_reasons=reasons,
            metadata={
                "schema": schema,
                "condition": condition_name,
                "attempt": str(attempt),
                **service,
                **monitor,
            },
        )
        sequences.append(sequence)
    return sequences


def load_new_sequences(session_root: Path) -> list[TraceSequence]:
    sequences: list[TraceSequence] = []
    session = session_root.name
    for condition_dir in sorted((session_root / "runs").glob("[0-9][0-9]_*")):
        attempts = sorted(condition_dir.glob("attempt*/run-result.json"))
        if not attempts:
            continue
        result_path = attempts[-1]
        attempt = result_path.parent
        result = read_json(result_path)
        plan = result.get("plan") or {}
        replicas = int(plan.get("replicas") or 0)
        repetition = int(plan.get("repetition") or 0)
        condition = str(plan.get("condition") or condition_dir.name)
        rows, targets, load_error = load_new_rows(attempt, result)
        service = service_quality(result, ("service",))
        monitor = monitor_quality(attempt / "replica-monitor.jsonl", replicas)
        reasons: list[str] = []
        if result.get("technical_valid") is not True:
            reasons.append("technical_invalid")
        if load_error:
            reasons.append(load_error)
        if not targets:
            reasons.append("no_target_rows")
        if monitor.get("restart_max") not in (None, 0):
            reasons.append("restart_nonzero")
        if monitor.get("fixed_fraction") is not None and monitor["fixed_fraction"] < 0.999:
            reasons.append("replicas_not_fixed")
        rate = service["http_failure_rate"]
        if rate is None:
            reasons.append("request_count_missing")
        elif rate > MAX_HTTP_FAILURE_RATE:
            reasons.append("http_failure_rate_above_0p5_percent")
        if service["response_contract_failures"] != 0:
            reasons.append("response_contract_failure")
        if service["dropped_iterations"] != 0:
            reasons.append("dropped_iterations_nonzero")
        sequences.append(TraceSequence(
            source="multireplica_dynamic_v3",
            session=session,
            run_id=f"multireplica:{session}:{condition}",
            workload_group=f"multireplica-dynamic:r{replicas}",
            family="dynamic",
            replicas=replicas,
            rows=rows,
            target_indices=targets,
            eligible=not reasons,
            reject_reasons=reasons,
            metadata={
                "schema": result.get("schema"),
                "condition": condition,
                "repetition": repetition,
                "attempt": str(attempt),
                **service,
                **monitor,
            },
        ))
    return sequences


def make_samples(
    sequence: TraceSequence,
    horizon_steps: int,
    history_steps: int = HISTORY_STEPS,
) -> list[Sample]:
    if not sequence.eligible:
        return []
    if horizon_steps < 1 or history_steps < 1:
        raise ValueError("horizon_steps and history_steps must be positive")
    samples: list[Sample] = []
    for target_index in sorted(sequence.target_indices):
        source_index = target_index - horizon_steps
        history_start = source_index - history_steps + 1
        if history_start < 0:
            continue
        history = sequence.rows[history_start:source_index + 1]
        target = sequence.rows[target_index]
        if any(not math.isfinite(value) for row in history for value in (row.epoch, row.psi, row.throttle)):
            continue
        if not all(abs(b.epoch - a.epoch - CADENCE_SECONDS) <= 2.0 for a, b in zip(history, history[1:])):
            continue
        if abs(target.epoch - history[-1].epoch - horizon_steps * CADENCE_SECONDS) > 2.0:
            continue
        samples.append(Sample(
            source=sequence.source,
            session=sequence.session,
            run_id=sequence.run_id,
            workload_group=sequence.workload_group,
            family=sequence.family,
            replicas=sequence.replicas,
            phase=target.phase,
            source_epoch=history[-1].epoch,
            target_epoch=target.epoch,
            current_psi=history[-1].psi,
            x=tuple(value for row in history for value in (row.psi, row.throttle)),
            y=target.psi,
        ))
    return samples


def samples_for(sequences: Iterable[TraceSequence], horizon_steps: int) -> list[Sample]:
    return [sample for sequence in sequences for sample in make_samples(sequence, horizon_steps)]


def manifest_row(sequence: TraceSequence) -> dict:
    up, down = crossing_counts(sequence)
    metadata = sequence.metadata
    return {
        "eligible": sequence.eligible,
        "source": sequence.source,
        "session": sequence.session,
        "run_id": sequence.run_id,
        "condition": metadata.get("condition"),
        "workload_group": sequence.workload_group,
        "family": sequence.family,
        "replicas": sequence.replicas,
        "schema": metadata.get("schema"),
        "attempt": metadata.get("attempt"),
        "reject_reasons": ";".join(sequence.reject_reasons),
        "rows": len(sequence.rows),
        "target_rows": len(sequence.target_indices),
        "up_crossings": up,
        "down_crossings": down,
        "requests_started": metadata.get("requests_started"),
        "http_status_failures": metadata.get("http_status_failures"),
        "http_failure_rate": metadata.get("http_failure_rate"),
        "response_contract_failures": metadata.get("response_contract_failures"),
        "dropped_iterations": metadata.get("dropped_iterations"),
        "restart_max": metadata.get("restart_max"),
        "fixed_fraction": metadata.get("fixed_fraction"),
    }


def sample_row(sample: Sample, threshold: float = PRESSURE_THRESHOLD) -> dict:
    row = {
        "source": sample.source,
        "session": sample.session,
        "run_id": sample.run_id,
        "workload_group": sample.workload_group,
        "family": sample.family,
        "replicas": sample.replicas,
        "phase": sample.phase,
        "source_epoch": sample.source_epoch,
        "target_epoch": sample.target_epoch,
        "current_psi": sample.current_psi,
        "target_psi": sample.y,
        "future_threshold_entry": sample.current_psi < threshold <= sample.y,
    }
    for index, value in enumerate(sample.x):
        row[f"x{index}"] = value
    return row


def read_samples(path: Path) -> list[Sample]:
    samples: list[Sample] = []
    for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
        feature_names = sorted((name for name in row if re.fullmatch(r"x\d+", name)), key=lambda name: int(name[1:]))
        samples.append(Sample(
            source=row["source"],
            session=row["session"],
            run_id=row["run_id"],
            workload_group=row["workload_group"],
            family=row["family"],
            replicas=int(row["replicas"]),
            phase=row["phase"],
            source_epoch=float(row["source_epoch"]),
            target_epoch=float(row["target_epoch"]),
            current_psi=float(row["current_psi"]),
            x=tuple(float(row[name]) for name in feature_names),
            y=float(row["target_psi"]),
        ))
    return samples


def rejection_counts(sequences: Iterable[TraceSequence]) -> dict[str, int]:
    return dict(sorted(Counter(
        reason
        for sequence in sequences
        for reason in sequence.reject_reasons
    ).items()))
