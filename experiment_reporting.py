from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import time
import platform
import sys
import subprocess
from datetime import datetime
from pathlib import Path
from textwrap import wrap
from typing import Any, Callable
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Optional imports handled gracefully
try:
    from sklearn.metrics import r2_score
except ImportError:
    r2_score = None

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None


WORKSPACE_SUBDIRS = [
    "logs",
    "metrics",
    "artifacts",
    "figures",
    "reports",
    "latex",
    "json",
    "debug",
]

REQUIRED_RUNTIME_STAGES = [
    "Classification Agent",
    "Target Detection Agent",
    "Preprocessing",
    "Feature Engineering",
    "AutoML",
    "RAG Ingestion",
    "SRS Generation",
]


def ensure_workspace_layout(workspace_dir: str | os.PathLike[str]) -> dict[str, Path]:
    workspace = Path(workspace_dir)
    workspace.mkdir(parents=True, exist_ok=True)
    paths = {"workspace": workspace}
    for subdir in WORKSPACE_SUBDIRS:
        path = workspace / subdir
        path.mkdir(parents=True, exist_ok=True)
        paths[subdir] = path

    legacy_log = workspace / "log_file.txt"
    if legacy_log.exists():
        shutil.copy2(legacy_log, paths["logs"] / "log_file.txt")

    return paths


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except Exception:
        return False


def make_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    if isinstance(value, np.generic):
        return make_json_safe(value.item())
    if isinstance(value, np.ndarray):
        return [make_json_safe(v) for v in value.tolist()]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.Series):
        return [make_json_safe(v) for v in value.tolist()]
    if isinstance(value, pd.Index):
        return [make_json_safe(v) for v in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return {
            "shape": list(value.shape),
            "columns": [str(c) for c in value.columns],
            "preview": make_json_safe(value.head(10).to_dict(orient="records")),
        }
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]
    if hasattr(value, "get_params"):
        try:
            return {
                "class": value.__class__.__name__,
                "params": make_json_safe(value.get_params(deep=False)),
            }
        except Exception:
            return str(value)
    if _is_missing(value):
        return None
    return str(value)


def write_json(path: str | os.PathLike[str], payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(make_json_safe(payload), handle, indent=2, sort_keys=False)
    return path


def read_text(path: str | os.PathLike[str]) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _safe_float(value: Any) -> float | None:
    try:
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    except Exception:
        return None


def _safe_round(value: Any, digits: int = 4) -> float | None:
    value = _safe_float(value)
    if value is None:
        return None
    return round(value, digits)


def _parse_literal_list(text: str) -> list[str]:
    text = text.strip()
    try:
        value = ast.literal_eval(text)
        if isinstance(value, list):
            return [str(v) for v in value]
    except Exception:
        pass
    return []


def _parse_metric_pairs(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for part in text.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        parsed = _safe_float(value.strip())
        if parsed is not None:
            metrics[key.strip()] = parsed
    return metrics


def _parse_delta_pairs(text: str) -> dict[str, float]:
    if "no change" in text.lower():
        return {}
    deltas: dict[str, float] = {}
    for part in text.split(","):
        match = re.search(r"([+-]?\d+(?:\.\d+)?)\s+([A-Za-z0-9_]+)", part.strip())
        if match:
            deltas[match.group(2)] = float(match.group(1))
    return deltas


def parse_pipeline_log(log_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    current_phase = "UNSCOPED"
    lines = log_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        phase_match = re.match(r"\[PHASE:\s*([A-Z_]+?)(?:_(START|END))?\]", line)
        if phase_match:
            current_phase = phase_match.group(1)
            i += 1
            continue

        event_match = re.match(r"\[EVENT:\s*([A-Z_]+)\]", line)
        if event_match and not event_match.group(1).endswith("_END"):
            event_name = event_match.group(1)
            end_token = f"[EVENT: {event_name}_END]"
            content: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != end_token:
                content.append(lines[i].rstrip())
                i += 1
            events.append(
                {
                    "phase": current_phase,
                    "event": event_name,
                    "content": "\n".join(content).strip(),
                    "lines": content,
                }
            )
        i += 1
    return events


def state_summary(state: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(state, dict):
        return {}
    summary: dict[str, Any] = {}
    for key in ["category", "target"]:
        if key in state:
            summary[key] = state[key]
    for split in ["train", "val", "test", "sample_sub"]:
        value = state.get(split)
        if isinstance(value, pd.DataFrame):
            summary[split] = {
                "shape": list(value.shape),
                "columns": [str(c) for c in value.columns[:40]],
            }
    model = state.get("model")
    if model is not None:
        summary["model"] = {
            "type": model.__class__.__name__,
            "best_estimator": getattr(model, "best_estimator", None),
            "best_loss": _safe_round(getattr(model, "best_loss", None)),
        }
    return summary


class ExperimentRunTracker:
    """Lightweight tracker for notebook and script pipeline runs."""

    def __init__(self, workspace_dir: str | os.PathLike[str]):
        self.paths = ensure_workspace_layout(workspace_dir)
        self.workspace_dir = self.paths["workspace"]
        self.runtime_records: list[dict[str, Any]] = []
        self.agent_records: list[dict[str, Any]] = []
        self.run_started_at = datetime.utcnow().isoformat() + "Z"

        # Load existing runtime metrics to avoid overwriting intermediate steps
        runtime_file = self.paths["metrics"] / "runtime_metrics.json"
        if runtime_file.exists():
            try:
                data = json.loads(runtime_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "records" in data:
                    self.runtime_records = data["records"]
            except Exception:
                pass

        # Load existing agent traces
        agent_file = self.paths["json"] / "agent_observability.json"
        if agent_file.exists():
            try:
                data = json.loads(agent_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "agents" in data:
                    self.agent_records = data["agents"]
            except Exception:
                pass

    @contextmanager
    def time_stage(self, stage: str, metadata: dict[str, Any] | None = None):
        started = time.perf_counter()
        status = "success"
        error = None
        try:
            yield
        except Exception as exc:
            status = "error"
            error = repr(exc)
            raise
        finally:
            elapsed = time.perf_counter() - started
            self.record_runtime(stage, elapsed, status=status, metadata=metadata, error=error)

    def record_runtime(
        self,
        stage: str,
        seconds: float,
        status: str = "success",
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        # Check if record for this stage already exists, update or append
        record_idx = -1
        for idx, rec in enumerate(self.runtime_records):
            if rec.get("stage") == stage:
                record_idx = idx
                break

        new_record = {
            "stage": stage,
            "seconds": round(float(seconds), 6),
            "status": status,
            "metadata": metadata or {},
            "error": error,
            "recorded_at": datetime.utcnow().isoformat() + "Z",
        }

        if record_idx != -1:
            self.runtime_records[record_idx] = new_record
        else:
            self.runtime_records.append(new_record)
            
        self.flush()

    def record_agent(
        self,
        agent: str,
        input_payload: Any,
        output_payload: Any,
        reasoning: str = "",
        execution_time_seconds: float | None = None,
        status: str = "success",
    ) -> None:
        agent_idx = -1
        for idx, rec in enumerate(self.agent_records):
            if rec.get("agent") == agent:
                agent_idx = idx
                break

        new_record = {
            "agent": agent,
            "input": make_json_safe(input_payload),
            "output": make_json_safe(output_payload),
            "reasoning": reasoning,
            "execution_time_seconds": _safe_round(execution_time_seconds, 6),
            "status": status,
            "recorded_at": datetime.utcnow().isoformat() + "Z",
        }

        if agent_idx != -1:
            self.agent_records[agent_idx] = new_record
        else:
            self.agent_records.append(new_record)

        self.flush()

    def track_agent(
        self,
        agent_name: str,
        func: Callable[[dict[str, Any]], dict[str, Any]],
        stage_name: str | None = None,
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        stage = stage_name or agent_name

        def wrapped(state: dict[str, Any]) -> dict[str, Any]:
            log_path = self.workspace_dir / "log_file.txt"
            offset = log_path.stat().st_size if log_path.exists() else 0
            started = time.perf_counter()
            status = "success"
            error_text = ""
            output_state: dict[str, Any] | None = None
            try:
                output_state = func(state)
                return output_state
            except Exception:
                status = "error"
                error_text = traceback.format_exc(limit=5)
                raise
            finally:
                elapsed = time.perf_counter() - started
                reasoning = ""
                if log_path.exists():
                    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
                        handle.seek(offset)
                        reasoning = _extract_reasoning(handle.read())
                self.record_runtime(stage, elapsed, status=status, error=error_text or None)
                self.record_agent(
                    agent_name,
                    input_payload=state_summary(state),
                    output_payload=state_summary(output_state),
                    reasoning=reasoning,
                    execution_time_seconds=elapsed,
                    status=status,
                )

        return wrapped

    def flush(self) -> None:
        runtime_payload = normalize_runtime_metrics(self.runtime_records)
        write_json(self.paths["metrics"] / "runtime_metrics.json", runtime_payload)
        write_json(self.paths["json"] / "agent_observability.json", {"agents": self.agent_records})
        write_json(self.paths["debug"] / "agent_observability.json", {"agents": self.agent_records})


def _extract_reasoning(log_chunk: str) -> str:
    reasoning_blocks = []
    events = parse_pipeline_log(log_chunk)
    for event in events:
        if event["event"] == "REASONING":
            reasoning_blocks.append(event["content"].replace("->", "").strip())
    return "\n\n".join([b for b in reasoning_blocks if b])


def normalize_runtime_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_stage: dict[str, dict[str, Any]] = {}
    for record in records:
        stage = str(record.get("stage", "Unknown"))
        entry = by_stage.setdefault(
            stage,
            {
                "stage": stage,
                "total_seconds": 0.0,
                "runs": 0,
                "status_counts": {},
                "records": [],
            },
        )
        seconds = _safe_float(record.get("seconds")) or 0.0
        entry["total_seconds"] += seconds
        entry["runs"] += 1
        status = str(record.get("status", "unknown"))
        entry["status_counts"][status] = entry["status_counts"].get(status, 0) + 1
        entry["records"].append(record)

    for stage in REQUIRED_RUNTIME_STAGES:
        by_stage.setdefault(
            stage,
            {
                "stage": stage,
                "total_seconds": None,
                "runs": 0,
                "status_counts": {},
                "records": [],
                "note": "No independent timer was recorded for this stage.",
            },
        )

    total_observed = sum(
        entry["total_seconds"] or 0.0 for entry in by_stage.values() if entry.get("total_seconds") is not None
    )
    for entry in by_stage.values():
        if entry.get("total_seconds") is not None:
            entry["total_seconds"] = round(float(entry["total_seconds"]), 6)
            entry["runtime_share"] = round(entry["total_seconds"] / total_observed, 6) if total_observed else 0.0
    return {
        "total_observed_seconds": round(total_observed, 6),
        "stages": list(by_stage.values()),
        "records": records,
    }


def _load_dataset_fallback(dataset_dir: str | os.PathLike[str]) -> dict[str, Any]:
    dataset_path = Path(dataset_dir)
    state: dict[str, Any] = {}
    train_path = dataset_path / "train.csv"
    test_path = dataset_path / "test.csv"
    sample_path = dataset_path / "sample_submission.csv"
    if train_path.exists():
        train_total = pd.read_csv(train_path)
        if len(train_total) > 1:
            try:
                from sklearn.model_selection import train_test_split
                train, val = train_test_split(train_total, test_size=0.25, random_state=42)
            except Exception:
                train = train_total
                val = pd.DataFrame()
        else:
            train = train_total
            val = pd.DataFrame()
        state["train"] = train
        state["val"] = val
        state["_train_total"] = train_total
    if test_path.exists():
        state["test"] = pd.read_csv(test_path)
    if sample_path.exists():
        state["sample_sub"] = pd.read_csv(sample_path)
    desc_path = dataset_path / "description.txt"
    if desc_path.exists():
        raw = read_text(desc_path)
        state["ps"] = {
            "title": _regex_between(raw, r"Title:(.*?)Description:", default="Experiment"),
            "description": _regex_between(raw, r"Description:(.*?)Files:", default=""),
            "files": _regex_between(raw, r"Files:(.*)", default=""),
        }
    return state


def _regex_between(text: str, pattern: str, default: str = "") -> str:
    match = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else default


def _state_or_fallback(
    final_state: dict[str, Any] | None,
    initial_state: dict[str, Any] | None,
    dataset_dir: str | os.PathLike[str],
    workspace_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    fallback = _load_dataset_fallback(dataset_dir)
    initial = initial_state if isinstance(initial_state, dict) else fallback
    final = final_state if isinstance(final_state, dict) else {}
    merged_final = dict(fallback)
    merged_final.update(final)

    # Reconstruct from processed datasets if available on disk (artifact-first approach)
    for split in ["train", "val", "test"]:
        processed_path = workspace_dir / "artifacts" / f"{split}_processed.csv"
        if processed_path.exists() and (split not in merged_final or merged_final[split] is None or merged_final[split].empty):
            try:
                merged_final[split] = pd.read_csv(processed_path)
            except Exception:
                pass

    return merged_final, initial


def _infer_target(final_state: dict[str, Any], initial_state: dict[str, Any], workspace_dir: Path) -> str | None:
    target = final_state.get("target") or initial_state.get("target")
    if target and target != "NONE":
        return str(target)
        
    # Read from dataset_profile if available
    profile_path = workspace_dir / "json" / "dataset_profile.json"
    if profile_path.exists():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            val = profile.get("dataset_summary", {}).get("target_column")
            if val and val != "NONE":
                return val
        except Exception:
            pass

    train_total = initial_state.get("_train_total")
    train = train_total if isinstance(train_total, pd.DataFrame) else initial_state.get("train")
    test = initial_state.get("test")
    if not isinstance(test, pd.DataFrame):
        test = final_state.get("test")
    if isinstance(train, pd.DataFrame) and isinstance(test, pd.DataFrame):
        candidates = [c for c in train.columns if c not in test.columns]
        if candidates:
            return str(candidates[0])
    return None


def _infer_category(final_state: dict[str, Any], log_events: list[dict[str, Any]], workspace_dir: Path) -> str:
    if final_state.get("category"):
        return str(final_state["category"])
        
    profile_path = workspace_dir / "json" / "dataset_profile.json"
    if profile_path.exists():
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            val = profile.get("dataset_summary", {}).get("task_type")
            if val:
                return val
        except Exception:
            pass

    for event in log_events:
        if event["event"] == "TASK_DECIDED":
            match = re.search(r"Category predicted:\s*(.*)", event["content"])
            if match:
                return match.group(1).strip()
    return "Unknown"


def _detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    columns: list[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            columns.append(str(col))
            continue
        lower = str(col).lower()
        if any(token in lower for token in ["date", "time", "timestamp"]):
            columns.append(str(col))
            continue
        if pd.api.types.is_object_dtype(df[col]) or str(df[col].dtype) == "string":
            sample = df[col].dropna().astype(str).head(30)
            if sample.empty:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() >= 0.7:
                columns.append(str(col))
    return columns


def _detect_id_columns(df: pd.DataFrame) -> list[str]:
    ids = []
    for col in df.columns:
        unique_ratio = df[col].nunique(dropna=True) / max(1, len(df))
        if "id" in str(col).lower() and unique_ratio > 0.9:
            ids.append(str(col))
        elif unique_ratio > 0.995 and not pd.api.types.is_float_dtype(df[col]):
            ids.append(str(col))
    return ids


def build_dataset_profile(
    final_state: dict[str, Any],
    initial_state: dict[str, Any],
    log_events: list[dict[str, Any]],
    workspace_dir: Path
) -> dict[str, Any]:
    train = initial_state.get("train", pd.DataFrame())
    val = initial_state.get("val", pd.DataFrame())
    test = initial_state.get("test", pd.DataFrame())
    train_total = initial_state.get("_train_total")
    profile_df = train_total if isinstance(train_total, pd.DataFrame) else train
    if not isinstance(profile_df, pd.DataFrame):
        profile_df = pd.DataFrame()

    target = _infer_target(final_state, initial_state, workspace_dir)
    category = _infer_category(final_state, log_events, workspace_dir)

    numerical = [str(c) for c in profile_df.select_dtypes(include=[np.number]).columns if str(c) != str(target)]
    datetime_cols = _detect_datetime_columns(profile_df)
    categorical = [
        str(c)
        for c in profile_df.columns
        if str(c) != str(target)
        and str(c) not in numerical
        and str(c) not in datetime_cols
    ]
    id_cols = _detect_id_columns(profile_df)
    missing_count = profile_df.isna().sum().sort_values(ascending=False)
    missing_pct = (profile_df.isna().mean() * 100).sort_values(ascending=False)

    target_analysis: dict[str, Any] = {}
    if target and target in profile_df.columns:
        distribution = profile_df[target].value_counts(dropna=False).to_dict()
        target_analysis["class_distribution"] = {str(k): int(v) for k, v in distribution.items()}
        nonzero = [v for v in distribution.values() if v > 0]
        if nonzero and len(nonzero) > 1:
            target_analysis["class_imbalance_ratio"] = round(max(nonzero) / min(nonzero), 4)
        else:
            target_analysis["class_imbalance_ratio"] = None
    else:
        target_analysis["class_distribution"] = {}
        target_analysis["class_imbalance_ratio"] = None

    profile = {
        "dataset_summary": {
            "train_shape": list(train.shape) if isinstance(train, pd.DataFrame) else None,
            "validation_shape": list(val.shape) if isinstance(val, pd.DataFrame) else None,
            "test_shape": list(test.shape) if isinstance(test, pd.DataFrame) else None,
            "feature_count": int(max(0, profile_df.shape[1] - (1 if target in profile_df.columns else 0))),
            "target_column": target,
            "task_type": category,
        },
        "target_analysis": target_analysis,
        "feature_analysis": {
            "numerical_columns": numerical,
            "categorical_columns": categorical,
            "datetime_columns": datetime_cols,
            "id_columns": id_cols,
        },
        "missing_value_analysis": {
            "missing_count_per_column": {str(k): int(v) for k, v in missing_count.items()},
            "missing_percentage_per_column": {str(k): round(float(v), 4) for k, v in missing_pct.items()},
        },
    }
    return profile


def _save_fig(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    return str(path)


def _placeholder_figure(path: Path, title: str, message: str) -> str:
    plt.figure(figsize=(8, 4.5))
    plt.axis("off")
    plt.text(0.5, 0.62, title, ha="center", va="center", fontsize=16, weight="bold")
    plt.text(0.5, 0.42, "\n".join(wrap(message, 88)), ha="center", va="center", fontsize=10)
    return _save_fig(path)


def generate_dataset_profile_figures(
    profile: dict[str, Any],
    initial_state: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    figures: dict[str, str] = {}
    train_total = initial_state.get("_train_total")
    df = train_total if isinstance(train_total, pd.DataFrame) else initial_state.get("train", pd.DataFrame())
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    target = profile["dataset_summary"].get("target_column")

    class_path = figures_dir / "class_distribution.png"
    if target and target in df.columns:
        counts = df[target].value_counts(dropna=False)
        plt.figure(figsize=(7, 4.5))
        bars = plt.bar([str(x) for x in counts.index], counts.values, color="#2F6F73")
        plt.title("Class Distribution")
        plt.xlabel(str(target))
        plt.ylabel("Count")
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom")
        figures["class_distribution_chart"] = _save_fig(class_path)
    else:
        figures["class_distribution_chart"] = _placeholder_figure(
            class_path,
            "Class Distribution",
            "No target column was available for class distribution analysis.",
        )

    heatmap_path = figures_dir / "missing_values.png"
    if not df.empty and df.isna().sum().sum() > 0:
        sample = df.head(500)
        columns = df.columns[df.isna().any()].tolist()[:60]
        plt.figure(figsize=(max(8, len(columns) * 0.25), 5))
        plt.imshow(sample[columns].isna().T, aspect="auto", interpolation="nearest", cmap="Greys")
        plt.yticks(range(len(columns)), [str(c) for c in columns], fontsize=7)
        plt.xticks([])
        plt.title("Missing Value Matrix")
        plt.xlabel("Rows (first 500)")
        figures["missing_values"] = _save_fig(heatmap_path)
    else:
        figures["missing_values"] = _placeholder_figure(
            heatmap_path,
            "Missing Value Heatmap",
            "No missing values were detected in the profiled dataset.",
        )

    missing_bar_path = figures_dir / "missing_value_bar_chart.png"
    missing_pct = pd.Series(profile["missing_value_analysis"]["missing_percentage_per_column"])
    missing_pct = missing_pct[missing_pct > 0].head(25).sort_values()
    if not missing_pct.empty:
        plt.figure(figsize=(8, max(4, len(missing_pct) * 0.25)))
        plt.barh(missing_pct.index.astype(str), missing_pct.values, color="#A84C3D")
        plt.title("Missing Value Percentage by Column")
        plt.xlabel("Missing %")
        figures["missing_value_bar_chart"] = _save_fig(missing_bar_path)
    else:
        figures["missing_value_bar_chart"] = _placeholder_figure(
            missing_bar_path,
            "Missing Value Bar Chart",
            "No missing values were detected in the profiled dataset.",
        )

    type_path = figures_dir / "feature_type_distribution.png"
    type_counts = {
        "Numerical": len(profile["feature_analysis"]["numerical_columns"]),
        "Categorical": len(profile["feature_analysis"]["categorical_columns"]),
        "Datetime": len(profile["feature_analysis"]["datetime_columns"]),
        "ID": len(profile["feature_analysis"]["id_columns"]),
    }
    plt.figure(figsize=(7, 4.5))
    plt.bar(type_counts.keys(), type_counts.values(), color=["#2F6F73", "#C49A36", "#7C5D99", "#5C6670"])
    plt.title("Feature Type Distribution")
    plt.ylabel("Column Count")
    figures["feature_type_distribution"] = _save_fig(type_path)
    return figures


def _column_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for col in columns:
        if col not in df.columns:
            stats[col] = {"present": False}
            continue
        series = df[col]
        entry: dict[str, Any] = {
            "present": True,
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_percentage": round(float(series.isna().mean() * 100), 4),
            "unique_count": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            entry.update(
                {
                    "mean": _safe_round(series.mean()),
                    "std": _safe_round(series.std()),
                    "min": _safe_round(series.min()),
                    "max": _safe_round(series.max()),
                    "skewness": _safe_round(series.skew()),
                }
            )
        else:
            entry["top_values"] = {str(k): int(v) for k, v in series.value_counts(dropna=False).head(10).items()}
        stats[col] = entry
    return stats


def _events_by_name(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [event for event in events if event.get("event") == name]


def _parse_transformation_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed = []
    for idx, event in enumerate(events):
        if event["event"] not in {"TRANSFORMATION_APPLIED", "ENCODING_APPLIED"}:
            continue
        content = event["content"]
        tool = re.search(r"Tool:\s*(.*)", content)
        proposed = re.search(r"Proposed:\s*(.*)", content)
        approved = re.search(r"Approved:\s*(.*)", content)
        rejected = re.search(r"Rejected:\s*(.*)", content)
        reasoning = ""
        if idx + 1 < len(events) and events[idx + 1]["event"] == "REASONING":
            reasoning = events[idx + 1]["content"].replace("-> Reason:", "").replace("->", "").strip()
        parsed.append(
            {
                "event_type": event["event"],
                "tool": tool.group(1).strip() if tool else "unknown",
                "proposed_columns": _parse_literal_list(proposed.group(1)) if proposed else [],
                "affected_columns": _parse_literal_list(approved.group(1)) if approved else [],
                "rejected_columns": _parse_literal_list(rejected.group(1)) if rejected else [],
                "reason": reasoning,
            }
        )
    return parsed


def build_preprocessing_summary(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_train_total = initial_state.get("_train_total")
    raw_train = raw_train_total if isinstance(raw_train_total, pd.DataFrame) else initial_state.get("train", pd.DataFrame())
    final_train = final_state.get("train", pd.DataFrame())
    if not isinstance(raw_train, pd.DataFrame):
        raw_train = pd.DataFrame()
    if not isinstance(final_train, pd.DataFrame):
        final_train = pd.DataFrame()

    operations: list[dict[str, Any]] = []
    id_cols = _detect_id_columns(raw_train)
    operations.append(
        {
            "name": "ID Isolation",
            "affected_columns": id_cols,
            "reason": "Columns with ID-like names and near-unique values are treated as identifiers.",
            "before_statistics": _column_stats(raw_train, id_cols),
            "after_statistics": _column_stats(final_train, [c for c in id_cols if c in final_train.columns]),
        }
    )

    missing_events = _events_by_name(events, "MISSING_VALUE_TREATMENT")
    imputed_cols = sorted(set(re.findall(r"Imputed '([^']+)'", "\n".join(e["content"] for e in missing_events))))
    if not imputed_cols:
        imputed_cols = [str(c) for c in raw_train.columns if raw_train[c].isna().any()]
    operations.append(
        {
            "name": "Median/Categorical Imputation",
            "affected_columns": imputed_cols,
            "reason": "Missing numeric values are filled from training medians; categorical gaps use a Missing placeholder.",
            "before_statistics": _column_stats(raw_train, imputed_cols),
            "after_statistics": _column_stats(final_train, [c for c in imputed_cols if c in final_train.columns]),
            "raw_outputs": [e["content"] for e in missing_events],
        }
    )

    datetime_cols = _detect_datetime_columns(raw_train)
    if datetime_cols or _events_by_name(events, "DATETIME_DECOMPOSITION"):
        operations.append(
            {
                "name": "Datetime Decomposition",
                "affected_columns": datetime_cols,
                "reason": "Date-like fields are expanded into year, month, and day components.",
                "before_statistics": _column_stats(raw_train, datetime_cols),
                "after_statistics": _column_stats(final_train, [c for c in final_train.columns if any(str(c).startswith(f"{d}_") for d in datetime_cols)]),
                "raw_outputs": [e["content"] for e in _events_by_name(events, "DATETIME_DECOMPOSITION")],
            }
        )

    duplicate_event = _events_by_name(events, "DUPLICATE_REMOVAL")
    operations.append(
        {
            "name": "Duplicate Removal",
            "affected_columns": list(raw_train.columns),
            "reason": "Duplicate training rows can overweight repeated records and distort validation estimates.",
            "before_statistics": {"row_count": int(len(raw_train)), "duplicate_count": int(raw_train.duplicated().sum()) if not raw_train.empty else 0},
            "after_statistics": {"row_count": int(len(final_train)) if not final_train.empty else None},
            "raw_outputs": [e["content"] for e in duplicate_event],
        }
    )

    constant_cols = [str(c) for c in raw_train.columns if raw_train[c].nunique(dropna=False) <= 1]
    operations.append(
        {
            "name": "Constant Feature Removal",
            "affected_columns": constant_cols,
            "reason": "Constant columns carry no discriminatory signal for downstream models.",
            "before_statistics": _column_stats(raw_train, constant_cols),
            "after_statistics": _column_stats(final_train, [c for c in constant_cols if c in final_train.columns]),
            "raw_outputs": [e["content"] for e in _events_by_name(events, "CONSTANT_REMOVAL")],
        }
    )

    for transformation in _parse_transformation_events(events):
        columns = transformation["affected_columns"]
        name = transformation["tool"]
        before = _column_stats(raw_train, columns)
        after = _column_stats(final_train, [c for c in columns if c in final_train.columns])
        if name == "log_transform":
            op_name = "Log Transform"
        elif name == "label_encode":
            op_name = "Label Encoding"
        elif name == "frequency_encode":
            op_name = "Frequency Encoding"
        else:
            op_name = name
        operations.append(
            {
                "name": op_name,
                "tool": name,
                "affected_columns": columns,
                "reason": transformation["reason"],
                "before_statistics": before,
                "after_statistics": after,
                "rejected_columns": transformation["rejected_columns"],
            }
        )

    removal_events = _events_by_name(events, "UNENCODED_STRING_REMOVAL")
    removed = []
    for event in removal_events:
        match = re.search(r"Dropped remaining unencoded string columns:\s*(.*)", event["content"])
        if match:
            removed.extend(_parse_literal_list(match.group(1)))
    if removed:
        operations.append(
            {
                "name": "Unencoded String Removal",
                "affected_columns": removed,
                "reason": "Remaining string columns are removed to prevent model training failures.",
                "before_statistics": _column_stats(raw_train, removed),
                "after_statistics": _column_stats(final_train, removed),
                "raw_outputs": [e["content"] for e in removal_events],
            }
        )

    return {"operations": operations}


def generate_preprocessing_figures(
    preprocessing_summary: dict[str, Any],
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    figures_dir: Path,
) -> dict[str, str]:
    figures: dict[str, str] = {}
    raw_train_total = initial_state.get("_train_total")
    raw_train = raw_train_total if isinstance(raw_train_total, pd.DataFrame) else initial_state.get("train", pd.DataFrame())
    final_train = final_state.get("train", pd.DataFrame())
    if not isinstance(raw_train, pd.DataFrame):
        raw_train = pd.DataFrame()
    if not isinstance(final_train, pd.DataFrame):
        final_train = pd.DataFrame()

    log_columns = []
    encoded_columns = []
    for op in preprocessing_summary.get("operations", []):
        if op.get("tool") == "log_transform":
            log_columns.extend(op.get("affected_columns", []))
        if op.get("tool") in {"label_encode", "frequency_encode"}:
            encoded_columns.extend(op.get("affected_columns", []))

    skew_path = figures_dir / "skewness_comparison.png"
    common_numeric = [c for c in raw_train.columns if c in final_train.columns and pd.api.types.is_numeric_dtype(raw_train[c]) and pd.api.types.is_numeric_dtype(final_train[c])]
    if common_numeric:
        rows = []
        for col in common_numeric[:30]:
            before = _safe_float(raw_train[col].skew())
            after = _safe_float(final_train[col].skew())
            if before is not None and after is not None:
                rows.append((col, before, after))
        if rows:
            skew_df = pd.DataFrame(rows, columns=["column", "before", "after"]).set_index("column")
            skew_df = skew_df.reindex(skew_df["before"].abs().sort_values(ascending=False).head(20).index)
            plt.figure(figsize=(9, max(4, len(skew_df) * 0.28)))
            y = np.arange(len(skew_df))
            plt.barh(y - 0.18, skew_df["before"], height=0.35, label="Before", color="#A84C3D")
            plt.barh(y + 0.18, skew_df["after"], height=0.35, label="After", color="#2F6F73")
            plt.yticks(y, skew_df.index.astype(str), fontsize=8)
            plt.axvline(0, color="#555", linewidth=0.8)
            plt.title("Skewness Before/After Preprocessing")
            plt.legend()
            figures["skewness_comparison_plots"] = _save_fig(skew_path)
        else:
            figures["skewness_comparison_plots"] = _placeholder_figure(skew_path, "Skewness Comparison", "No comparable numeric skewness values were available.")
    else:
        figures["skewness_comparison_plots"] = _placeholder_figure(skew_path, "Skewness Comparison", "No comparable numeric columns were available.")

    dist_path = figures_dir / "log_transform_distributions.png"
    valid_log_cols = [c for c in log_columns if c in raw_train.columns and c in final_train.columns]
    if valid_log_cols:
        cols = valid_log_cols[:3]
        fig, axes = plt.subplots(len(cols), 2, figsize=(10, max(3, 2.5 * len(cols))))
        axes = np.array(axes).reshape(len(cols), 2)
        for row, col in enumerate(cols):
            axes[row, 0].hist(raw_train[col].dropna(), bins=30, color="#A84C3D", alpha=0.85)
            axes[row, 0].set_title(f"{col} before")
            axes[row, 1].hist(final_train[col].dropna(), bins=30, color="#2F6F73", alpha=0.85)
            axes[row, 1].set_title(f"{col} after")
        figures["distribution_before_after_log_transform"] = _save_fig(dist_path)
    else:
        figures["distribution_before_after_log_transform"] = _placeholder_figure(
            dist_path,
            "Log Transform Distribution",
            "No accepted log-transformed columns were found in both raw and final data.",
        )

    cat_path = figures_dir / "category_frequency_plots.png"
    valid_cat_cols = [c for c in encoded_columns if c in raw_train.columns]
    if valid_cat_cols:
        cols = valid_cat_cols[:4]
        fig, axes = plt.subplots(len(cols), 1, figsize=(9, max(3, 2.5 * len(cols))))
        axes = np.array(axes).reshape(-1)
        for ax, col in zip(axes, cols):
            counts = raw_train[col].astype(str).value_counts().head(12).sort_values()
            ax.barh(counts.index, counts.values, color="#C49A36")
            ax.set_title(f"{col} category frequency")
        figures["category_frequency_plots"] = _save_fig(cat_path)
    else:
        figures["category_frequency_plots"] = _placeholder_figure(
            cat_path,
            "Category Frequency Plots",
            "No encoded categorical columns were available for frequency visualization.",
        )
    return figures


def build_feature_engineering_results(events: list[dict[str, Any]]) -> dict[str, Any]:
    transformations = _parse_transformation_events(events)
    tool_results: list[dict[str, Any]] = []
    i = 0
    while i < len(events):
        event = events[i]
        if event["event"] != "TOOL_EVALUATED":
            i += 1
            continue
        content = event["content"]
        tool_match = re.search(r"Tool:\s*(.*)", content)
        decision_match = re.search(r"Decision:\s*(.*)", content)
        result = {
            "tool_name": tool_match.group(1).strip() if tool_match else "unknown",
            "decision": decision_match.group(1).strip() if decision_match else "UNKNOWN",
            "reasoning": "",
            "metrics_before": {},
            "metrics_after": {},
            "metric_deltas": {},
        }
        if i + 1 < len(events) and events[i + 1]["event"] == "METRIC_RESULT":
            metric_content = events[i + 1]["content"]
            old_match = re.search(r"Old:\s*(.*)", metric_content)
            new_match = re.search(r"New:\s*(.*)", metric_content)
            delta_match = re.search(r"Delta:\s*(.*)", metric_content)
            if old_match:
                result["metrics_before"] = _parse_metric_pairs(old_match.group(1))
            if new_match:
                result["metrics_after"] = _parse_metric_pairs(new_match.group(1))
            if delta_match:
                result["metric_deltas"] = _parse_delta_pairs(delta_match.group(1))
        if i + 2 < len(events) and events[i + 2]["event"] == "REASONING":
            result["reasoning"] = events[i + 2]["content"].strip()
        tool_results.append(result)
        i += 1

    return {
        "preprocessing_feature_transformations": transformations,
        "category_specific_tools": tool_results,
    }


def generate_feature_engineering_figures(results: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    tool_results = results.get("category_specific_tools", [])

    impact_path = figures_dir / "tool_impact_ranking.png"
    if tool_results:
        rows = []
        for item in tool_results:
            delta = item.get("metric_deltas", {})
            rows.append(
                {
                    "tool": item.get("tool_name", "unknown"),
                    "accuracy": delta.get("accuracy", 0.0),
                    "f1": delta.get("f1_score", delta.get("f1_score_macro", 0.0)),
                    "roc_auc": delta.get("roc_auc", 0.0),
                }
            )
        df = pd.DataFrame(rows)
        df["impact_score"] = df[["accuracy", "f1", "roc_auc"]].sum(axis=1)
        df = df.sort_values("impact_score").tail(20)
        plt.figure(figsize=(9, max(4, len(df) * 0.35)))
        y = np.arange(len(df))
        left = np.zeros(len(df))
        colors = ["#2F6F73", "#C49A36", "#7C5D99"]
        for metric, color in zip(["accuracy", "f1", "roc_auc"], colors):
            plt.barh(y, df[metric], left=left, label=metric, color=color)
            left += df[metric].values
        plt.yticks(y, df["tool"])
        plt.axvline(0, color="#444", linewidth=0.8)
        plt.title("Tool Impact Ranking")
        plt.xlabel("Metric Delta")
        plt.legend()
        figures["tool_impact_ranking"] = _save_fig(impact_path)
    else:
        figures["tool_impact_ranking"] = _placeholder_figure(impact_path, "Tool Impact Ranking", "No tool evaluation events were available.")

    timeline_path = figures_dir / "metric_progression_timeline.png"
    kept = [item for item in tool_results if str(item.get("decision", "")).upper() == "KEEP"]
    if kept:
        metric_names = sorted({m for item in kept for m in item.get("metrics_after", {}).keys()})
        preferred = [m for m in ["accuracy", "f1_score", "roc_auc", "rmse", "mae", "r2_score"] if m in metric_names]
        plot_metrics = preferred[:4] or metric_names[:4]
        plt.figure(figsize=(9, 5))
        x = np.arange(1, len(kept) + 1)
        for metric in plot_metrics:
            y = [item.get("metrics_after", {}).get(metric, np.nan) for item in kept]
            plt.plot(x, y, marker="o", label=metric)
        plt.xticks(x, [item.get("tool_name", "") for item in kept], rotation=35, ha="right")
        plt.title("Metric Progression Timeline")
        plt.ylabel("Metric Value")
        plt.legend()
        figures["metric_progression_timeline"] = _save_fig(timeline_path)
    else:
        figures["metric_progression_timeline"] = _placeholder_figure(timeline_path, "Metric Progression Timeline", "No accepted feature-engineering tools were recorded.")

    flow_path = figures_dir / "feature_engineering_flow_diagram.png"
    labels = ["Raw Data"]
    labels += [item.get("tool", item.get("tool_name", "tool")) for item in results.get("preprocessing_feature_transformations", [])]
    labels += [item.get("tool_name", "tool") for item in tool_results if str(item.get("decision", "")).upper() == "KEEP"]
    labels += ["Final Feature Matrix"]
    _draw_flow_diagram(flow_path, labels, "Feature Engineering Flow")
    figures["feature_engineering_flow_diagram"] = str(flow_path)
    return figures


def _draw_flow_diagram(path: Path, labels: list[str], title: str) -> None:
    labels = labels[:10]
    plt.figure(figsize=(11, 3.5))
    ax = plt.gca()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    xs = np.linspace(0.08, 0.92, len(labels))
    for idx, (x, label) in enumerate(zip(xs, labels)):
        width = min(0.16, max(0.09, 0.8 / max(1, len(labels))))
        box = FancyBboxPatch(
            (x - width / 2, 0.42),
            width,
            0.22,
            boxstyle="round,pad=0.018,rounding_size=0.015",
            facecolor="#F3F5F6",
            edgecolor="#2F6F73",
            linewidth=1.3,
        )
        ax.add_patch(box)
        ax.text(x, 0.53, "\n".join(wrap(str(label), 15)), ha="center", va="center", fontsize=8)
        if idx < len(labels) - 1:
            arrow = FancyArrowPatch((x + width / 2, 0.53), (xs[idx + 1] - width / 2, 0.53), arrowstyle="->", mutation_scale=12, color="#555")
            ax.add_patch(arrow)
    ax.text(0.5, 0.86, title, ha="center", va="center", fontsize=16, weight="bold")
    _save_fig(path)


def _read_flaml_training_log(paths: dict[str, Path]) -> list[dict[str, Any]]:
    candidates = [
        paths["debug"] / "flaml_training.log",
        paths["logs"] / "flaml_training.log",
        paths["workspace"] / "flaml_training.log",
    ]
    rows = []
    for candidate in candidates:
        if not candidate.exists():
            continue
        for line in read_text(candidate).splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        if rows:
            break
    return rows


def build_automl_trials(final_state: dict[str, Any], events: list[dict[str, Any]], paths: dict[str, Path]) -> dict[str, Any]:
    model = final_state.get("model") if final_state else None
    trials = _read_flaml_training_log(paths)
    normalized_trials = []
    for row in trials:
        normalized_trials.append(
            {
                "trial_id": row.get("record_id"),
                "model_name": row.get("learner"),
                "hyperparameters": row.get("config", {}),
                "validation_loss": _safe_round(row.get("validation_loss"), 6),
                "validation_score": None if row.get("validation_loss") is None else _safe_round(1.0 - float(row.get("validation_loss")), 6),
                "training_time": _safe_round(row.get("trial_time"), 6),
                "wall_clock_time": _safe_round(row.get("wall_clock_time"), 6),
                "sample_size": row.get("sample_size"),
            }
        )

    if not normalized_trials and model is not None:
        config_history = getattr(model, "config_history", None) or getattr(model, "_config_history", None)
        if isinstance(config_history, dict):
            for trial_id, value in config_history.items():
                try:
                    learner, config, wall_clock = value[:3]
                except Exception:
                    continue
                normalized_trials.append(
                    {
                        "trial_id": trial_id,
                        "model_name": learner,
                        "hyperparameters": config,
                        "validation_loss": None,
                        "validation_score": None,
                        "training_time": None,
                        "wall_clock_time": _safe_round(wall_clock, 6),
                    }
                )

    best_loss_per_estimator = {}
    best_config_per_estimator = {}
    if model is not None:
        best_loss_per_estimator = make_json_safe(getattr(model, "best_loss_per_estimator", {}) or {})
        best_config_per_estimator = make_json_safe(getattr(model, "best_config_per_estimator", {}) or {})

    if not best_loss_per_estimator:
        for event in _events_by_name(events, "MODEL_COMPARISON"):
            for line in event["content"].splitlines():
                match = re.search(r"\|\s*(.*?)\s*\|\s*Best Validation Loss:\s*([0-9.]+)", line)
                if match:
                    best_loss_per_estimator[match.group(1).strip()] = float(match.group(2))

    return {
        "framework": "FLAML" if model is not None or best_loss_per_estimator else "Unknown",
        "trials": normalized_trials,
        "best_loss_per_estimator": best_loss_per_estimator,
        "best_config_per_estimator": best_config_per_estimator,
        "best_estimator": getattr(model, "best_estimator", None) if model is not None else _model_selected_from_log(events),
        "best_loss": _safe_round(getattr(model, "best_loss", None), 6) if model is not None else None,
        "time_to_find_best_model": _safe_round(getattr(model, "time_to_find_best_model", None), 6) if model is not None else None,
    }


def _model_selected_from_log(events: list[dict[str, Any]]) -> str | None:
    for event in _events_by_name(events, "MODEL_SELECTED"):
        match = re.search(r"Best Algorithm:\s*(.*)", event["content"])
        if match:
            return match.group(1).strip()
    return None


def generate_automl_figures(automl_trials: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    model_path = figures_dir / "model_comparison_chart.png"
    losses = automl_trials.get("best_loss_per_estimator", {})
    if losses:
        # Map raw estimator codes to human-readable names
        mapping = {
            "lgbm": "LightGBM",
            "xgboost": "XGBoost",
            "catboost": "CatBoost",
            "rf": "Random Forest",
            "extra_tree": "Extra Trees",
            "lr": "Logistic Regression"
        }
        labels = [mapping.get(k.lower(), k) for k in losses.keys()]
        values = [float(v) for v in losses.values()]
        plt.figure(figsize=(8, 4.5))
        plt.bar(labels, values, color="#2F6F73")
        plt.title("Model Comparison by Best Validation Loss")
        plt.ylabel("Validation Loss (lower is better)")
        plt.xticks(rotation=25, ha="right")
        figures["model_comparison_chart"] = _save_fig(model_path)
    else:
        figures["model_comparison_chart"] = _placeholder_figure(model_path, "Model Comparison", "No AutoML model comparison values were available.")

    trials = pd.DataFrame(automl_trials.get("trials", []))
    val_path = figures_dir / "validation_loss_evolution.png"
    if not trials.empty and "validation_loss" in trials and trials["validation_loss"].notna().any():
        x = trials["wall_clock_time"] if "wall_clock_time" in trials and trials["wall_clock_time"].notna().any() else np.arange(len(trials))
        plt.figure(figsize=(8, 4.5))
        for learner, group in trials.groupby("model_name"):
            plt.plot(x.loc[group.index] if hasattr(x, "loc") else group.index, group["validation_loss"], marker="o", linewidth=1, label=str(learner))
        plt.title("Validation Loss Evolution")
        plt.xlabel("Wall Clock Time (s)" if "wall_clock_time" in trials else "Trial")
        plt.ylabel("Validation Loss")
        plt.legend()
        figures["validation_loss_evolution"] = _save_fig(val_path)
    else:
        figures["validation_loss_evolution"] = _placeholder_figure(val_path, "Validation Loss Evolution", "Per-trial validation losses were not available.")

    search_path = figures_dir / "search_progress_plot.png"
    if not trials.empty and "validation_loss" in trials and trials["validation_loss"].notna().any():
        sorted_trials = trials.sort_values("wall_clock_time") if "wall_clock_time" in trials else trials.copy()
        best = sorted_trials["validation_loss"].cummin()
        x = sorted_trials["wall_clock_time"] if "wall_clock_time" in sorted_trials else np.arange(len(sorted_trials))
        plt.figure(figsize=(8, 4.5))
        plt.plot(x, best, color="#A84C3D", marker="o")
        plt.title("AutoML Search Progress")
        plt.xlabel("Wall Clock Time (s)" if "wall_clock_time" in sorted_trials else "Trial")
        plt.ylabel("Best Validation Loss So Far")
        figures["search_progress_plot"] = _save_fig(search_path)
    else:
        figures["search_progress_plot"] = _placeholder_figure(search_path, "Search Progress", "Per-trial search progress was not available.")
    return figures


def _feature_names_for_model(model: Any, X: pd.DataFrame | None) -> list[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(x) for x in list(names)]
    if X is not None:
        return [str(c) for c in X.columns]
    return []


def _extract_feature_importance(model: Any, X: pd.DataFrame | None, y: pd.Series | None) -> list[dict[str, Any]]:
    if model is None:
        return []
    names = _feature_names_for_model(model, X)
    values = None
    for candidate in [model, getattr(model, "model", None), getattr(getattr(model, "model", None), "model", None), getattr(model, "estimator", None)]:
        if candidate is None:
            continue
        if hasattr(candidate, "feature_importances_"):
            values = getattr(candidate, "feature_importances_")
            break
        if hasattr(candidate, "coef_"):
            coef = np.asarray(getattr(candidate, "coef_"))
            values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
            break
    if values is None and X is not None and y is not None and len(X) > 5:
        try:
            sample_X = X.sample(min(800, len(X)), random_state=42)
            sample_y = y.loc[sample_X.index]
            result = permutation_importance(model, sample_X, sample_y, n_repeats=3, random_state=42, n_jobs=1)
            values = result.importances_mean
            names = [str(c) for c in sample_X.columns]
        except Exception:
            values = None
    if values is None:
        return []
    values = np.asarray(values).reshape(-1)
    if not names or len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]
    rows = [{"feature": name, "importance": _safe_round(value, 8)} for name, value in zip(names, values)]
    rows = [row for row in rows if row["importance"] is not None]
    rows.sort(key=lambda row: abs(row["importance"]), reverse=True)
    return rows


def _predict_validation_from_artifacts(workspace_dir: Path, category: str, target: str) -> dict[str, Any] | None:
    predictions_path = workspace_dir / "artifacts" / "validation_predictions.csv"
    if not predictions_path.exists():
        return None
    try:
        df = pd.read_csv(predictions_path)
        if "y_true" not in df.columns or "y_pred" not in df.columns:
            return None
        y_true = df["y_true"]
        y_pred = df["y_pred"]
        
        # Load feature importance if it exists
        feature_importance_path = workspace_dir / "artifacts" / "feature_importance.csv"
        feature_importances = []
        if feature_importance_path.exists():
            try:
                imp_df = pd.read_csv(feature_importance_path)
                feature_importances = imp_df.to_dict(orient="records")
            except Exception:
                pass

        probabilities = None
        positive_probability = None
        metrics = {}
        
        if "classification" in category.lower() or y_true.nunique(dropna=True) <= 20:
            if "y_probability" in df.columns:
                positive_probability = df["y_probability"].values
                probabilities = np.vstack([1.0 - positive_probability, positive_probability]).T
            
            metrics.update(
                {
                    "accuracy": _safe_round(accuracy_score(y_true, y_pred)),
                    "precision_weighted": _safe_round(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
                    "recall_weighted": _safe_round(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
                    "f1_weighted": _safe_round(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                }
            )
            if positive_probability is not None:
                try:
                    metrics["roc_auc"] = _safe_round(roc_auc_score(y_true, positive_probability))
                    metrics["log_loss"] = _safe_round(log_loss(y_true, probabilities))
                except Exception:
                    pass
        else:
            metrics.update(
                {
                    "rmse": _safe_round(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "mae": _safe_round(mean_absolute_error(y_true, y_pred)),
                }
            )
            
        return {
            "available": True,
            "y_true": y_true,
            "y_pred": pd.Series(y_pred, index=y_true.index, name="prediction"),
            "probabilities": probabilities,
            "positive_probability": positive_probability,
            "metrics": metrics,
            "feature_importances": feature_importances,
        }
    except Exception as e:
        print(f"Warning: Failed to load predictions from {predictions_path}: {e}")
        return None


def _predict_validation(final_state: dict[str, Any] | None, workspace_dir: Path) -> dict[str, Any]:
    # Check if final state is empty or None
    final_state = final_state or {}
    
    target = final_state.get("target")
    category = str(final_state.get("category", ""))
    
    # Resolve target and category offline if needed
    if not target or category == "":
        profile_path = workspace_dir / "json" / "dataset_profile.json"
        if profile_path.exists():
            try:
                profile_data = json.loads(profile_path.read_text(encoding="utf-8"))
                target = target or profile_data.get("dataset_summary", {}).get("target_column")
                category = category or profile_data.get("dataset_summary", {}).get("task_type")
            except Exception:
                pass
                
    # Artifact-first approach: load predictions directly from file
    artifact_preds = _predict_validation_from_artifacts(workspace_dir, category or "Classification", target or "Survived")
    if artifact_preds is not None:
        return artifact_preds

    model = final_state.get("model")
    val = final_state.get("val")
    train = final_state.get("train")
    if model is None or not isinstance(val, pd.DataFrame) or val.empty or not target or target not in val.columns:
        return {
            "available": False,
            "reason": "A fitted model and validation split with target column are required.",
        }
    X_val = val.drop(columns=[target], errors="ignore")
    y_true = val[target]
    y_pred = model.predict(X_val)
    probabilities = None
    positive_probability = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(X_val)
            arr = np.asarray(probabilities)
            if arr.ndim == 2 and arr.shape[1] == 2:
                positive_probability = arr[:, 1]
            elif arr.ndim == 1:
                positive_probability = arr
        except Exception:
            probabilities = None

    metrics = {}
    if "classification" in category.lower() or y_true.nunique(dropna=True) <= 20:
        metrics.update(
            {
                "accuracy": _safe_round(accuracy_score(y_true, y_pred)),
                "precision_weighted": _safe_round(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
                "recall_weighted": _safe_round(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
                "f1_weighted": _safe_round(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            }
        )
        if probabilities is not None:
            try:
                if np.asarray(probabilities).ndim == 2 and np.asarray(probabilities).shape[1] == 2:
                    metrics["roc_auc"] = _safe_round(roc_auc_score(y_true, positive_probability))
                    metrics["log_loss"] = _safe_round(log_loss(y_true, probabilities))
                elif np.asarray(probabilities).ndim == 2:
                    metrics["roc_auc_ovr_weighted"] = _safe_round(roc_auc_score(y_true, probabilities, multi_class="ovr", average="weighted"))
                    metrics["log_loss"] = _safe_round(log_loss(y_true, probabilities))
            except Exception:
                pass
    else:
        metrics.update(
            {
                "rmse": _safe_round(np.sqrt(mean_squared_error(y_true, y_pred))),
                "mae": _safe_round(mean_absolute_error(y_true, y_pred)),
            }
        )

    X_train = train.drop(columns=[target], errors="ignore") if isinstance(train, pd.DataFrame) and target in train.columns else None
    y_train = train[target] if isinstance(train, pd.DataFrame) and target in train.columns else None
    return {
        "available": True,
        "X_val": X_val,
        "y_true": y_true,
        "y_pred": pd.Series(y_pred, index=y_true.index, name="prediction"),
        "probabilities": probabilities,
        "positive_probability": positive_probability,
        "metrics": metrics,
        "feature_importances": _extract_feature_importance(model, X_train, y_train),
    }


def build_final_model_analysis(final_state: dict[str, Any] | None, prediction_result: dict[str, Any], workspace_dir: Path) -> dict[str, Any]:
    model = final_state.get("model") if final_state else None
    
    # Try loading final_model.json first if offline
    model_json_path = workspace_dir / "json" / "final_model.json"
    if model is None and model_json_path.exists():
        try:
            return json.loads(model_json_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    if model is None:
        return {
            "model_type": "Unknown",
            "hyperparameters": {},
            "validation_metrics": prediction_result.get("metrics", {}),
            "feature_importances": prediction_result.get("feature_importances", []),
            "shap_supported": False,
            "note": "Loaded from offline artifacts.",
        }

    params = {}
    if hasattr(model, "best_config"):
        params = getattr(model, "best_config", {}) or {}
    elif hasattr(model, "get_params"):
        try:
            params = model.get_params(deep=False)
        except Exception:
            params = {}
    return {
        "model_type": getattr(model, "best_estimator", None) or model.__class__.__name__,
        "hyperparameters": params,
        "validation_metrics": prediction_result.get("metrics", {}),
        "feature_importances": prediction_result.get("feature_importances", []),
        "shap_supported": _shap_available(),
    }


def _shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except Exception:
        return False


def generate_final_model_figures(final_model: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    importance_path = figures_dir / "top_20_feature_importance.png"
    importances = pd.DataFrame(final_model.get("feature_importances", []))
    if not importances.empty:
        importances = importances.head(20).sort_values("importance")
        plt.figure(figsize=(8, max(4, len(importances) * 0.3)))
        plt.barh(importances["feature"], importances["importance"], color="#2F6F73")
        plt.title("Top 20 Feature Importances")
        plt.xlabel("Importance")
        figures["top_20_feature_importance_chart"] = _save_fig(importance_path)
    else:
        figures["top_20_feature_importance_chart"] = _placeholder_figure(
            importance_path,
            "Top Feature Importances",
            "Feature importance values were not available from the final model.",
        )
        
    # Generate SHAP charts if supported
    shap_summary_path = figures_dir / "shap_summary.png"
    shap_waterfall_path = figures_dir / "shap_waterfall.png"
    
    if _shap_available() and "X_val" in final_model:
        try:
            import shap
            X_val = final_model["X_val"]
            model = final_model.get("model_object")
            if model is not None:
                estimator = getattr(model, "model", model)
                explainer = shap.Explainer(estimator, X_val)
                shap_values = explainer(X_val)
                
                plt.figure(figsize=(8, 5))
                shap.summary_plot(shap_values, X_val, show=False)
                plt.tight_layout()
                plt.savefig(shap_summary_path, dpi=180, bbox_inches="tight")
                plt.close()
                figures["shap_summary_plot"] = str(shap_summary_path)
                
                plt.figure(figsize=(8, 5))
                if hasattr(shap_values, "base_values"):
                    shap.plots.waterfall(shap_values[0], show=False)
                else:
                    shap.summary_plot(shap_values[0:1], X_val[0:1], show=False)
                plt.tight_layout()
                plt.savefig(shap_waterfall_path, dpi=180, bbox_inches="tight")
                plt.close()
                figures["shap_waterfall_examples"] = str(shap_waterfall_path)
        except Exception as e:
            print(f"SHAP generation failed: {e}")
            
    return figures


def build_predictions_json(prediction_result: dict[str, Any], paths: dict[str, Path]) -> dict[str, Any]:
    if not prediction_result.get("available"):
        return {"available": False, "reason": prediction_result.get("reason")}
    y_true = prediction_result["y_true"]
    y_pred = prediction_result["y_pred"]
    probabilities = prediction_result.get("probabilities")
    positive_probability = prediction_result.get("positive_probability")
    
    rows = []
    for i, idx in enumerate(y_true.index):
        row = {
            "index": make_json_safe(idx),
            "y_true": make_json_safe(y_true.iloc[i]),
            "y_pred": make_json_safe(y_pred.iloc[i]),
        }
        if positive_probability is not None:
            row["y_probability"] = make_json_safe(positive_probability[i])
        elif probabilities is not None:
            arr = np.asarray(probabilities)
            row["probabilities"] = make_json_safe(arr[i].tolist() if arr.ndim > 1 else arr[i])
        rows.append(row)

    # Save to artifacts/validation_predictions.csv
    pred_df = pd.DataFrame({
        "y_true": y_true.values,
        "y_pred": y_pred.values
    }, index=y_true.index)
    if positive_probability is not None:
        pred_df["y_probability"] = positive_probability
    
    pred_df.to_csv(paths["artifacts"] / "validation_predictions.csv", index=False)
    
    return {
        "available": True,
        "validation_metrics": prediction_result.get("metrics", {}),
        "predictions": rows,
    }


def generate_prediction_figures(prediction_result: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    y_true = prediction_result.get("y_true")
    y_pred = prediction_result.get("y_pred")
    positive_probability = prediction_result.get("positive_probability")

    cm_path = figures_dir / "confusion_matrix.png"
    roc_path = figures_dir / "roc_curve.png"
    pr_path = figures_dir / "precision_recall_curve.png"
    cal_path = figures_dir / "calibration_curve.png"
    hist_path = figures_dir / "prediction_distribution_histogram.png"

    if not prediction_result.get("available") or y_true is None or y_pred is None:
        message = prediction_result.get("reason", "Validation predictions were unavailable.")
        figures["confusion_matrix"] = _placeholder_figure(cm_path, "Confusion Matrix", message)
        figures["roc_curve"] = _placeholder_figure(roc_path, "ROC Curve", message)
        figures["precision_recall_curve"] = _placeholder_figure(pr_path, "Precision-Recall Curve", message)
        figures["calibration_curve"] = _placeholder_figure(cal_path, "Calibration Curve", message)
        figures["prediction_distribution_histogram"] = _placeholder_figure(hist_path, "Prediction Distribution", message)
        return figures

    unique = pd.Series(y_true).nunique(dropna=True)
    if unique <= 20:
        labels = sorted(pd.Series(y_true).dropna().unique().tolist())
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        plt.figure(figsize=(5.5, 5))
        plt.imshow(cm, cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.xticks(range(len(labels)), [str(x) for x in labels])
        plt.yticks(range(len(labels)), [str(x) for x in labels])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center", color="#222")
        figures["confusion_matrix"] = _save_fig(cm_path)
    else:
        figures["confusion_matrix"] = _placeholder_figure(cm_path, "Confusion Matrix", "The target appears continuous, so a confusion matrix is not applicable.")

    if positive_probability is not None and unique == 2:
        fpr, tpr, _ = roc_curve(y_true, positive_probability)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}", color="#2F6F73")
        plt.plot([0, 1], [0, 1], linestyle="--", color="#777")
        plt.title("ROC Curve")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend()
        figures["roc_curve"] = _save_fig(roc_path)

        precision, recall, _ = precision_recall_curve(y_true, positive_probability)
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, color="#A84C3D")
        plt.title("Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        figures["precision_recall_curve"] = _save_fig(pr_path)

        frac_pos, mean_pred = calibration_curve(y_true, positive_probability, n_bins=min(10, max(2, len(y_true) // 20)))
        plt.figure(figsize=(6, 5))
        plt.plot(mean_pred, frac_pos, marker="o", color="#7C5D99")
        plt.plot([0, 1], [0, 1], linestyle="--", color="#777")
        plt.title("Calibration Curve")
        plt.xlabel("Mean Predicted Probability")
        plt.ylabel("Observed Positive Fraction")
        figures["calibration_curve"] = _save_fig(cal_path)

        plt.figure(figsize=(7, 4.5))
        plt.hist(positive_probability, bins=25, color="#2F6F73", alpha=0.9)
        plt.title("Prediction Probability Distribution")
        plt.xlabel("Positive Class Probability")
        plt.ylabel("Count")
        figures["prediction_distribution_histogram"] = _save_fig(hist_path)
    else:
        figures["roc_curve"] = _placeholder_figure(roc_path, "ROC Curve", "Binary class probabilities were not available.")
        figures["precision_recall_curve"] = _placeholder_figure(pr_path, "Precision-Recall Curve", "Binary class probabilities were not available.")
        figures["calibration_curve"] = _placeholder_figure(cal_path, "Calibration Curve", "Binary class probabilities were not available.")
        plt.figure(figsize=(7, 4.5))
        plt.hist(pd.Series(y_pred).dropna(), bins=25, color="#2F6F73", alpha=0.9)
        plt.title("Prediction Distribution")
        plt.xlabel("Predicted Value")
        plt.ylabel("Count")
        figures["prediction_distribution_histogram"] = _save_fig(hist_path)
    return figures


def generate_runtime_figures(runtime_metrics: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    rows = [
        row
        for row in runtime_metrics.get("stages", [])
        if row.get("total_seconds") is not None and row.get("total_seconds", 0) > 0
    ]

    breakdown_path = figures_dir / "runtime_breakdown_chart.png"
    distribution_path = figures_dir / "pipeline_time_distribution.png"
    if rows:
        df = pd.DataFrame(rows).sort_values("total_seconds")
        plt.figure(figsize=(8, max(4, len(df) * 0.35)))
        plt.barh(df["stage"], df["total_seconds"], color="#5C6670")
        plt.title("Runtime Breakdown")
        plt.xlabel("Seconds")
        figures["runtime_breakdown_chart"] = _save_fig(breakdown_path)

        plt.figure(figsize=(6, 6))
        plt.pie(df["total_seconds"], labels=df["stage"], autopct="%1.1f%%", startangle=90)
        plt.title("Pipeline Time Distribution")
        figures["pipeline_time_distribution"] = _save_fig(distribution_path)
    else:
        figures["runtime_breakdown_chart"] = _placeholder_figure(breakdown_path, "Runtime Breakdown", "No runtime measurements were recorded for this run.")
        figures["pipeline_time_distribution"] = _placeholder_figure(distribution_path, "Pipeline Time Distribution", "No runtime measurements were recorded for this run.")
    return figures


def build_agent_observability(
    events: list[dict[str, Any]],
    tracker_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    def event_content(name: str) -> str:
        found = _events_by_name(events, name)
        return found[0]["content"] if found else ""

    fallback_agents = [
        {
            "agent": "Classifier Agent",
            "input": "Problem statement and sample submission schema",
            "output": event_content("TASK_DECIDED"),
            "reasoning": _nearest_reasoning_after(events, "TASK_DECIDED"),
            "execution_time_seconds": None,
        },
        {
            "agent": "Target Detection Agent",
            "input": "Problem statement, task category, and training columns",
            "output": event_content("TARGET_SELECTED"),
            "reasoning": _nearest_reasoning_after(events, "TARGET_SELECTED"),
            "execution_time_seconds": None,
        },
        {
            "agent": "Feature Approval Agent",
            "input": "Preprocessing proposals",
            "output": "\n\n".join(e["content"] for e in events if e["event"] in {"TRANSFORMATION_APPLIED", "ENCODING_APPLIED"}),
            "reasoning": "\n\n".join(_nearest_reasoning_after(events, e["event"]) for e in events if e["event"] in {"TRANSFORMATION_APPLIED", "ENCODING_APPLIED"}),
            "execution_time_seconds": None,
        },
        {
            "agent": "Feature Critic Agent",
            "input": "Before/after metrics for category-specific feature tools",
            "output": "\n\n".join(e["content"] for e in _events_by_name(events, "TOOL_EVALUATED")),
            "reasoning": "\n\n".join(e["content"] for e in _events_by_name(events, "REASONING")),
            "execution_time_seconds": None,
        },
        {"agent": "Planner Agent", "input": None, "output": None, "reasoning": "No planner trace was found in the ML pipeline log.", "execution_time_seconds": None},
        {"agent": "Writer Agent", "input": None, "output": None, "reasoning": "No writer trace was found in the ML pipeline log.", "execution_time_seconds": None},
        {"agent": "Reviewer Agent", "input": None, "output": None, "reasoning": "No reviewer trace was found in the ML pipeline log.", "execution_time_seconds": None},
    ]
    agents = list(tracker_records or [])
    present = {str(item.get("agent", "")).lower() for item in agents}
    for fallback in fallback_agents:
        if str(fallback.get("agent", "")).lower() not in present:
            agents.append(fallback)
    return {"agents": agents}


def _nearest_reasoning_after(events: list[dict[str, Any]], event_name: str) -> str:
    for idx, event in enumerate(events):
        if event["event"] == event_name:
            for later in events[idx + 1 : idx + 4]:
                if later["event"] == "REASONING":
                    return later["content"]
    return ""


def generate_agent_figures(agent_observability: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    path = figures_dir / "agent_decision_trace_diagram.png"
    agents = [item.get("agent", "Agent") for item in agent_observability.get("agents", [])]
    if not agents:
        agents = ["Classifier", "Target", "Feature Approval", "Feature Critic", "AutoML"]
    _draw_flow_diagram(path, agents[:9], "Agent Decision Trace")
    workflow_path = figures_dir / "agent_workflow_diagram.png"
    _draw_flow_diagram(workflow_path, ["Classifier", "Target Detection", "Preprocessing", "Feature Approval", "Critic", "AutoML", "Analyst", "Report"], "Agent Workflow")
    return {
        "agent_decision_trace_diagram": str(path),
        "agent_workflow_diagram": str(workflow_path),
    }


def build_rag_analysis(paths: dict[str, Path]) -> dict[str, Any]:
    chroma_path = paths["workspace"] / "chroma_srs_db"
    analysis = {
        "chunk_statistics": {
            "total_chunks": 0,
            "chunk_lengths": [],
            "topic_distribution": {},
            "collections": {},
        },
        "retrieval_statistics": {
            "retrieved_chunk_count": 0,
            "retrieval_score_distribution": [],
        },
        "available": False,
    }
    if not chroma_path.exists():
        analysis["note"] = "No ChromaDB directory was found in the workspace."
        return analysis
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(chroma_path))
        collections = client.list_collections()
        for collection_info in collections:
            collection_name = getattr(collection_info, "name", str(collection_info))
            collection = client.get_collection(collection_name)
            data = collection.get(include=["documents", "metadatas"])
            docs = data.get("documents", []) or []
            metas = data.get("metadatas", []) or []
            lengths = [len(str(doc).split()) for doc in docs]
            analysis["chunk_statistics"]["total_chunks"] += len(docs)
            analysis["chunk_statistics"]["chunk_lengths"].extend(lengths)
            analysis["chunk_statistics"]["collections"][collection_name] = {
                "count": len(docs),
                "mean_chunk_words": _safe_round(np.mean(lengths)) if lengths else None,
            }
            for meta in metas:
                topic = meta.get("topic") or meta.get("phase") or meta.get("section_type") or meta.get("event_type") or "unknown"
                topic = str(topic)
                topic_dist = analysis["chunk_statistics"]["topic_distribution"]
                topic_dist[topic] = topic_dist.get(topic, 0) + 1
        analysis["available"] = True
    except Exception as exc:
        analysis["note"] = f"ChromaDB analysis failed: {exc}"
    return analysis


def generate_rag_figures(rag_analysis: dict[str, Any], figures_dir: Path) -> dict[str, str]:
    figures: dict[str, str] = {}
    topic_path = figures_dir / "rag_topic_distribution_chart.png"
    topics = rag_analysis.get("chunk_statistics", {}).get("topic_distribution", {})
    if topics:
        series = pd.Series(topics).sort_values().tail(25)
        plt.figure(figsize=(8, max(4, len(series) * 0.25)))
        plt.barh(series.index.astype(str), series.values, color="#2F6F73")
        plt.title("RAG Topic Distribution")
        figures["topic_distribution_chart"] = _save_fig(topic_path)
    else:
        figures["topic_distribution_chart"] = _placeholder_figure(topic_path, "RAG Topic Distribution", rag_analysis.get("note", "No RAG topic metadata was available."))

    length_path = figures_dir / "rag_chunk_length_histogram.png"
    lengths = rag_analysis.get("chunk_statistics", {}).get("chunk_lengths", [])
    if lengths:
        plt.figure(figsize=(7, 4.5))
        plt.hist(lengths, bins=25, color="#C49A36")
        plt.title("RAG Chunk Length Histogram")
        plt.xlabel("Words per Chunk")
        plt.ylabel("Count")
        figures["chunk_length_histogram"] = _save_fig(length_path)
    else:
        figures["chunk_length_histogram"] = _placeholder_figure(length_path, "RAG Chunk Length Histogram", "No RAG chunks were available.")

    score_path = figures_dir / "rag_retrieval_score_distribution.png"
    scores = rag_analysis.get("retrieval_statistics", {}).get("retrieval_score_distribution", [])
    if scores:
        plt.figure(figsize=(7, 4.5))
        plt.hist(scores, bins=25, color="#7C5D99")
        plt.title("Retrieval Score Distribution")
        plt.xlabel("Retrieval Score")
        plt.ylabel("Count")
        figures["retrieval_score_distribution"] = _save_fig(score_path)
    else:
        figures["retrieval_score_distribution"] = _placeholder_figure(score_path, "Retrieval Score Distribution", "No retrieval score trace was recorded.")
    return figures


def generate_architecture_figures(figures_dir: Path) -> dict[str, str]:
    pipeline_path = figures_dir / "pipeline_architecture_diagram.png"
    _draw_flow_diagram(
        pipeline_path,
        ["CSV Input", "Profiling", "Preprocessing", "Feature Tools", "AutoML", "Prediction Analysis", "Research Analyst", "PDF Report"],
        "Pipeline Architecture",
    )
    return {"pipeline_architecture_diagram": str(pipeline_path)}


def generate_research_insights(
    dataset_profile: dict[str, Any],
    feature_results: dict[str, Any],
    final_model: dict[str, Any],
    automl_trials: dict[str, Any],
    preprocessing_summary: dict[str, Any],
) -> dict[str, Any]:
    metrics = final_model.get("validation_metrics", {})
    important = final_model.get("feature_importances", [])[:10]
    tools = feature_results.get("category_specific_tools", [])
    ranked_tools = sorted(
        tools,
        key=lambda item: sum(float(v) for v in item.get("metric_deltas", {}).values() if isinstance(v, (int, float))),
        reverse=True,
    )
    strongest = ranked_tools[0] if ranked_tools else None
    weakest = ranked_tools[-1] if ranked_tools else None
    missing_cols = [
        col
        for col, pct in dataset_profile.get("missing_value_analysis", {}).get("missing_percentage_per_column", {}).items()
        if pct and pct > 0
    ]
    id_cols = dataset_profile.get("feature_analysis", {}).get("id_columns", [])
    imbalance = dataset_profile.get("target_analysis", {}).get("class_imbalance_ratio")

    leakage_risks = []
    if id_cols:
        leakage_risks.append(f"ID-like columns detected: {', '.join(id_cols[:8])}. These should remain excluded from target-derived transformations.")
    removed = [
        op.get("affected_columns", [])
        for op in preprocessing_summary.get("operations", [])
        if "leak" in str(op.get("name", "")).lower() or "Unencoded" in str(op.get("name", ""))
    ]
    if removed:
        leakage_risks.append("Some columns were removed or guarded during preprocessing; review these decisions in preprocessing_summary.json.")
    if not leakage_risks:
        leakage_risks.append("No explicit leakage signal was captured, but high-cardinality identifiers and post-outcome fields should still be audited.")

    insights = {
        "key_findings": [
            f"Task type: {dataset_profile.get('dataset_summary', {}).get('task_type', 'Unknown')}.",
            f"Final model: {final_model.get('model_type') or automl_trials.get('best_estimator') or 'Unavailable'}.",
            f"Validation metrics: {metrics or 'No fitted model metrics were available in this reporting context.'}",
        ],
        "strongest_transformation": strongest or "No category-specific transformation impact was recorded.",
        "weakest_transformation": weakest or "No category-specific transformation impact was recorded.",
        "most_important_features": important or "Feature importance was unavailable for the final model.",
        "potential_leakage_risks": leakage_risks,
        "generalization_risks": [
            f"Class imbalance ratio is {imbalance}." if imbalance else "Class imbalance could not be estimated.",
            f"{len(missing_cols)} columns contained missing values before preprocessing." if missing_cols else "No missing-value burden was detected in profiling.",
            "Validation quality depends on the fixed random split; cross-validation should be considered for small datasets.",
        ],
        "dataset_limitations": [
            f"Train split shape: {dataset_profile.get('dataset_summary', {}).get('train_shape')}.",
            f"Validation split shape: {dataset_profile.get('dataset_summary', {}).get('validation_shape')}.",
            "Dataset-level bias cannot be ruled out from tabular statistics alone.",
        ],
        "recommended_future_experiments": [
            "Run repeated stratified validation or cross-validation to estimate metric variance.",
            "Add ablation experiments for high-impact transformations.",
            "Track calibration and threshold optimization when probability outputs drive decisions.",
        ],
        "automl_recommendations": [
            "Persist FLAML training logs on every run so all trial losses and timings remain auditable.",
            "Compare the winning estimator against a small fixed baseline model for regression detection.",
            "Increase the AutoML budget after feature engineering stabilizes.",
        ],
        "feature_engineering_recommendations": [
            "Keep transformations only when they improve validation behavior or reduce credible leakage/robustness risk.",
            "Add domain-specific features and measure each with before/after metrics.",
            "Store exact encoding maps for reproducibility in future runs.",
        ],
    }
    return insights


def _latex_escape(text: Any) -> str:
    text = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _to_latex_table(title: str, headers: list[str], rows: list[list[Any]]) -> str:
    align = "l" * len(headers)
    tex_lines = [
        "\\begin{table}[H]",
        "\\centering",
        f"\\caption{{{_latex_escape(title)}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(f"\\textbf{{{_latex_escape(h)}}}" for h in headers) + " \\\\",
        "\\midrule"
    ]
    for row in rows:
        tex_lines.append(" & ".join(_latex_escape(cell) for cell in row) + " \\\\")
    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    return "\n".join(tex_lines)


def generate_latex_report(
    paths: dict[str, Path],
    dataset_profile: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    feature_results: dict[str, Any],
    automl_trials: dict[str, Any],
    final_model: dict[str, Any],
    predictions: dict[str, Any],
    runtime_metrics: dict[str, Any],
    agent_observability: dict[str, Any],
    rag_analysis: dict[str, Any],
    research_insights: dict[str, Any],
    figure_index: dict[str, str],
    quality_score: dict[str, Any],
    executive_summary: dict[str, Any]
) -> Path:
    title = dataset_profile.get("dataset_summary", {}).get("task_type", "ML Experiment")
    target = dataset_profile.get("dataset_summary", {}).get("target_column", "Unknown")
    generated = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    # Generate the LaTeX parts dynamically
    # 1. Dataset Overview Table
    summary = dataset_profile.get("dataset_summary", {})
    overview_table = _to_latex_table(
        "Dataset Summary Details",
        ["Property", "Value"],
        [[k, str(v)] for k, v in summary.items()]
    )

    # 2. Validation Metrics Table
    metrics_dict = final_model.get("validation_metrics") or predictions.get("validation_metrics") or {}
    metrics_table = _to_latex_table(
        "Model Validation Metric Results",
        ["Metric", "Value"],
        [[k, f"{v:.4f}" if isinstance(v, (int, float)) else str(v)] for k, v in metrics_dict.items()]
    )

    # 3. Model Comparison Table
    losses = automl_trials.get("best_loss_per_estimator", {})
    model_compare_table = _to_latex_table(
        "AutoML Search Model Loss Comparison",
        ["Model Learner", "Best Validation Loss"],
        [[k, f"{v:.4f}" if isinstance(v, (int, float)) else str(v)] for k, v in losses.items()]
    )

    # 4. Preprocessing Table
    preprocessing_rows = [
        [op.get("name", "Unknown"), ", ".join(map(str, op.get("affected_columns", [])[:6])), op.get("reason", "")[:120]]
        for op in preprocessing_summary.get("operations", [])
    ]
    preprocessing_table = _to_latex_table(
        "Preprocessing Pipeline Transformations",
        ["Operation", "Target Columns", "Justification"],
        preprocessing_rows
    )

    # 5. Feature Engineering Table
    tool_rows = [
        [
            item.get("tool_name", "Unknown"),
            item.get("decision", "Unknown"),
            ", ".join(f"{k}: {v:+.4f}" for k, v in item.get("metric_deltas", {}).items()),
            item.get("reasoning", "")[:120]
        ]
        for item in feature_results.get("category_specific_tools", [])
    ]
    feature_table = _to_latex_table(
        "Feature Engineering Category-Specific Tools",
        ["Tool", "Decision", "Deltas", "Reasoning Critic"],
        tool_rows
    )

    # 6. Feature Importances Table
    imp_rows = [
        [str(item.get("feature", "N/A")), f"{item.get('importance', 0.0):.6f}", str(idx+1)]
        for idx, item in enumerate(final_model.get("feature_importances", [])[:15])
    ]
    importance_table = _to_latex_table(
        "Top Model Feature Importances",
        ["Feature", "Relative Importance Value", "Rank"],
        imp_rows
    )

    # 7. Agent Observability Table
    agent_rows = [
        [item.get("agent", "Agent"), f"{item.get('execution_time_seconds', 0.0):.2f}s" if item.get('execution_time_seconds') else "N/A", item.get("status", "success"), item.get("reasoning", "")[:120]]
        for item in agent_observability.get("agents", [])
    ]
    agent_table = _to_latex_table(
        "Agent Decision Traces and Runtimes",
        ["Agent", "Runtime", "Status", "Reasoning Summary"],
        agent_rows
    )

    # Create Figures LaTeX Helper
    def get_fig_tex(fig_name: str, caption: str, width: float = 0.8) -> str:
        fig_path = figure_index.get(fig_name)
        if not fig_path or not Path(fig_path).exists():
            return f"% Figure {fig_name} missing\n"
        rel_path = os.path.relpath(fig_path, paths["latex"]).replace("\\", "/")
        return (
            "\\begin{figure}[H]\n"
            "\\centering\n"
            f"\\includegraphics[width={width}\\linewidth]{{\\detokenize{{{rel_path}}}}}\n"
            f"\\caption{{{_latex_escape(caption)}}}\n"
            "\\end{figure}\n"
        )

    # Read commentary
    commentary_text = read_text(paths["reports"] / "research_commentary.md")
    
    # Load cross-run index
    cross_run_text = "No cross-run history tracking was available."
    history_file = paths["workspace"].parent / "historical_runs" / "cross_run_analysis.json"
    if history_file.exists():
        try:
            hist_data = json.loads(history_file.read_text(encoding="utf-8"))
            cross_run_text = "\n".join(f"- {x}" for x in hist_data.get("cross_challenge_insights", []))
        except Exception:
            pass

    tex = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[a4paper,margin=1in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{float}",
        r"\usepackage{booktabs}",
        r"\usepackage{longtable}",
        r"\usepackage{xcolor}",
        r"\usepackage{hyperref}",
        r"\usepackage{listings}",
        r"\definecolor{reportblue}{HTML}{2F6F73}",
        r"\hypersetup{colorlinks=true,linkcolor=reportblue,urlcolor=reportblue}",
        r"\lstset{basicstyle=\ttfamily\small,breaklines=true,frame=single}",
        r"\begin{document}",
        
        # Title Page
        r"\begin{titlepage}",
        r"\centering",
        r"{\Huge\bfseries ML Experimentation \& Research Report\par}",
        r"\vspace{0.6cm}",
        f"{{\\Large Task Type: {title}\\par}}",
        r"\vspace{0.2cm}",
        f"{{\\large Target Column: {target}\\par}}",
        r"\vspace{0.4cm}",
        f"{{\\large Report Completeness Quality Score: {quality_score.get('overall_score', 0)}/100\\par}}",
        r"\vfill",
        get_fig_tex("executive_dashboard", "Executive Summary Metrics Dashboard", width=0.9),
        r"\vfill",
        f"{{\\large Date Generated: {generated}\\par}}",
        r"\end{titlepage}",
        
        r"\tableofcontents",
        r"\newpage",
        
        r"\section{Abstract}",
        r"This publication-grade technical report compiles metrics, diagnostics, transformations, search histories, and LLM-synthesized commentary generated dynamically across the ML solver and software specification pipeline.",
        
        r"\section{Executive Summary}",
        f"The autonomous solver identified **{final_model.get('model_type')}** as the optimal model for the *{target}* task. The pipeline achieved an overall completeness score of **{quality_score.get('overall_score', 0)}/100** based on tracked metadata checks.",
        get_fig_tex("pipeline_architecture_diagram", "Pipeline End-to-End Execution Flow"),
        
        r"\section{Dataset Overview}",
        overview_table,
        
        r"\section{Data Profiling}",
        r"Richer EDA profiling was completed on features to verify missing ratios and distributions before modeling.",
        get_fig_tex("missing_values", "Missing Values Matrix Check"),
        get_fig_tex("feature_type_distribution", "Distribution of Input Features by Data Type"),
        
        r"\section{Challenge Understanding}",
        f"We formulate this challenge as a {title} task predicting target column *{target}*.",
        
        r"\section{Target Analysis}",
        r"The target variable column was analyzed for class frequency distributions and imbalances.",
        get_fig_tex("class_distribution_chart", "Class / Label Target Value Frequencies"),
        
        r"\section{Preprocessing Analysis}",
        preprocessing_table,
        get_fig_tex("skewness_comparison_plots", "Feature Skewness Before/After Transformations"),
        get_fig_tex("log_transform_distributions", "Impact of Log Transformations on Selected Features"),
        
        r"\section{Feature Engineering Analysis}",
        r"Feature engineering tools were dynamically evaluated by the agent Critic using metric deltas.",
        get_fig_tex("feature_engineering_flow_diagram", "Feature Pipeline Node Flow Diagram"),
        
        r"\section{Tool Impact Evaluation}",
        feature_table,
        get_fig_tex("tool_impact_ranking", "Ranked Feature Tool Contribution on Baseline metrics"),
        get_fig_tex("metric_progression_timeline", "Search Metric Progression across Accepted Tools"),
        
        r"\section{AutoML Search Analysis}",
        model_compare_table,
        get_fig_tex("automl_search_progress", "Validation Loss across Trials during Hyperparameter Search"),
        get_fig_tex("automl_best_so_far_curve", "AutoML Search Loss Convergence Curve"),
        get_fig_tex("model_family_distribution", "Model Trial Families Explored by FLAML"),
        
        r"\section{Model Comparison}",
        r"The AutoML budget compared LightGBM, XGBoost, CatBoost, and RandomForest models.",
        get_fig_tex("model_comparison_chart", "Algorithm Validation Loss Performance comparison"),
        
        r"\section{Final Model Analysis}",
        r"The final model details, hyperparameter configuration, and feature diagnostics are shown below.",
        get_fig_tex("top_20_feature_importance_chart", "Top 20 Feature Importance Rankings"),
        get_fig_tex("shap_summary_plot", "SHAP Feature Contribution Summary Plot"),
        get_fig_tex("shap_waterfall_examples", "SHAP Instance Prediction Waterfall Explanations"),
        
        r"\section{Feature Importance Analysis}",
        importance_table,
        
        r"\section{Prediction Analysis}",
        metrics_table,
        get_fig_tex("confusion_matrix", "Confusion Matrix on Validation Set"),
        get_fig_tex("roc_curve", "Receiver Operating Characteristic (ROC) Curve"),
        get_fig_tex("precision_recall_curve", "Precision-Recall (PR) Curve"),
        get_fig_tex("calibration_curve", "Probability Calibration Curve"),
        get_fig_tex("prediction_distribution_histogram", "Validation Pred Probability Histograms"),
        get_fig_tex("uncertainty_distribution", "Validation Prediction Uncertainty / Error Distributions"),
        
        r"\section{Error Analysis}",
        r"A detailed error analysis was conducted on the validation split. Worst predictions and highest-confidence mistakes are highlighted below.",
        r"\begin{lstlisting}[language=json]",
        read_text(paths["json"] / "error_analysis.json")[:2000],
        r"\end{lstlisting}",
        
        r"\section{Runtime Analysis}",
        r"Execution runtimes were tracked across all stages using the ExperimentRunTracker wrapper.",
        get_fig_tex("runtime_breakdown_chart", "Task Run Time Breakdown (seconds)"),
        get_fig_tex("pipeline_time_distribution", "Pipeline Share Time Percentages"),
        
        r"\section{Agent Decision Analysis}",
        agent_table,
        get_fig_tex("agent_decision_trace_diagram", "Agent Decision Sequence Trace"),
        get_fig_tex("agent_workflow_diagram", "Agent Workflow Graph Mapping"),
        get_fig_tex("agent_decision_flow_diagram", "Vertical Agent Run Summaries Flowchart"),
        
        r"\section{RAG Analysis}",
        r"ChromaDB log chunk summaries, Kaggle context, and reference style card collections stats.",
        get_fig_tex("topic_distribution_chart", "Index Collection Topic Distributions"),
        get_fig_tex("chunk_length_histogram", "Distributions of Document Chunk Word Lengths"),
        get_fig_tex("retrieval_score_distribution", "RAG Retrieval Score Distributions"),
        
        r"\section{AI Research Commentary}",
        r"The technical findings, risks, and commentary synthesized by the local LLM Research Analyst:",
        r"\begin{lstlisting}[language=markdown]",
        commentary_text[:5000],
        r"\end{lstlisting}",
        
        r"\section{Cross-Challenge Insights}",
        r"Insights and model comparative performance history across challenges tracked on this system:",
        cross_run_text,
        get_fig_tex("model_usage_frequency", "Wins Frequency by Model Family Across Runs", width=0.7),
        get_fig_tex("performance_across_runs", "Performance Trend Across Challenge Runs", width=0.7),
        get_fig_tex("runtime_across_runs", "Runtime Evolution Across Runs", width=0.7),
        
        r"\section{Future Improvements}",
        r"Based on error analysis, we recommend: Stratified CV, custom engineering interaction matrices, and threshold tuning.",
        
        r"\section{Reproducibility}",
        r"Configuration metadata to replicate this experiment:",
        r"\begin{lstlisting}[language=json]",
        read_text(paths["json"] / "reproducibility.json"),
        r"\end{lstlisting}",
        
        r"\section{Conclusion}",
        r"The autonomous pipeline successfully completed modeling, documentation ingestion, and generated complete empirical metrics.",
        
        r"\section{Appendix}",
        r"Refer to workspace subdirs json, metrics, artifacts, latex, figures for source data.",
        
        r"\end{document}"
    ]

    tex_path = paths["latex"] / "report.tex"
    tex_path.write_text("\n".join(line for line in tex if line is not None), encoding="utf-8")
    shutil.copy2(tex_path, paths["reports"] / "report.tex")
    shutil.copy2(tex_path, paths["workspace"] / "report.tex")
    return tex_path


def _pdf_add_title_page(pdf: PdfPages, dataset_profile: dict[str, Any], quality_score: dict[str, Any], figures_dir: Path) -> None:
    summary = dataset_profile.get("dataset_summary", {})
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.88, "Automated ML Experiment Report", ha="center", fontsize=24, weight="bold", color="#2F6F73")
    ax.text(0.5, 0.83, str(summary.get("task_type", "ML Experiment")), ha="center", fontsize=15)
    ax.text(0.5, 0.79, f"Target: {summary.get('target_column', 'Unknown')}", ha="center", fontsize=12)
    ax.text(0.5, 0.75, f"Report Quality Score: {quality_score.get('overall_score', 0)}/100", ha="center", fontsize=13, weight="semibold")
    
    # Embed the Executive Dashboard image on the front page if it exists!
    dash_img_path = figures_dir / "executive_dashboard.png"
    if dash_img_path.exists():
        img = plt.imread(dash_img_path)
        ax.imshow(img, extent=[0.05, 0.95, 0.15, 0.68], aspect="auto")
        
    ax.text(0.5, 0.08, f"Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}", ha="center", fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_add_text_page(pdf: PdfPages, title: str, paragraphs: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.06, 0.95, title, fontsize=18, weight="bold", color="#2F6F73", va="top")
    y = 0.89
    for paragraph in paragraphs:
        wrapped = wrap(str(paragraph), 95) or [""]
        for line in wrapped:
            ax.text(0.06, y, line, fontsize=9.5, va="top")
            y -= 0.024
            if y < 0.08:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                ax = fig.add_subplot(111)
                ax.axis("off")
                y = 0.94
        y -= 0.018
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_add_table_page(pdf: PdfPages, title: str, rows: list[list[Any]], columns: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.06, 0.96, title, fontsize=18, weight="bold", color="#2F6F73", va="top")
    if not rows:
        rows = [["No records available for this section."] + [""] * (max(1, len(columns)) - 1)]
    table = ax.table(
        cellText=[[str(cell)[:80] for cell in row] for row in rows[:28]],
        colLabels=columns,
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=[0.06, 0.12, 0.88, 0.78],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _pdf_add_figure_page(pdf: PdfPages, title: str, figure_path: str) -> None:
    path = Path(figure_path)
    if not path.exists():
        return
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.06, 0.96, title, fontsize=17, weight="bold", color="#2F6F73", va="top")
    img = plt.imread(path)
    ax.imshow(img, extent=[0.06, 0.94, 0.14, 0.88], aspect="auto")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def generate_pdf_report(
    paths: dict[str, Path],
    dataset_profile: dict[str, Any],
    preprocessing_summary: dict[str, Any],
    feature_results: dict[str, Any],
    automl_trials: dict[str, Any],
    final_model: dict[str, Any],
    predictions: dict[str, Any],
    runtime_metrics: dict[str, Any],
    agent_observability: dict[str, Any],
    rag_analysis: dict[str, Any],
    research_insights: dict[str, Any],
    figure_index: dict[str, str],
    quality_score: dict[str, Any]
) -> Path:
    pdf_path = paths["reports"] / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        _pdf_add_title_page(pdf, dataset_profile, quality_score, paths["figures"])
        _pdf_add_text_page(
            pdf,
            "Abstract and Executive Summary",
            [
                "This report was generated automatically after the pipeline run from structured JSON, metrics, model outputs, figures, logs, and agent traces.",
                f"Report Quality Completeness Score: {quality_score.get('overall_score', 0)}/100",
                *research_insights.get("key_findings", []),
            ],
        )
        summary = dataset_profile.get("dataset_summary", {})
        _pdf_add_table_page(pdf, "Dataset Overview", [[k, v] for k, v in summary.items()], ["Field", "Value"])
        _pdf_add_table_page(
            pdf,
            "Validation Metrics",
            [[k, v] for k, v in (final_model.get("validation_metrics") or predictions.get("validation_metrics") or {}).items()],
            ["Metric", "Value"],
        )
        _pdf_add_table_page(
            pdf,
            "AutoML Model Comparison",
            [[k, v] for k, v in automl_trials.get("best_loss_per_estimator", {}).items()],
            ["Model", "Best Validation Loss"],
        )
        preprocessing_rows = [
            [op.get("name"), ", ".join(map(str, op.get("affected_columns", [])[:8])), op.get("reason", "")[:160]]
            for op in preprocessing_summary.get("operations", [])
        ]
        _pdf_add_table_page(pdf, "Preprocessing Operations", preprocessing_rows, ["Operation", "Columns", "Reason"])
        tool_rows = [
            [
                item.get("tool_name"),
                item.get("decision"),
                item.get("metric_deltas"),
                item.get("reasoning", "")[:140],
            ]
            for item in feature_results.get("category_specific_tools", [])
        ]
        _pdf_add_table_page(pdf, "Feature Tool Impact", tool_rows, ["Tool", "Decision", "Deltas", "Reason"])
        _pdf_add_text_page(
            pdf,
            "AI Research Commentary",
            [
                f"Strongest transformation: {research_insights.get('strongest_transformation')}",
                f"Weakest transformation: {research_insights.get('weakest_transformation')}",
                f"Potential leakage risks: {research_insights.get('potential_leakage_risks')}",
                f"Generalization risks: {research_insights.get('generalization_risks')}",
                f"Future experiments: {research_insights.get('recommended_future_experiments')}",
            ],
        )
        for name, fig_path in figure_index.items():
            # Skip dashboard since it's on front cover
            if name == "executive_dashboard":
                continue
            _pdf_add_figure_page(pdf, name.replace("_", " ").title(), fig_path)
            
        _pdf_add_text_page(
            pdf,
            "Appendix",
            [
                "Generated artifact directories: logs, metrics, artifacts, figures, reports, latex, json, and debug.",
                f"RAG chunk statistics: {rag_analysis.get('chunk_statistics', {})}",
                f"Agent records: {len(agent_observability.get('agents', []))}",
                f"Runtime summary: {runtime_metrics.get('total_observed_seconds')} observed seconds",
            ],
        )
    shutil.copy2(pdf_path, paths["workspace"] / "report.pdf")
    return pdf_path


def persist_processed_artifacts(final_state: dict[str, Any], paths: dict[str, Path]) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for split in ["train", "val", "test"]:
        df = final_state.get(split)
        if isinstance(df, pd.DataFrame):
            path = paths["artifacts"] / f"{split}_processed.csv"
            df.to_csv(path, index=False)
            outputs[f"{split}_processed"] = str(path)
    return outputs


def build_best_model_config(
    final_model: dict[str, Any],
    automl_trials: dict[str, Any],
    events: list[dict[str, Any]],
    paths: dict[str, Path]
) -> dict[str, Any]:
    budget = 120
    for event in events:
        if event.get("event") == "AUTOML_CONFIG":
            match = re.search(r"Budget:\s*(\d+)", event["content"])
            if match:
                budget = int(match.group(1))
                break
    config = {
        "model_name": final_model.get("model_type") or automl_trials.get("best_estimator") or "Unknown",
        "validation_loss": final_model.get("validation_metrics", {}).get("log_loss") or final_model.get("validation_metrics", {}).get("rmse") or 0.0,
        "selected_hyperparameters": final_model.get("hyperparameters", {}),
        "training_time": automl_trials.get("time_to_find_best_model") or 0.0,
        "search_budget_seconds": budget,
        "number_of_trials": len(automl_trials.get("trials", [])),
    }
    write_json(paths["json"] / "best_model_config.json", config)
    return config


def build_automl_search_progress(automl_trials: dict[str, Any], paths: dict[str, Path]) -> list[dict[str, Any]]:
    trials = automl_trials.get("trials", [])
    progress = []
    best_loss_so_far = float("inf")
    sorted_trials = sorted(trials, key=lambda t: t.get("wall_clock_time", 0.0) or 0.0)
    for idx, trial in enumerate(sorted_trials):
        val_loss = trial.get("validation_loss")
        if val_loss is not None:
            best_loss_so_far = min(best_loss_so_far, float(val_loss))
        progress.append({
            "trial_id": trial.get("trial_id") or idx + 1,
            "timestamp": trial.get("wall_clock_time") or 0.0,
            "model_family": trial.get("model_name") or "unknown",
            "hyperparameters": trial.get("hyperparameters") or {},
            "validation_loss": val_loss,
            "best_loss_so_far": best_loss_so_far if best_loss_so_far != float("inf") else None,
            "training_time": trial.get("training_time") or 0.0,
        })
    write_json(paths["json"] / "automl_search_progress.json", {"trials": progress})
    return progress


def generate_automl_evolution_figures(progress: list[dict[str, Any]], figures_dir: Path) -> dict[str, str]:
    figures = {}
    if not progress:
        return figures
    df = pd.DataFrame(progress)

    progress_path = figures_dir / "automl_search_progress.png"
    plt.figure(figsize=(8, 4.5))
    if "validation_loss" in df.columns and df["validation_loss"].notna().any():
        for family, group in df.groupby("model_family"):
            plt.scatter(group["timestamp"], group["validation_loss"], alpha=0.7, label=family, edgecolors='none')
        plt.xlabel("Time Elapsed (s)")
        plt.ylabel("Validation Loss")
        plt.title("AutoML Trial Exploration (Validation Loss)")
        plt.legend()
        figures["automl_search_progress"] = _save_fig(progress_path)
    else:
        _placeholder_figure(progress_path, "AutoML Search Progress", "No trial loss data available.")
        figures["automl_search_progress"] = str(progress_path)

    best_curve_path = figures_dir / "automl_best_so_far_curve.png"
    plt.figure(figsize=(8, 4.5))
    if "best_loss_so_far" in df.columns and df["best_loss_so_far"].notna().any():
        plt.plot(df["timestamp"], df["best_loss_so_far"], color="#A84C3D", marker='o', linestyle='-', linewidth=2)
        plt.xlabel("Time Elapsed (s)")
        plt.ylabel("Best Validation Loss So Far")
        plt.title("AutoML Convergence Curve (Best Loss)")
        figures["automl_best_so_far_curve"] = _save_fig(best_curve_path)
    else:
        _placeholder_figure(best_curve_path, "AutoML Best So Far", "No trial convergence data available.")
        figures["automl_best_so_far_curve"] = str(best_curve_path)

    dist_path = figures_dir / "model_family_distribution.png"
    plt.figure(figsize=(6, 6))
    if "model_family" in df.columns and not df.empty:
        counts = df["model_family"].value_counts()
        plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90, colors=plt.cm.Set3(np.linspace(0, 1, len(counts))))
        plt.title("AutoML Exploration: Trial Distribution by Model Family")
        figures["model_family_distribution"] = _save_fig(dist_path)
    else:
        _placeholder_figure(dist_path, "Model Family Distribution", "No trial family distribution available.")
        figures["model_family_distribution"] = str(dist_path)

    return figures


def build_transformation_statistics(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    events: list[dict[str, Any]],
    paths: dict[str, Path]
) -> dict[str, Any]:
    raw_train = initial_state.get("_train_total")
    if not isinstance(raw_train, pd.DataFrame):
        raw_train = initial_state.get("train", pd.DataFrame())
    final_train = final_state.get("train", pd.DataFrame())
    stats = {
        "log_transforms": {},
        "encodings": {},
        "outliers_clipped": {}
    }
    if raw_train.empty or final_train.empty:
        existing = paths["json"] / "transformation_statistics.json"
        if existing.exists():
            try:
                return json.loads(existing.read_text(encoding="utf-8"))
            except Exception:
                pass
        return stats

    for event in events:
        if event["event"] in {"TRANSFORMATION_APPLIED", "ENCODING_APPLIED"}:
            content = event["content"]
            tool_match = re.search(r"Tool:\s*(.*)", content)
            approved_match = re.search(r"Approved:\s*(.*)", content)
            if tool_match and approved_match:
                tool = tool_match.group(1).strip()
                cols = _parse_literal_list(approved_match.group(1))
                if tool == "log_transform":
                    for col in cols:
                        if col in raw_train.columns and col in final_train.columns:
                            before_skew = raw_train[col].skew()
                            after_skew = final_train[col].skew()
                            stats["log_transforms"][col] = {
                                "skewness_before": _safe_round(before_skew),
                                "skewness_after": _safe_round(after_skew),
                                "skewness_delta": _safe_round(after_skew - before_skew) if before_skew is not None and after_skew is not None else None
                            }
                elif tool in {"label_encode", "frequency_encode"}:
                    for col in cols:
                        if col in raw_train.columns and col in final_train.columns:
                            before_card = raw_train[col].nunique(dropna=True)
                            after_card = final_train[col].nunique(dropna=True)
                            stats["encodings"][col] = {
                                "cardinality_before": int(before_card),
                                "cardinality_after": int(after_card),
                                "cardinality_delta": int(after_card - before_card)
                            }
    num_cols = [c for c in raw_train.columns if pd.api.types.is_numeric_dtype(raw_train[c])]
    for col in num_cols:
        if col in raw_train.columns and col in final_train.columns:
            raw_series = raw_train[col].dropna()
            final_series = final_train[col].dropna()
            if len(raw_series) == len(final_series) and len(raw_series) > 0:
                clipped_count = np.sum(raw_series.values != final_series.values)
                if clipped_count > 0:
                    stats["outliers_clipped"][col] = {
                        "outliers_removed": int(clipped_count),
                        "affected_rows": int(clipped_count)
                    }
    write_json(paths["json"] / "transformation_statistics.json", stats)
    return stats


def build_error_analysis(
    prediction_result: dict[str, Any],
    paths: dict[str, Path],
    category: str
) -> dict[str, Any]:
    analysis = {
        "false_positives": [],
        "false_negatives": [],
        "most_uncertain_predictions": [],
        "highest_confidence_mistakes": [],
        "note": ""
    }
    if not prediction_result.get("available"):
        existing = paths["json"] / "error_analysis.json"
        if existing.exists():
            try:
                return json.loads(existing.read_text(encoding="utf-8"))
            except Exception:
                pass
        return analysis

    y_true = prediction_result["y_true"]
    y_pred = prediction_result["y_pred"]
    probs = prediction_result.get("probabilities")
    positive_probability = prediction_result.get("positive_probability")
    df_eval = pd.DataFrame({"y_true": y_true.values, "y_pred": y_pred.values}, index=y_true.index)
    is_classification = "classification" in category.lower() or y_true.nunique(dropna=True) <= 2
    if is_classification:
        if positive_probability is not None:
            df_eval["y_probability"] = positive_probability
            df_eval["uncertainty"] = 1.0 - np.abs(df_eval["y_probability"] - 0.5) * 2.0
            df_eval["confidence"] = np.where(df_eval["y_pred"] == 1, df_eval["y_probability"], 1.0 - df_eval["y_probability"])
        else:
            df_eval["y_probability"] = np.nan
            df_eval["uncertainty"] = np.nan
            df_eval["confidence"] = np.nan
        fp_mask = (df_eval["y_true"] == 0) & (df_eval["y_pred"] == 1)
        fn_mask = (df_eval["y_true"] == 1) & (df_eval["y_pred"] == 0)
        analysis["false_positives"] = [str(x) for x in df_eval[fp_mask].index.tolist()]
        analysis["false_negatives"] = [str(x) for x in df_eval[fn_mask].index.tolist()]

        plt.figure(figsize=(8, 4.5))
        if positive_probability is not None:
            plt.hist(df_eval["uncertainty"].dropna(), bins=20, color="#C49A36", alpha=0.85)
            plt.xlabel("Uncertainty Score (1.0 = Max Uncertainty)")
            plt.ylabel("Count")
            plt.title("Prediction Uncertainty Distribution")
            plt.savefig(paths["figures"] / "uncertainty_distribution.png", dpi=180, bbox_inches="tight")
            plt.close()
        else:
            _placeholder_figure(paths["figures"] / "uncertainty_distribution.png", "Uncertainty Distribution", "No probability metadata available for uncertainty analysis.")

        mistakes = df_eval[df_eval["y_true"] != df_eval["y_pred"]]
        if not mistakes.empty and positive_probability is not None:
            highest_conf_mistakes = mistakes.sort_values("confidence", ascending=False).head(10)
            analysis["highest_confidence_mistakes"] = [
                {
                    "index": str(idx),
                    "y_true": int(row["y_true"]),
                    "y_pred": int(row["y_pred"]),
                    "y_probability": _safe_round(row["y_probability"]),
                    "confidence": _safe_round(row["confidence"])
                }
                for idx, row in highest_conf_mistakes.iterrows()
            ]
        if positive_probability is not None:
            most_uncertain = df_eval.sort_values("uncertainty", ascending=False).head(10)
            analysis["most_uncertain_predictions"] = [
                {
                    "index": str(idx),
                    "y_true": int(row["y_true"]),
                    "y_pred": int(row["y_pred"]),
                    "y_probability": _safe_round(row["y_probability"]),
                    "uncertainty": _safe_round(row["uncertainty"])
                }
                for idx, row in most_uncertain.iterrows()
            ]
        if not mistakes.empty:
            mistakes_sorted = mistakes.sort_values("confidence", ascending=False) if positive_probability is not None else mistakes
            mistakes_sorted.to_csv(paths["artifacts"] / "top_errors.csv")
        else:
            pd.DataFrame().to_csv(paths["artifacts"] / "top_errors.csv")
    else:
        df_eval["absolute_error"] = (df_eval["y_true"] - df_eval["y_pred"]).abs()
        df_eval["squared_error"] = (df_eval["y_true"] - df_eval["y_pred"]) ** 2
        top_err_df = df_eval.sort_values("absolute_error", ascending=False).head(20)
        top_err_df.to_csv(paths["artifacts"] / "top_errors.csv")
        analysis["highest_confidence_mistakes"] = [
            {
                "index": str(idx),
                "y_true": float(row["y_true"]),
                "y_pred": float(row["y_pred"]),
                "absolute_error": _safe_round(row["absolute_error"])
            }
            for idx, row in top_err_df.head(10).iterrows()
        ]
        plt.figure(figsize=(8, 4.5))
        plt.hist(df_eval["absolute_error"].dropna(), bins=20, color="#A84C3D", alpha=0.85)
        plt.xlabel("Absolute Error")
        plt.ylabel("Count")
        plt.title("Absolute Error Distribution")
        plt.savefig(paths["figures"] / "uncertainty_distribution.png", dpi=180, bbox_inches="tight")
        plt.close()
    write_json(paths["json"] / "error_analysis.json", analysis)
    return analysis


def build_reproducibility_metadata(paths: dict[str, Path]) -> dict[str, Any]:
    import sys
    import platform
    import subprocess
    packages = ["pandas", "numpy", "scipy", "sklearn", "flaml", "lightgbm", "xgboost", "catboost", "langchain", "langgraph", "chromadb"]
    package_versions = {}
    for pkg in packages:
        try:
            if pkg == "sklearn":
                import sklearn
                package_versions[pkg] = sklearn.__version__
            else:
                __import__(pkg)
                package_versions[pkg] = sys.modules[pkg].__version__
        except Exception:
            package_versions[pkg] = "Not Installed"
    git_hash = "N/A"
    try:
        git_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
    except Exception:
        pass
    meta = {
        "execution_timestamp": datetime.utcnow().isoformat() + "Z",
        "python_version": sys.version.split()[0],
        "os_information": f"{platform.system()} {platform.release()}",
        "package_versions": package_versions,
        "random_seed": 42,
        "git_commit_hash": git_hash
    }
    write_json(paths["json"] / "reproducibility.json", meta)
    write_json(paths["metrics"] / "reproducibility.json", meta)
    return meta


def build_report_quality_score(paths: dict[str, Path], figure_index: dict[str, str]) -> dict[str, Any]:
    score_details = {
        "dataset_profile": 0,
        "preprocessing": 0,
        "feature_engineering": 0,
        "automl": 0,
        "prediction_analysis": 0,
        "explainability": 0,
        "reproducibility": 0,
        "visualization": 0
    }
    profile_file = paths["json"] / "dataset_profile.json"
    if profile_file.exists():
        try:
            profile = json.loads(profile_file.read_text(encoding="utf-8"))
            if profile.get("dataset_summary") and profile.get("target_analysis") and profile.get("missing_value_analysis"):
                score_details["dataset_profile"] = 100
            else:
                score_details["dataset_profile"] = 60
        except Exception:
            score_details["dataset_profile"] = 30
    if (paths["json"] / "preprocessing_summary.json").exists():
        score_details["preprocessing"] = 100
    if (paths["json"] / "feature_engineering_results.json").exists():
        score_details["feature_engineering"] = 100
    if (paths["json"] / "best_model_config.json").exists():
        score_details["automl"] = 100
    pred_file = paths["json"] / "predictions.json"
    if pred_file.exists():
        try:
            pred = json.loads(pred_file.read_text(encoding="utf-8"))
            if pred.get("available") is True:
                score_details["prediction_analysis"] = 100
            else:
                score_details["prediction_analysis"] = 40
        except Exception:
            score_details["prediction_analysis"] = 10
    imp_file = paths["artifacts"] / "feature_importance.csv"
    if imp_file.exists():
        score_details["explainability"] = 80
    if (paths["json"] / "reproducibility.json").exists():
        score_details["reproducibility"] = 100

    expected_figures = [
        "class_distribution.png",
        "missing_values.png",
        "feature_type_distribution.png",
        "skewness_comparison.png",
        "log_transform_distributions.png",
        "category_frequency_plots.png",
        "tool_impact_ranking.png",
        "metric_progression_timeline.png",
        "feature_engineering_flow_diagram.png",
        "automl_search_progress.png",
        "automl_best_so_far_curve.png",
        "model_family_distribution.png",
        "top_20_feature_importance.png",
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png",
        "calibration_curve.png",
        "prediction_distribution_histogram.png",
        "uncertainty_distribution.png",
        "runtime_breakdown_chart.png",
        "pipeline_time_distribution.png",
        "agent_decision_trace_diagram.png",
        "agent_workflow_diagram.png",
        "rag_topic_distribution_chart.png",
        "rag_chunk_length_histogram.png",
        "rag_retrieval_score_distribution.png",
        "pipeline_architecture.png",
        "agent_decision_flow.png"
    ]
    found = 0
    for fig_name in expected_figures:
        if (paths["figures"] / fig_name).exists():
            found += 1
    score_details["visualization"] = int((found / len(expected_figures)) * 100)
    overall = int(np.mean(list(score_details.values())))
    res = {
        "overall_score": overall,
        "dataset_profile_completeness": score_details["dataset_profile"],
        "preprocessing_coverage": score_details["preprocessing"],
        "feature_engineering_coverage": score_details["feature_engineering"],
        "automl_coverage": score_details["automl"],
        "prediction_analysis_coverage": score_details["prediction_analysis"],
        "explainability_coverage": score_details["explainability"],
        "reproducibility_coverage": score_details["reproducibility"],
        "visualization_coverage": score_details["visualization"]
    }
    write_json(paths["json"] / "report_quality.json", res)
    return res


def build_executive_summary(
    dataset_profile: dict[str, Any],
    final_model: dict[str, Any],
    predictions: dict[str, Any],
    research_insights: dict[str, Any],
    runtime_metrics: dict[str, Any],
    quality_score: dict[str, Any],
    agent_observability: dict[str, Any],
    paths: dict[str, Path]
) -> dict[str, Any]:
    summary = {
        "dataset_name": dataset_profile.get("dataset_summary", {}).get("task_type", "Unknown") + " Dataset",
        "task_type": dataset_profile.get("dataset_summary", {}).get("task_type", "Unknown"),
        "target_column": dataset_profile.get("dataset_summary", {}).get("target_column", "Unknown"),
        "best_model": final_model.get("model_type") or "Unknown",
        "validation_loss": final_model.get("validation_metrics", {}).get("log_loss") or final_model.get("validation_metrics", {}).get("rmse") or 0.0,
        "accuracy": predictions.get("validation_metrics", {}).get("accuracy") or 0.0,
        "f1_score": predictions.get("validation_metrics", {}).get("f1_weighted") or predictions.get("validation_metrics", {}).get("f1_score_macro") or 0.0,
        "roc_auc": predictions.get("validation_metrics", {}).get("roc_auc") or 0.0,
        "most_important_feature": final_model.get("feature_importances", [{}])[0].get("feature", "N/A") if final_model.get("feature_importances") else "N/A",
        "strongest_transformation": str(research_insights.get("strongest_transformation", "N/A")),
        "weakest_transformation": str(research_insights.get("weakest_transformation", "N/A")),
        "total_runtime_seconds": runtime_metrics.get("total_observed_seconds") or 0.0,
        "number_of_automl_trials": 0,
        "number_of_agents_executed": len(agent_observability.get("agents", [])),
        "report_quality_score": quality_score.get("overall_score", 0)
    }
    try:
        progress_file = paths["json"] / "automl_search_progress.json"
        if progress_file.exists():
            trials_data = json.loads(progress_file.read_text(encoding="utf-8"))
            summary["number_of_automl_trials"] = len(trials_data.get("trials", []))
    except Exception:
        pass

    write_json(paths["json"] / "executive_summary.json", summary)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=True, color="#F3F5F6", transform=ax.transAxes, zorder=0))
    ax.text(0.5, 0.92, "EXECUTIVE SUMMARY DASHBOARD", ha="center", fontsize=20, weight="bold", color="#2F6F73")

    metrics_list = [
        ("Dataset Task", summary["task_type"]),
        ("Target Variable", summary["target_column"]),
        ("Winning Model", summary["best_model"]),
        ("Accuracy", f"{summary['accuracy']:.4f}" if summary['accuracy'] else "N/A"),
        ("F1-Score", f"{summary['f1_score']:.4f}" if summary['f1_score'] else "N/A"),
        ("ROC AUC", f"{summary['roc_auc']:.4f}" if summary['roc_auc'] else "N/A"),
        ("Top Feature", summary["most_important_feature"]),
        ("Total Runtime", f"{summary['total_runtime_seconds']:.2f} s"),
        ("Quality Score", f"{summary['report_quality_score']}/100")
    ]
    positions = [
        (0.1, 0.7), (0.4, 0.7), (0.7, 0.7),
        (0.1, 0.45), (0.4, 0.45), (0.7, 0.45),
        (0.1, 0.2), (0.4, 0.2), (0.7, 0.2)
    ]
    for (label, val), (x, y) in zip(metrics_list, positions):
        card = FancyBboxPatch((x, y - 0.05), 0.22, 0.15, boxstyle="round,pad=0.01", facecolor="#FFFFFF", edgecolor="#E2E8F0", linewidth=1.0)
        ax.add_patch(card)
        ax.text(x + 0.11, y + 0.05, label.upper(), ha="center", fontsize=8, color="#718096", weight="semibold")
        ax.text(x + 0.11, y, str(val), ha="center", fontsize=11, color="#2D3748", weight="bold")
    plt.savefig(paths["figures"] / "executive_dashboard.png", dpi=180, bbox_inches="tight")
    plt.close()
    return summary


def build_historical_runs(
    workspace_dir: Path,
    summary: dict[str, Any],
    dataset_profile: dict[str, Any],
    predictions: dict[str, Any]
) -> dict[str, Any]:
    parent_dir = workspace_dir.parent
    historical_dir = parent_dir / "historical_runs"
    historical_dir.mkdir(parents=True, exist_ok=True)
    index_file = historical_dir / "historical_runs_index.json"
    index_data = []
    if index_file.exists():
        try:
            index_data = json.loads(index_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    challenge_name = workspace_dir.name.replace("_Workspace", "")
    train_shape = dataset_profile.get("dataset_summary", {}).get("train_shape") or [0, 0]
    run_meta = {
        "challenge_name": challenge_name,
        "dataset_size": train_shape[0],
        "task_type": dataset_profile.get("dataset_summary", {}).get("task_type", "Unknown"),
        "best_model": summary.get("best_model") or "Unknown",
        "best_score": predictions.get("validation_metrics", {}).get("accuracy") or predictions.get("validation_metrics", {}).get("f1_weighted") or predictions.get("validation_metrics", {}).get("rmse") or 0.0,
        "runtime": summary.get("runtime_metrics", {}).get("total_observed_seconds") or 0.0,
        "execution_date": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    }
    index_data = [item for item in index_data if item.get("challenge_name") != challenge_name]
    index_data.append(run_meta)
    write_json(index_file, index_data)
    write_json(historical_dir / f"{challenge_name}_run.json", run_meta)

    if len(index_data) > 0:
        df = pd.DataFrame(index_data)
        plt.figure(figsize=(6, 4))
        counts = df["best_model"].value_counts()
        plt.bar(counts.index, counts.values, color="#2F6F73")
        plt.title("Winning Model Frequency across Challenges")
        plt.ylabel("Number of Wins")
        plt.xlabel("Model Family")
        plt.tight_layout()
        plt.savefig(historical_dir / "model_usage_frequency.png", dpi=180)
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.bar(df["challenge_name"], df["best_score"], color="#C49A36")
        plt.title("Winning Model Score across Challenges")
        plt.ylabel("Validation Score")
        plt.xlabel("Challenge")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(historical_dir / "performance_across_runs.png", dpi=180)
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.plot(df["challenge_name"], df["runtime"], color="#A84C3D", marker='o', linewidth=2)
        plt.title("Execution Runtime across Challenges")
        plt.ylabel("Seconds")
        plt.xlabel("Challenge")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(historical_dir / "runtime_across_runs.png", dpi=180)
        plt.close()

    insights = []
    for item in index_data:
        insights.append(f"{item['challenge_name']}: Best Model = {item['best_model']}, Validation Score = {item['best_score']:.4f}, Runtime = {item['runtime']:.1f} s")
    analysis = {
        "runs_tracked": len(index_data),
        "cross_challenge_insights": insights,
        "history": index_data
    }
    write_json(historical_dir / "cross_run_analysis.json", analysis)
    return analysis


def generate_custom_diagrams(
    paths: dict[str, Path],
    agent_observability: dict[str, Any]
) -> dict[str, str]:
    figures = {}
    arch_path = paths["figures"] / "pipeline_architecture.png"
    stages = [
        "Dataset", "Classification Agent", "Target Detection",
        "Preprocessing", "Feature Engineering", "KEEP/REVERT Evaluation",
        "AutoML", "RAG Ingestion", "SRS Generation", "Experiment Report"
    ]
    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    xs = np.linspace(0.05, 0.95, len(stages))
    for idx, (x, stage) in enumerate(zip(xs, stages)):
        width = 0.08
        box = FancyBboxPatch((x - width / 2, 0.4), width, 0.2, boxstyle="round,pad=0.01", facecolor="#F7FAFC", edgecolor="#2F6F73", linewidth=1.2)
        ax.add_patch(box)
        ax.text(x, 0.5, "\n".join(wrap(stage, 12)), ha="center", va="center", fontsize=7, color="#2D3748", weight="semibold")
        if idx < len(stages) - 1:
            arrow = FancyArrowPatch((x + width / 2, 0.5), (xs[idx + 1] - width / 2, 0.5), arrowstyle="->", mutation_scale=10, color="#718096")
            ax.add_patch(arrow)
    ax.text(0.5, 0.82, "Pipeline End-to-End Architecture", ha="center", va="center", fontsize=14, weight="bold", color="#2F6F73")
    figures["pipeline_architecture_diagram"] = _save_fig(arch_path)

    agent_flow_path = paths["figures"] / "agent_decision_flow.png"
    agents_list = [
        "Classifier Agent", "Target Detection Agent", "Feature Approval Agent",
        "Feature Critic Agent", "Planner Agent", "Writer Agent", "Reviewer Agent"
    ]
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ys = np.linspace(0.85, 0.15, len(agents_list))
    ax.text(0.5, 0.95, "Agent Decision Trace Workflow", ha="center", va="center", fontsize=16, weight="bold", color="#2F6F73")
    agents_data = {str(item.get("agent", "")).lower(): item for item in agent_observability.get("agents", [])}
    for idx, (y, agent_name) in enumerate(zip(ys, agents_list)):
        track_key = agent_name.lower()
        if "approval" in track_key:
            track_key = "feature approval agent"
        elif "critic" in track_key:
            track_key = "feature critic agent"
        info = agents_data.get(track_key, {})
        runtime = info.get("execution_time_seconds")
        runtime_str = f"{runtime:.2f}s" if runtime is not None else "N/A"
        decision = info.get("status") or "Pending"
        reasoning = info.get("reasoning") or "No execution trace logged."
        if len(reasoning) > 100:
            reasoning = reasoning[:97] + "..."
        box = FancyBboxPatch((0.1, y - 0.05), 0.8, 0.1, boxstyle="round,pad=0.005", facecolor="#FFFFFF", edgecolor="#CBD5E0", linewidth=1.0)
        ax.add_patch(box)
        border_color = "#3182CE" if decision == "success" else "#A0AEC0"
        ax.add_patch(plt.Rectangle((0.1, y - 0.05), 0.02, 0.1, fill=True, color=border_color))
        ax.text(0.14, y + 0.02, f"{idx+1}. {agent_name}", fontsize=10, weight="bold", color="#2D3748", va="center")
        ax.text(0.14, y - 0.02, f"Time: {runtime_str} | Status: {decision}", fontsize=8, color="#718096", va="center")
        ax.text(0.42, y, "\n".join(wrap(reasoning, 75)), fontsize=7.5, color="#4A5568", va="center")
        if idx < len(agents_list) - 1:
            ax.plot([0.5, 0.5], [y - 0.05, ys[idx+1] + 0.05], color="#A0AEC0", linestyle="--", linewidth=1.0)
    figures["agent_decision_flow_diagram"] = _save_fig(agent_flow_path)
    return figures


def build_research_commentary(
    dataset_profile: dict[str, Any],
    final_model: dict[str, Any],
    transformation_stats: dict[str, Any],
    predictions: dict[str, Any],
    paths: dict[str, Path]
) -> str:
    metrics = predictions.get("validation_metrics", {})
    best_model_name = final_model.get("model_type", "Unknown")
    target_col = dataset_profile.get("dataset_summary", {}).get("target_column", "Unknown")
    task_type = dataset_profile.get("dataset_summary", {}).get("task_type", "Unknown")
    important_features = [f"{item['feature']} (importance: {item['importance']:.4f})" for item in final_model.get("feature_importances", [])[:5]]
    imp_features_str = ", ".join(important_features) if important_features else "N/A"
    strongest_str = "N/A"
    weakest_str = "N/A"
    log_trans = transformation_stats.get("log_transforms", {})
    encodings = transformation_stats.get("encodings", {})
    all_transforms = []
    for col, detail in log_trans.items():
        delta = detail.get("skewness_delta") or 0.0
        all_transforms.append((f"Log transform on '{col}' (skewness delta: {delta:.4f})", abs(delta)))
    for col, detail in encodings.items():
        delta = detail.get("cardinality_delta") or 0
        all_transforms.append((f"Encoding on '{col}' (cardinality delta: {delta})", float(delta)))
    if all_transforms:
        sorted_trans = sorted(all_transforms, key=lambda x: x[1], reverse=True)
        strongest_str = sorted_trans[0][0]
        weakest_str = sorted_trans[-1][0]

    commentary_template = f"""# Executive Research Findings & Technical Commentary

## 1. Best Model Summary
Based on the end-to-end AutoML search progress, the best performing algorithm was identified as **{best_model_name}**. The model was trained using a target variable of *{target_col}* for a **{task_type}** task. The validation performance metrics achieved are:
- Accuracy / F1-Score: {metrics.get('accuracy', metrics.get('f1_weighted', 0.0)):.4f}
- Error / Loss: {metrics.get('log_loss', metrics.get('rmse', 0.0)):.4f}

## 2. Key Dataset Characteristics
The dataset is characterized by a features matrix of {dataset_profile.get('dataset_summary', {}).get('feature_count', 0)} variables. Profiling revealed:
- Numerical features: {len(dataset_profile.get('feature_analysis', {}).get('numerical_columns', []))}
- Categorical features: {len(dataset_profile.get('feature_analysis', {}).get('categorical_columns', []))}
- Imbalance ratio: {dataset_profile.get('target_analysis', {}).get('class_imbalance_ratio', 'N/A')}
- Missing values percentage: {max(dataset_profile.get('missing_value_analysis', {}).get('missing_percentage_per_column', {}).values() or [0.0]):.2f}% maximum in any single column.

## 3. Strongest Transformation
The most impactful preprocessing/feature engineering transformation was:
**{strongest_str}**
This operation significantly resolved skewness or feature alignment, allowing downstream estimators to optimize their splits more effectively.

## 4. Weakest Transformation
The least impactful or potentially redundant transformation was:
**{weakest_str}**
This transformation yielded negligible metric shifts and can be considered for removal to simplify the pipeline.

## 5. Most Important Features
The winning model prioritized the following features based on internal feature importance calculations:
{chr(10).join(f"- {f}" for f in important_features) if important_features else "- No feature importance available."}
This indicates that the model heavily relies on these structural cues to make predictions.

## 6. Potential Data Quality Issues
- Skewed columns requiring log transforms: {', '.join(list(log_trans.keys())[:5]) if log_trans else 'None detected.'}
- Missing values required median or categorical imputation before feeding into the estimators.
- High cardinality categoricals could leak signal if not encoded using robust target-safe methods.

## 7. Potential Overfitting Risks
Due to the relatively small size of the validation split ({dataset_profile.get('dataset_summary', {}).get('validation_shape', [0])[0]} rows), there is a risk of validation variance. The model **{best_model_name}** has complex trees that can overfit if not restricted by early stopping or strong regularization.

## 8. Recommended Next Experiments
1. Implement repeated stratified cross-validation (K-Fold, K=5 or 10) to reduce validation metric variance.
2. Conduct ablation studies on the top 3 features ({', '.join([f.split()[0] for f in important_features[:3]]) if important_features else 'N/A'}) to measure their isolated impact.
3. Test custom interaction variables between top categorical and numerical pairs.

## 9. AutoML Observations
During the FLAML search, several trials were evaluated. The search exploration optimized hyperparameters quickly, showing strong convergence within the allocated budget.

## 10. Research Recommendations
We recommend transitioning this pipeline into a production container environment. The deterministic preprocessing routines should be serialized (e.g., using pipeline wrapper objects) to guarantee that serving-time data receives exactly the same scaling and imputation parameters as the training split.
"""
    try:
        from langchain_ollama import ChatOllama
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = ChatOllama(model="phi3", temperature=0.2, timeout=15)
        prompt = f"""
        You are a Senior Machine Learning Researcher. Write a highly detailed, professional academic report section (observations and commentary) analyzing this ML experiment.
        METRICS:
        {json.dumps(metrics, indent=2)}
        WINNING MODEL:
        {best_model_name}
        DATASET STATS:
        {json.dumps(dataset_profile.get('dataset_summary', {}), indent=2)}
        TRANSFORMATIONS:
        {json.dumps(transformation_stats, indent=2)}
        TOP FEATURES:
        {imp_features_str}
        Write exactly 10 numbered sections matching this outline:
        1. Best Model Summary
        2. Key Dataset Characteristics
        3. Strongest Transformation
        4. Weakest Transformation
        5. Most Important Features
        6. Potential Data Quality Issues
        7. Potential Overfitting Risks
        8. Recommended Next Experiments
        9. AutoML Observations
        10. Research Recommendations
        Your response must be in standard markdown, objective, academic, and highly technical.
        """
        messages = [
            SystemMessage(content="You are an expert ML Research Analyst writing publication-quality experiment commentary."),
            HumanMessage(content=prompt)
        ]
        response = llm.invoke(messages)
        res_text = response.content.strip()
        if len(res_text) > 300:
            res_text = "# Executive Research Findings & Technical Commentary\n\n" + res_text
            (paths["reports"] / "research_commentary.md").write_text(res_text, encoding="utf-8")
            return res_text
    except Exception:
        pass
    (paths["reports"] / "research_commentary.md").write_text(commentary_template, encoding="utf-8")
    return commentary_template


def build_report_manifest(paths: dict[str, Path]) -> dict[str, Any]:
    manifest = {
        "dataset_profile": (paths["json"] / "dataset_profile.json").exists(),
        "preprocessing_summary": (paths["json"] / "preprocessing_summary.json").exists(),
        "feature_importance": (paths["artifacts"] / "feature_importance.csv").exists(),
        "confusion_matrix": (paths["figures"] / "confusion_matrix.png").exists(),
        "roc_curve": (paths["figures"] / "roc_curve.png").exists(),
        "automl_results": (paths["json"] / "best_model_config.json").exists(),
        "research_commentary": (paths["reports"] / "research_commentary.md").exists(),
        "reproducibility": (paths["json"] / "reproducibility.json").exists(),
        "error_analysis": (paths["json"] / "error_analysis.json").exists(),
        "report_quality": (paths["json"] / "report_quality.json").exists()
    }
    write_json(paths["json"] / "report_manifest.json", manifest)
    return manifest


def compile_latex_report(tex_path: Path, output_dir: Path) -> Path | None:
    # Try compiling using pdflatex twice for cross-references
    try:
        for _ in range(2):
            result = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(output_dir), str(tex_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=30
            )
        pdf_path = output_dir / tex_path.with_suffix(".pdf").name
        if pdf_path.exists():
            return pdf_path
    except Exception:
        pass
    return None


def generate_experiment_report(
    final_state: dict[str, Any] | None = None,
    workspace_dir: str | os.PathLike[str] = ".",
    dataset_dir: str | os.PathLike[str] = "./dataset",
    initial_state: dict[str, Any] | None = None,
    tracker: ExperimentRunTracker | None = None,
) -> dict[str, Any]:
    paths = ensure_workspace_layout(workspace_dir)
    final_state, initial_state = _state_or_fallback(final_state, initial_state, dataset_dir, paths["workspace"])
    log_text = read_text(paths["workspace"] / "log_file.txt") or read_text(paths["logs"] / "log_file.txt")
    events = parse_pipeline_log(log_text)

    artifact_index = persist_processed_artifacts(final_state, paths)

    dataset_profile = build_dataset_profile(final_state, initial_state, events, paths["workspace"])
    write_json(paths["json"] / "dataset_profile.json", dataset_profile)
    write_json(paths["metrics"] / "dataset_profile.json", dataset_profile)
    dataset_figures = generate_dataset_profile_figures(dataset_profile, initial_state, paths["figures"])

    preprocessing_summary = build_preprocessing_summary(initial_state, final_state, events)
    write_json(paths["json"] / "preprocessing_summary.json", preprocessing_summary)
    preprocessing_figures = generate_preprocessing_figures(preprocessing_summary, initial_state, final_state, paths["figures"])

    feature_results = build_feature_engineering_results(events)
    write_json(paths["json"] / "feature_engineering_results.json", feature_results)
    feature_figures = generate_feature_engineering_figures(feature_results, paths["figures"])

    automl_trials = build_automl_trials(final_state, events, paths)
    write_json(paths["json"] / "automl_trials.json", automl_trials)
    automl_figures = generate_automl_figures(automl_trials, paths["figures"])

    # Build predictions JSON and persisting prediction metrics
    prediction_result = _predict_validation(final_state, paths["workspace"])
    final_model = build_final_model_analysis(final_state, prediction_result, paths["workspace"])
    write_json(paths["json"] / "final_model.json", final_model)
    final_model_figures = generate_final_model_figures(final_model, paths["figures"])

    predictions = build_predictions_json(prediction_result, paths)
    write_json(paths["json"] / "predictions.json", predictions)
    prediction_figures = generate_prediction_figures(prediction_result, paths["figures"])

    # Feature Importance CSV Persistence (Enhancement 3)
    importances = final_model.get("feature_importances", [])
    if importances:
        try:
            imp_df = pd.DataFrame(importances)
            imp_df["rank"] = imp_df["importance"].abs().rank(ascending=False, method="first").astype(int)
            imp_df = imp_df.sort_values("rank")
            imp_df.to_csv(paths["artifacts"] / "feature_importance.csv", index=False)
        except Exception as e:
            print(f"Warning: Failed to save feature_importance.csv: {e}")

    # AutoML Trials Search Progress Persistence (Enhancement 4 and 14)
    best_config = build_best_model_config(final_model, automl_trials, events, paths)
    search_progress = build_automl_search_progress(automl_trials, paths)
    automl_evolution_figures = generate_automl_evolution_figures(search_progress, paths["figures"])

    # Preprocessing transformation statistics (Enhancement 5)
    transformation_stats = build_transformation_statistics(initial_state, final_state, events, paths)

    # Error analysis module (Enhancement 6)
    error_analysis = build_error_analysis(prediction_result, paths, dataset_profile.get("dataset_summary", {}).get("task_type", "Classification"))

    # Reproducibility metadata (Enhancement 7)
    reproducibility = build_reproducibility_metadata(paths)

    # Runtime tracking
    runtime_metrics = normalize_runtime_metrics(tracker.runtime_records if tracker else [])
    existing_runtime = paths["metrics"] / "runtime_metrics.json"
    if tracker is None and existing_runtime.exists():
        try:
            runtime_metrics = json.loads(read_text(existing_runtime))
        except Exception:
            pass
    write_json(paths["metrics"] / "runtime_metrics.json", runtime_metrics)
    runtime_figures = generate_runtime_figures(runtime_metrics, paths["figures"])

    # Agent traces
    tracker_records = tracker.agent_records if tracker else None
    agent_observability = build_agent_observability(events, tracker_records=tracker_records)
    write_json(paths["json"] / "agent_observability.json", agent_observability)
    agent_figures = generate_agent_figures(agent_observability, paths["figures"])

    # RAG Index analysis
    rag_analysis = build_rag_analysis(paths)
    write_json(paths["json"] / "rag_analysis.json", rag_analysis)
    rag_figures = generate_rag_figures(rag_analysis, paths["figures"])

    # Architecture flowchart & custom diagram visualizations
    architecture_figures = generate_architecture_figures(paths["figures"])
    custom_diagrams = generate_custom_diagrams(paths, agent_observability)

    # Research commentary (LLM / Fallback template)
    research_insights = generate_research_insights(
        dataset_profile,
        feature_results,
        final_model,
        automl_trials,
        preprocessing_summary,
    )
    write_json(paths["json"] / "research_insights.json", research_insights)
    write_json(paths["workspace"] / "research_insights.json", research_insights)
    build_research_commentary(dataset_profile, final_model, transformation_stats, predictions, paths)

    # Build Figures index mapping
    figure_index = {}
    for figure_group in [
        dataset_figures,
        preprocessing_figures,
        feature_figures,
        automl_figures,
        final_model_figures,
        prediction_figures,
        runtime_figures,
        agent_figures,
        rag_figures,
        architecture_figures,
        automl_evolution_figures,
        custom_diagrams
    ]:
        figure_index.update(figure_group)

    # Scoring & Dashboard Summary
    quality_score = build_report_quality_score(paths, figure_index)
    executive_summary = build_executive_summary(dataset_profile, final_model, predictions, research_insights, runtime_metrics, quality_score, agent_observability, paths)
    
    # Store runs index for historical comparison
    historical_runs = build_historical_runs(paths["workspace"], executive_summary, dataset_profile, predictions)

    figure_index["executive_dashboard"] = str(paths["figures"] / "executive_dashboard.png")

    # Write report manifest (manifest is written after scoring/dashboard)
    build_report_manifest(paths)

    latex_path = generate_latex_report(
        paths,
        dataset_profile,
        preprocessing_summary,
        feature_results,
        automl_trials,
        final_model,
        predictions,
        runtime_metrics,
        agent_observability,
        rag_analysis,
        research_insights,
        figure_index,
        quality_score,
        executive_summary
    )
    
    # Compile LaTeX to PDF if possible
    compiled_pdf = compile_latex_report(latex_path, paths["reports"])
    if compiled_pdf is not None:
        shutil.copy2(compiled_pdf, paths["workspace"] / "report.pdf")
        pdf_path = compiled_pdf
    else:
        # Fall back to Matplotlib PDF generator
        pdf_path = generate_pdf_report(
            paths,
            dataset_profile,
            preprocessing_summary,
            feature_results,
            automl_trials,
            final_model,
            predictions,
            runtime_metrics,
            agent_observability,
            rag_analysis,
            research_insights,
            figure_index,
            quality_score
        )

    summary_payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "workspace": str(paths["workspace"]),
        "dataset_profile": str(paths["json"] / "dataset_profile.json"),
        "preprocessing_summary": str(paths["json"] / "preprocessing_summary.json"),
        "feature_engineering_results": str(paths["json"] / "feature_engineering_results.json"),
        "automl_trials": str(paths["json"] / "automl_trials.json"),
        "final_model": str(paths["json"] / "final_model.json"),
        "predictions": str(paths["json"] / "predictions.json"),
        "runtime_metrics": str(paths["metrics"] / "runtime_metrics.json"),
        "agent_observability": str(paths["json"] / "agent_observability.json"),
        "rag_analysis": str(paths["json"] / "rag_analysis.json"),
        "research_insights": str(paths["workspace"] / "research_insights.json"),
        "report_tex": str(latex_path),
        "report_pdf": str(pdf_path),
        "figures": figure_index,
        "artifacts": artifact_index,
        "key_metrics": final_model.get("validation_metrics", {}),
        "best_model": final_model.get("model_type") or automl_trials.get("best_estimator"),
        "report_quality_score": quality_score.get("overall_score", 0)
    }
    
    # Automatically clean up temporary catboost training directories from current directory
    try:
        import shutil
        import glob
        for cb_dir in glob.glob("catboost_*"):
            if os.path.isdir(cb_dir):
                shutil.rmtree(cb_dir)
    except Exception as e:
        print(f"Warning: Failed to clean up catboost temporary directories: {e}")

    write_json(paths["workspace"] / "experiment_summary.json", summary_payload)
    write_json(paths["json"] / "experiment_summary.json", summary_payload)
    return summary_payload
