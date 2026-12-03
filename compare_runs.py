"""Compare the outputs of merge verification runs: logged metrics, checkpoint weights and test predictions.

pair: two runs that should match, such as one check at two steps.
band: one run against two or more seeds of a reference step.

In pair mode, logged metrics are compared within --metric-rtol (default 1e-5), and weights and test predictions within
--rtol and --atol (default exact). The segmentation loss sums with CUDA atomics (nll_loss2d), so the logged loss of two
identical runs can differ in its last bits.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch


def find_metrics_log(run_dir: Path) -> Optional[Path]:
    """The file BaseLogger writes, <job name>.log."""
    for log_file in sorted(run_dir.glob("*.log")):
        if "Starting model training" in log_file.read_text(errors="ignore"):
            return log_file
    return None


def read_logged_metrics(run_dir: Path) -> Dict[str, List[float]]:
    """Every number BaseLogger wrote, in order, by metric name."""
    log_file = find_metrics_log(run_dir)
    if log_file is None:
        return {}
    line_pattern = re.compile(r"^\d{4}(?:_\d{2}){5} (.+?):\s+(\S+)\s*$")
    metrics = {}
    for line in log_file.read_text(errors="ignore").splitlines():
        match = line_pattern.match(line)
        if match is None:
            continue
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        metrics.setdefault(match.group(1).strip(), []).append(value)
    return metrics


def flatten(value: Any, prefix: str, flat: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(item, f"{prefix}.{key}", flat)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            flatten(item, f"{prefix}[{index}]", flat)
    else:
        flat[prefix] = value


def read_predictions(run_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The test JSONs, flattened into summary entries (such as mean or metrics) and per-case entries (file paths)."""
    summary = {}
    per_case = {}
    for json_file in sorted((run_dir / "predictions").glob("*.json")):
        for key, value in json.loads(json_file.read_text()).items():
            if "/" in key:
                flatten(value, f"{json_file.stem} {key}", per_case)
            else:
                flatten(value, f"{json_file.stem} {key}", summary)
    return summary, per_case


def load_weights(run_dir: Path) -> Dict[str, torch.Tensor]:
    checkpoint = run_dir / "checkpoints" / "last.ckpt"
    if not checkpoint.exists():
        return {}
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = state.get("state_dict", state)
    tensors = {}
    for name, tensor in weights.items():
        if torch.is_tensor(tensor):
            tensors[name.replace("_orig_mod.", "")] = tensor
    return tensors


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def close(reference: float, candidate: float, rtol: float, atol: float) -> bool:
    if math.isnan(reference) or math.isnan(candidate):
        return math.isnan(reference) and math.isnan(candidate)
    return abs(reference - candidate) <= atol + rtol * abs(reference)


def relative_difference(reference: float, candidate: float) -> float:
    if math.isnan(reference) or math.isnan(candidate):
        return 0.0 if math.isnan(reference) and math.isnan(candidate) else math.inf
    if reference == candidate:
        return 0.0
    return abs(reference - candidate) / max(abs(reference), 1e-12)


def compare_metrics(reference_dir: Path, candidate_dir: Path, rtol: float, atol: float) -> int:
    reference = read_logged_metrics(reference_dir)
    candidate = read_logged_metrics(candidate_dir)
    if not reference and not candidate:
        print("Logged metrics: none in either run")
        return 0
    print(f"Logged metrics (rtol {rtol}, atol {atol}):")
    print(f"  {'metric':40} {'values':>11} {'max abs diff':>13} {'max rel diff':>13} {'first over':>10}  status")
    failures = 0
    for name in sorted(set(reference) & set(candidate)):
        if name in ["Epoch Time", "Current Epoch"]:
            continue
        reference_values = reference[name]
        candidate_values = candidate[name]
        count = min(len(reference_values), len(candidate_values))
        max_abs = 0.0
        max_rel = 0.0
        first_over = None
        for index in range(count):
            if not close(reference_values[index], candidate_values[index], rtol, atol) and first_over is None:
                first_over = index
            if not math.isnan(reference_values[index]) and not math.isnan(candidate_values[index]):
                max_abs = max(max_abs, abs(reference_values[index] - candidate_values[index]))
            max_rel = max(max_rel, relative_difference(reference_values[index], candidate_values[index]))
        if len(reference_values) != len(candidate_values):
            status = "FAIL (count)"
        elif first_over is not None:
            status = "FAIL"
        else:
            status = "ok"
        if status != "ok":
            failures += 1
        counts = f"{len(reference_values)}/{len(candidate_values)}"
        first = "-" if first_over is None else str(first_over)
        print(f"  {name:40} {counts:>11} {max_abs:13.3e} {max_rel:13.3e} {first:>10}  {status}")
    for name in sorted(set(reference) - set(candidate)):
        print(f"  {name:40} only in the reference run")
    for name in sorted(set(candidate) - set(reference)):
        print(f"  {name:40} only in the candidate run")
    report_epoch_times(reference.get("Epoch Time", []), candidate.get("Epoch Time", []))
    return failures


def report_epoch_times(reference: List[float], candidate: List[float]) -> None:
    """Median epoch time without epoch 0, which includes setup and compilation."""
    if len(reference) < 2 or len(candidate) < 2:
        return
    reference_median = statistics.median(reference[1:])
    candidate_median = statistics.median(candidate[1:])
    ratio = candidate_median / reference_median
    print(f"  Epoch time (median, epoch 0 left out): {reference_median:.1f} s -> {candidate_median:.1f} s ({ratio:.2f}x)")


def compare_weights(reference_dir: Path, candidate_dir: Path, rtol: float, atol: float) -> int:
    reference = load_weights(reference_dir)
    candidate = load_weights(candidate_dir)
    if not reference or not candidate:
        print("Checkpoint last.ckpt: not in both runs")
        return 0
    common = sorted(set(reference) & set(candidate))
    shape_mismatches = []
    over = []
    max_abs = 0.0
    for name in common:
        if reference[name].shape != candidate[name].shape:
            shape_mismatches.append(name)
            continue
        reference_tensor = reference[name].double()
        candidate_tensor = candidate[name].double()
        difference = (reference_tensor - candidate_tensor).abs()
        if difference.numel() > 0:
            max_abs = max(max_abs, difference.max().item())
        if not torch.allclose(candidate_tensor, reference_tensor, rtol=rtol, atol=atol, equal_nan=True):
            over.append(name)
    only_reference = sorted(set(reference) - set(candidate))
    only_candidate = sorted(set(candidate) - set(reference))
    print(
        f"Checkpoint last.ckpt: {len(common)} common tensors, {len(over)} over tolerance, "
        f"{len(shape_mismatches)} with other shapes, max abs diff {max_abs:.3e}"
    )
    for name in over[:5]:
        print(f"  over tolerance: {name}")
    for name in shape_mismatches[:5]:
        print(f"  other shape: {name} {tuple(reference[name].shape)} -> {tuple(candidate[name].shape)}")
    if only_reference:
        print(f"  {len(only_reference)} missing from the candidate, such as {only_reference[:3]}")
    if only_candidate:
        print(f"  {len(only_candidate)} new in the candidate (not counted), such as {only_candidate[:3]}")
    return len(over) + len(shape_mismatches) + len(only_reference)


def compare_entries(reference: Dict[str, Any], candidate: Dict[str, Any], rtol: float, atol: float) -> Tuple[int, int, float]:
    """Number of shared entries, number that differ, and the largest absolute difference of the numeric ones."""
    differing = 0
    max_abs = 0.0
    shared = sorted(set(reference) & set(candidate))
    for key in shared:
        if is_number(reference[key]) and is_number(candidate[key]):
            if not math.isnan(reference[key]) and not math.isnan(candidate[key]):
                max_abs = max(max_abs, abs(reference[key] - candidate[key]))
            if not close(reference[key], candidate[key], rtol, atol):
                differing += 1
        elif reference[key] != candidate[key]:
            differing += 1
    return len(shared), differing, max_abs


def report_case_differences(reference: Dict[str, Any], candidate: Dict[str, Any], rtol: float, atol: float) -> None:
    """The differing per-case values, grouped by their last two key parts (in segmentation: class and metric)."""
    groups = {}
    for key in sorted(set(reference) & set(candidate)):
        reference_value = reference[key]
        candidate_value = candidate[key]
        if not (is_number(reference_value) and is_number(candidate_value)):
            continue
        if close(reference_value, candidate_value, rtol, atol):
            continue
        case, _, entry = key.rpartition(".")
        case, _, group = case.rpartition(".")
        name = f"{group}.{entry}"
        if name not in groups:
            groups[name] = {"cases": set(), "max_abs": 0.0, "max_relative": 0.0, "largest": ""}
        found = groups[name]
        found["cases"].add(case)
        difference = abs(reference_value - candidate_value)
        if difference > found["max_abs"]:
            found["max_abs"] = difference
            found["largest"] = f"{reference_value:.6g} -> {candidate_value:.6g}"
        found["max_relative"] = max(found["max_relative"], relative_difference(reference_value, candidate_value))
    print(f"  {'entry':28} {'cases':>6} {'max abs diff':>13} {'max rel diff':>13}  largest change")
    for name, found in sorted(groups.items()):
        print(
            f"  {name:28} {len(found['cases']):6d} {found['max_abs']:13.3e} {found['max_relative']:13.3e}"
            f"  {found['largest']}"
        )
    all_cases = set()
    for found in groups.values():
        all_cases |= found["cases"]
    print(f"  {len(all_cases)} cases have a differing value")


def compare_predictions(reference_dir: Path, candidate_dir: Path, rtol: float, atol: float) -> int:
    reference_summary, reference_cases = read_predictions(reference_dir)
    candidate_summary, candidate_cases = read_predictions(candidate_dir)
    if not reference_summary and not candidate_summary and not reference_cases and not candidate_cases:
        print("Test predictions: none in either run")
        return 0
    failures = 0
    shared, differing, max_abs = compare_entries(reference_cases, candidate_cases, rtol, atol)
    missing = len(set(reference_cases) - set(candidate_cases))
    new = len(set(candidate_cases) - set(reference_cases))
    print(
        f"Test predictions per case: {shared} shared values, {differing} differ, {missing} missing from the candidate, "
        f"{new} new in the candidate (not counted), max abs diff {max_abs:.3e}"
    )
    failures += differing + missing
    if differing:
        report_case_differences(reference_cases, candidate_cases, rtol, atol)
    print("Test summary:")
    for key in sorted(set(reference_summary) | set(candidate_summary)):
        reference_value = reference_summary.get(key, "-")
        candidate_value = candidate_summary.get(key, "-")
        if key not in reference_summary:
            status = "new"
        elif key not in candidate_summary:
            status = "FAIL (missing)"
        elif is_number(reference_value) and is_number(candidate_value):
            status = "ok" if close(reference_value, candidate_value, rtol, atol) else "FAIL"
        else:
            status = "ok" if reference_value == candidate_value else "FAIL"
        if status.startswith("FAIL"):
            failures += 1
        print(f"  {key:60} {str(reference_value):>22} {str(candidate_value):>22}  {status}")
    return failures


def run_pair(reference_dir: Path, candidate_dir: Path, rtol: float, atol: float, metric_rtol: float) -> int:
    print(f"Reference: {reference_dir}\nCandidate: {candidate_dir}\n")
    failures = compare_metrics(reference_dir, candidate_dir, max(rtol, metric_rtol), atol)
    print()
    failures += compare_weights(reference_dir, candidate_dir, rtol, atol)
    print()
    failures += compare_predictions(reference_dir, candidate_dir, rtol, atol)
    print()
    tolerances = f"metrics rtol {max(rtol, metric_rtol)}, weights and predictions rtol {rtol} atol {atol}"
    if failures:
        print(f"RESULT: FAIL ({failures} differences; {tolerances})")
        return 1
    print(f"RESULT: PASS ({tolerances})")
    return 0


def summary_values(run_dir: Path) -> Dict[str, float]:
    """The final value of each logged metric (mean of its last tenth) and each numeric test summary entry."""
    values = {}
    for name, series in read_logged_metrics(run_dir).items():
        if name in ["Epoch Time", "Current Epoch"] or name.startswith("lr-"):
            continue
        tail = series[-max(1, len(series) // 10) :]
        finite = [value for value in tail if not math.isnan(value)]
        if finite:
            values[name] = statistics.mean(finite)
    summary, _ = read_predictions(run_dir)
    for key, value in summary.items():
        if is_number(value) and not math.isnan(value):
            values[key] = float(value)
    return values


def run_band(reference_dirs: List[Path], candidate_dir: Path, margin: float, rtol: float) -> int:
    references = [summary_values(run_dir) for run_dir in reference_dirs]
    candidate = summary_values(candidate_dir)
    print(f"Candidate: {candidate_dir}")
    for run_dir in reference_dirs:
        print(f"Reference: {run_dir}")
    print(f"\nAllowed: [min - {margin} x spread - {rtol} x |mean|, max + {margin} x spread + {rtol} x |mean|]\n")
    print(f"  {'value':60} {'ref min':>11} {'ref max':>11} {'candidate':>11}  status")
    outside = 0
    shared = set(candidate)
    for reference in references:
        shared = shared & set(reference)
    for key in sorted(shared):
        reference_values = [reference[key] for reference in references]
        low = min(reference_values)
        high = max(reference_values)
        slack = margin * (high - low) + rtol * abs(statistics.mean(reference_values))
        if candidate[key] < low - slack:
            status = "BELOW"
        elif candidate[key] > high + slack:
            status = "ABOVE"
        else:
            status = "ok"
        if status != "ok":
            outside += 1
        print(f"  {key:60} {low:11.4g} {high:11.4g} {candidate[key]:11.4g}  {status}")
    print()
    if outside:
        print(f"RESULT: {outside} values outside the reference band")
        return 1
    print("RESULT: PASS (every value inside the reference band)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    pair = subparsers.add_parser("pair", help="Compare two runs value by value")
    pair.add_argument("reference", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument("--rtol", type=float, default=0.0)
    pair.add_argument("--atol", type=float, default=0.0)
    pair.add_argument("--metric-rtol", type=float, default=1e-5, help="relative tolerance for logged metrics")
    band = subparsers.add_parser("band", help="Check a run's final values against the spread of reference seeds")
    band.add_argument("--references", type=Path, nargs="+", required=True)
    band.add_argument("--candidate", type=Path, required=True)
    band.add_argument("--margin", type=float, default=1.0)
    band.add_argument("--rtol", type=float, default=0.01)
    args = parser.parse_args()
    if args.mode == "pair":
        sys.exit(run_pair(args.reference, args.candidate, args.rtol, args.atol, args.metric_rtol))
    sys.exit(run_band(args.references, args.candidate, args.margin, args.rtol))


if __name__ == "__main__":
    main()
