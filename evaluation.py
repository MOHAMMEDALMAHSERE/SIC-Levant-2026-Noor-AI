"""Evaluate sign retrieval AND the corresponding video-file resolution.

Place this file and evaluation_cases.json beside sign_lookup.py, then run:
    python evaluation.py

For each input sentence, the script records:
- retrieval metrics based on sign_ids
- video paths returned by lookup_signs()
- whether each returned video file exists on disk

The script does NOT open/play videos during the 40-case evaluation. Playback is
kept separate so the evaluation remains repeatable and does not open many GUI
windows. Use main.py / video_player.py for actual playback testing.
"""

import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from sign_lookup import lookup_signs, extract_direct_signs

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation_cases.json"
RESULTS_CSV = BASE_DIR / "evaluation_results.csv"
SUMMARY_JSON = BASE_DIR / "evaluation_summary.json"


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def calculate_metrics(rows):
    tp = fp = fn = 0
    exact_matches = 0

    for row in rows:
        expected = set(row["expected_sign_ids"])
        predicted = set(row["predicted_sign_ids"])
        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
        exact_matches += int(expected == predicted)

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * precision * recall, precision + recall)

    return {
        "cases": len(rows),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision_micro": precision,
        "recall_micro": recall,
        "f1_micro": f1,
        "exact_match_accuracy": safe_divide(exact_matches, len(rows)),
    }


def inspect_video_items(raw_video_items, predicted_sign_ids, reported_missing=None):
    """Normalize video results and independently check that each file exists."""
    inspected = []

    for item in raw_video_items or []:
        if isinstance(item, dict):
            sign_id = item.get("sign_id", "")
            raw_path = item.get("video_path") or item.get("path")
        elif isinstance(item, str):
            raw_path = item
            sign_id = Path(item).stem
        else:
            continue

        if not raw_path:
            continue

        path = Path(raw_path)
        if not path.is_absolute():
            # Resolve relative paths from the project folder (where this script lives).
            path = BASE_DIR / path

        exists = path.is_file()
        inspected.append({
            "sign_id": sign_id,
            "video_path": str(path.resolve()),
            "file_exists": exists,
        })

    predicted_set = set(predicted_sign_ids)
    existing_video_ids = {
        item["sign_id"] for item in inspected
        if item["file_exists"] and item["sign_id"]
    }
    reported_missing_set = set(reported_missing or [])

    # Any predicted sign without an existing corresponding video is missing.
    missing_video_ids = sorted(
        (predicted_set - existing_video_ids) | reported_missing_set
    )
    resolved_video_ids = sorted(predicted_set & existing_video_ids)

    # Keep only paths associated with predicted IDs in the case result.
    relevant_items = [
        item for item in inspected
        if item["sign_id"] in predicted_set
    ]

    return relevant_items, resolved_video_ids, missing_video_ids


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATASET_PATH.name}. Place it beside evaluation.py."
        )

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    result_rows = []

    print(f"Running evaluation on {len(cases)} cases...\n")

    for case in cases:
        start = time.perf_counter()
        result = lookup_signs(case["text"])
        elapsed_ms = (time.perf_counter() - start) * 1000

        expected = sorted(set(case["expected_sign_ids"]))
        predicted = sorted(set(result.get("sign_ids", [])))
        direct_ids = sorted(set(extract_direct_signs(case["text"])))
        semantic_contribution = sorted(set(predicted) - set(direct_ids))

        video_items, resolved_video_ids, missing_video_ids = inspect_video_items(
            result.get("video_paths", []),
            predicted,
            result.get("missing_videos", []),
        )

        if not predicted:
            video_status = "not_applicable"
        elif missing_video_ids:
            video_status = "missing"
        else:
            video_status = "all_found"

        row = {
            "id": case["id"],
            "category": case["category"],
            "text": case["text"],
            "expected_sign_ids": expected,
            "predicted_sign_ids": predicted,
            "direct_sign_ids": direct_ids,
            "semantic_contribution_ids": semantic_contribution,
            "status": result.get("status", "unknown"),
            "exact_match": expected == predicted,
            "video_items": video_items,
            "resolved_video_ids": resolved_video_ids,
            "missing_video_ids": missing_video_ids,
            "video_status": video_status,
            "latency_ms": elapsed_ms,
        }
        result_rows.append(row)

        label = "PASS" if row["exact_match"] else "MISS"
        if not predicted:
            video_label = "no videos expected"
        elif missing_video_ids:
            video_label = f"video files missing: {missing_video_ids}"
        else:
            video_label = f"videos OK: {len(resolved_video_ids)}/{len(predicted)}"

        print(
            f"{label} | {case['id']} | {case['category']} | "
            f"Expected: {expected} | Predicted: {predicted} | "
            f"Status: {row['status']} | {video_label} | {elapsed_ms:.1f} ms"
        )

    overall = calculate_metrics(result_rows)
    groups = defaultdict(list)
    for row in result_rows:
        groups[row["category"]].append(row)

    category_summary = {}
    for category, rows in sorted(groups.items()):
        metrics = calculate_metrics(rows)
        if category == "unsupported":
            rejected = sum(not row["predicted_sign_ids"] for row in rows)
            metrics["correct_rejection_rate"] = safe_divide(rejected, len(rows))
            metrics["false_positive_cases"] = len(rows) - rejected
        category_summary[category] = metrics

    latencies = [row["latency_ms"] for row in result_rows]
    timing = {
        "mean_ms": statistics.mean(latencies) if latencies else 0.0,
        "median_ms": statistics.median(latencies) if latencies else 0.0,
        "min_ms": min(latencies) if latencies else 0.0,
        "max_ms": max(latencies) if latencies else 0.0,
    }

    cases_with_predictions = [row for row in result_rows if row["predicted_sign_ids"]]
    predicted_sign_total = sum(len(row["predicted_sign_ids"]) for row in result_rows)
    resolved_video_total = sum(len(row["resolved_video_ids"]) for row in result_rows)
    missing_video_total = sum(len(row["missing_video_ids"]) for row in result_rows)
    cases_with_all_videos = sum(
        row["video_status"] == "all_found" for row in result_rows
    )
    cases_with_missing_videos = sum(
        row["video_status"] == "missing" for row in result_rows
    )

    video_summary = {
        "cases_with_predictions": len(cases_with_predictions),
        "cases_with_all_predicted_videos_found": cases_with_all_videos,
        "cases_with_missing_videos": cases_with_missing_videos,
        "predicted_sign_count": predicted_sign_total,
        "resolved_video_count": resolved_video_total,
        "missing_video_count": missing_video_total,
        "video_resolution_rate": safe_divide(
            resolved_video_total, predicted_sign_total
        ),
        "note": "Checks file existence only; it does not play the videos.",
    }

    # Save UTF-8-with-BOM CSV so Arabic text opens correctly in Excel on Windows.
    with RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        fieldnames = [
            "id", "category", "text", "expected_sign_ids",
            "predicted_sign_ids", "direct_sign_ids",
            "semantic_contribution_ids", "status", "exact_match",
            "resolved_video_ids", "missing_video_ids", "video_status",
            "video_paths", "latency_ms",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in result_rows:
            paths_text = " | ".join(
                f"{item['sign_id']}={item['video_path']}"
                for item in row["video_items"]
            )
            writer.writerow({
                "id": row["id"],
                "category": row["category"],
                "text": row["text"],
                "expected_sign_ids": "; ".join(row["expected_sign_ids"]),
                "predicted_sign_ids": "; ".join(row["predicted_sign_ids"]),
                "direct_sign_ids": "; ".join(row["direct_sign_ids"]),
                "semantic_contribution_ids": "; ".join(row["semantic_contribution_ids"]),
                "status": row["status"],
                "exact_match": row["exact_match"],
                "resolved_video_ids": "; ".join(row["resolved_video_ids"]),
                "missing_video_ids": "; ".join(row["missing_video_ids"]),
                "video_status": row["video_status"],
                "video_paths": paths_text,
                "latency_ms": round(row["latency_ms"], 2),
            })

    # Include per-case video paths in JSON as well as aggregate video metrics.
    case_video_results = [
        {
            "id": row["id"],
            "text": row["text"],
            "predicted_sign_ids": row["predicted_sign_ids"],
            "video_status": row["video_status"],
            "video_paths": row["video_items"],
            "missing_video_ids": row["missing_video_ids"],
        }
        for row in result_rows
    ]

    summary = {
        "dataset_cases": len(cases),
        "overall": overall,
        "by_category": category_summary,
        "latency": timing,
        "video_delivery": video_summary,
        "case_video_results": case_video_results,
        "notes": [
            "Gold labels are provisional and should be reviewed against the intended sign-language vocabulary by the project team.",
            "The 40 cases are a proposed evaluation set; do not tune thresholds on this set and then report it as an untouched final test set.",
            "Recall@K is not computed because lookup_signs() returns final sign IDs without ranked candidates. Evaluate ranked semantic_search results separately if Recall@3 is required.",
            "Latency excludes model and embedding initialization because these are loaded when sign_lookup is imported.",
            "Video evaluation checks that each predicted sign has a returned path and that the referenced file exists. It does not open or play the video.",
            "Playback should be tested separately through main.py and video_player.py.",
        ],
    }
    SUMMARY_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== OVERALL METRICS ===")
    print(f"Precision (micro):       {overall['precision_micro']:.3f}")
    print(f"Recall (micro):          {overall['recall_micro']:.3f}")
    print(f"F1-score (micro):        {overall['f1_micro']:.3f}")
    print(f"Exact Match Accuracy:    {overall['exact_match_accuracy']:.3f}")

    print("\n=== CATEGORY METRICS ===")
    for category, metrics in category_summary.items():
        print(
            f"{category}: exact match={metrics['exact_match_accuracy']:.3f}, "
            f"P={metrics['precision_micro']:.3f}, "
            f"R={metrics['recall_micro']:.3f}, "
            f"F1={metrics['f1_micro']:.3f}"
        )
        if category == "unsupported":
            print(
                f"  Correct rejection rate: "
                f"{metrics['correct_rejection_rate']:.3f}"
            )

    print("\n=== VIDEO FILE CHECK ===")
    print(f"Predicted signs:       {video_summary['predicted_sign_count']}")
    print(f"Videos found:          {video_summary['resolved_video_count']}")
    print(f"Videos missing:        {video_summary['missing_video_count']}")
    print(f"Video resolution rate: {video_summary['video_resolution_rate']:.3f}")
    print(f"Cases with all videos: {video_summary['cases_with_all_predicted_videos_found']}")
    print(f"Cases with missing videos: {video_summary['cases_with_missing_videos']}")

    print("\n=== INFERENCE TIME (model already loaded) ===")
    print(f"Mean:   {timing['mean_ms']:.1f} ms")
    print(f"Median: {timing['median_ms']:.1f} ms")
    print(f"Min:    {timing['min_ms']:.1f} ms")
    print(f"Max:    {timing['max_ms']:.1f} ms")

    print(f"\nDetailed results (including video paths) saved to: {RESULTS_CSV.name}")
    print(f"Summary (including per-case video paths) saved to: {SUMMARY_JSON.name}")
    print("Note: Evaluation checks video files; it does not play them.")


if __name__ == "__main__":
    main()
