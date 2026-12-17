"""Evaluate the current hybrid sign retrieval pipeline with Recall@1/2/3.

Run from the handoff root after installing backend/requirements.txt:
    python evaluation/evaluation_recall_at_k.py

Outputs are written to new filenames so the earlier evaluation files remain:
    evaluation_results_recall_at_k.csv
    evaluation_summary_recall_at_k.json

Recall@K is computed from the ordered final IDs returned by lookup_signs().
The current hybrid order is:
1) exact/direct matches in input-text order;
2) accepted semantic matches in descending similarity order.

Unsupported cases (no expected sign IDs) are excluded from Recall@K and are
reported separately using correct_rejection_rate.
"""

import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
HANDOFF_ROOT = BASE_DIR.parent
BACKEND_DIR = HANDOFF_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sign_lookup import lookup_signs, extract_direct_signs


DATASET_PATH = BASE_DIR / "evaluation_cases.json"
RESULTS_CSV = BASE_DIR / "evaluation_results_recall_at_k.csv"
SUMMARY_JSON = BASE_DIR / "evaluation_summary_recall_at_k.json"
K_VALUES = (1, 2, 3)


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def unique_in_order(values):
    """Deduplicate IDs without losing retrieval order."""
    return list(dict.fromkeys(values or []))


def calculate_metrics(rows):
    """Set-based micro precision/recall/F1 and exact-match accuracy."""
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


def calculate_recall_at_k(rows, k_values=K_VALUES):
    """Calculate per-query macro Recall@K and corpus micro Recall@K.

    Cases with no expected sign IDs (normally category='unsupported') are
    excluded because Recall has a zero denominator for those queries.
    """
    eligible_rows = [
        row for row in rows if row["expected_sign_ids"]
    ]
    total_relevant = sum(
        len(set(row["expected_sign_ids"])) for row in eligible_rows
    )

    result = {
        "eligible_cases": len(eligible_rows),
        "excluded_cases_without_relevant_signs": len(rows) - len(eligible_rows),
        "macro": {},
        "micro": {},
        "hit_rate": {},
    }

    for k in k_values:
        per_case_recalls = []
        relevant_retrieved_total = 0
        cases_with_hit = 0

        for row in eligible_rows:
            expected = set(row["expected_sign_ids"])
            top_k = set(row["ranked_sign_ids"][:k])
            hits = len(expected & top_k)

            per_case_recalls.append(safe_divide(hits, len(expected)))
            relevant_retrieved_total += hits
            cases_with_hit += int(hits > 0)

        result["macro"][f"recall@{k}"] = (
            statistics.mean(per_case_recalls) if per_case_recalls else None
        )
        result["micro"][f"recall@{k}"] = safe_divide(
            relevant_retrieved_total, total_relevant
        )
        result["hit_rate"][f"hit_rate@{k}"] = safe_divide(
            cases_with_hit, len(eligible_rows)
        )

    return result


def per_case_recall_at_k(row, k_values=K_VALUES):
    expected = set(row["expected_sign_ids"])
    if not expected:
        return {f"recall@{k}": None for k in k_values}

    values = {}
    for k in k_values:
        hits = len(expected & set(row["ranked_sign_ids"][:k]))
        values[f"recall@{k}"] = safe_divide(hits, len(expected))
    return values


def inspect_video_items(raw_video_items, predicted_sign_ids, reported_missing=None):
    """Independently check whether predicted video files exist on disk."""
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

    missing_video_ids = sorted(
        (predicted_set - existing_video_ids) | reported_missing_set
    )
    resolved_video_ids = sorted(predicted_set & existing_video_ids)

    relevant_items = [
        item for item in inspected
        if item["sign_id"] in predicted_set
    ]

    return relevant_items, resolved_video_ids, missing_video_ids


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATASET_PATH.name}. Place it beside this script."
        )

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    result_rows = []

    print(f"Running evaluation on {len(cases)} cases...\n")

    for case in cases:
        start_time = time.perf_counter()
        result = lookup_signs(case["text"])
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        expected = sorted(set(case["expected_sign_ids"]))

        # Prefer an explicit ranked list if the lookup module provides one.
        # Otherwise use sign_ids in the deterministic hybrid output order.
        ranked_ids = unique_in_order(
            result.get("ranked_sign_ids") or result.get("sign_ids", [])
        )
        predicted = sorted(set(ranked_ids))

        direct_ids = unique_in_order(extract_direct_signs(case["text"]))
        direct_id_set = set(direct_ids)
        semantic_contribution = [
            sign_id for sign_id in ranked_ids
            if sign_id not in direct_id_set
        ]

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
            "ranked_sign_ids": ranked_ids,
            "predicted_sign_ids": predicted,
            "top_1_sign_ids": ranked_ids[:1],
            "top_2_sign_ids": ranked_ids[:2],
            "top_3_sign_ids": ranked_ids[:3],
            "direct_sign_ids": direct_ids,
            "semantic_contribution_ids": semantic_contribution,
            "status": result.get("status", "unknown"),
            "exact_match": set(expected) == set(predicted),
            "video_items": video_items,
            "resolved_video_ids": resolved_video_ids,
            "missing_video_ids": missing_video_ids,
            "video_status": video_status,
            "latency_ms": elapsed_ms,
        }
        row.update(per_case_recall_at_k(row))
        result_rows.append(row)

        label = "PASS" if row["exact_match"] else "MISS"
        recall_label = (
            "R@1/2/3=N/A"
            if not expected else
            "R@1/2/3="
            + "/".join(
                f"{row[f'recall@{k}']:.2f}" for k in K_VALUES
            )
        )

        if not predicted:
            video_label = "no videos returned"
        elif missing_video_ids:
            video_label = f"video files missing: {missing_video_ids}"
        else:
            video_label = f"videos OK: {len(resolved_video_ids)}/{len(predicted)}"

        print(
            f"{label} | {case['id']} | {case['category']} | "
            f"Expected: {expected} | Ranked: {ranked_ids} | "
            f"{recall_label} | {video_label} | {elapsed_ms:.1f} ms"
        )

    overall = calculate_metrics(result_rows)
    overall_recall_at_k = calculate_recall_at_k(result_rows)

    groups = defaultdict(list)
    for row in result_rows:
        groups[row["category"]].append(row)

    category_summary = {}
    for category, rows in sorted(groups.items()):
        metrics = calculate_metrics(rows)
        metrics["recall_at_k"] = calculate_recall_at_k(rows)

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

    cases_with_predictions = [
        row for row in result_rows if row["predicted_sign_ids"]
    ]
    predicted_sign_total = sum(
        len(row["predicted_sign_ids"]) for row in result_rows
    )
    resolved_video_total = sum(
        len(row["resolved_video_ids"]) for row in result_rows
    )
    missing_video_total = sum(
        len(row["missing_video_ids"]) for row in result_rows
    )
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

    # Save detailed CSV with per-query Recall@K.
    with RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = [
            "id", "category", "text", "expected_sign_ids",
            "ranked_sign_ids", "top_1_sign_ids", "top_2_sign_ids",
            "top_3_sign_ids", "predicted_sign_ids", "direct_sign_ids",
            "semantic_contribution_ids", "status", "exact_match",
            "recall@1", "recall@2", "recall@3",
            "resolved_video_ids", "missing_video_ids", "video_status",
            "video_paths", "latency_ms",
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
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
                "ranked_sign_ids": "; ".join(row["ranked_sign_ids"]),
                "top_1_sign_ids": "; ".join(row["top_1_sign_ids"]),
                "top_2_sign_ids": "; ".join(row["top_2_sign_ids"]),
                "top_3_sign_ids": "; ".join(row["top_3_sign_ids"]),
                "predicted_sign_ids": "; ".join(row["predicted_sign_ids"]),
                "direct_sign_ids": "; ".join(row["direct_sign_ids"]),
                "semantic_contribution_ids": "; ".join(
                    row["semantic_contribution_ids"]
                ),
                "status": row["status"],
                "exact_match": row["exact_match"],
                "recall@1": row["recall@1"],
                "recall@2": row["recall@2"],
                "recall@3": row["recall@3"],
                "resolved_video_ids": "; ".join(row["resolved_video_ids"]),
                "missing_video_ids": "; ".join(row["missing_video_ids"]),
                "video_status": row["video_status"],
                "video_paths": paths_text,
                "latency_ms": round(row["latency_ms"], 2),
            })

    case_details = [
        {
            "id": row["id"],
            "category": row["category"],
            "text": row["text"],
            "expected_sign_ids": row["expected_sign_ids"],
            "ranked_sign_ids": row["ranked_sign_ids"],
            "top_1_sign_ids": row["top_1_sign_ids"],
            "top_2_sign_ids": row["top_2_sign_ids"],
            "top_3_sign_ids": row["top_3_sign_ids"],
            "recall_at_k": {
                "recall@1": row["recall@1"],
                "recall@2": row["recall@2"],
                "recall@3": row["recall@3"],
            },
            "exact_match": row["exact_match"],
            "status": row["status"],
            "video_status": row["video_status"],
            "video_paths": row["video_items"],
            "missing_video_ids": row["missing_video_ids"],
            "latency_ms": round(row["latency_ms"], 2),
        }
        for row in result_rows
    ]

    summary = {
        "dataset_cases": len(cases),
        "overall": overall,
        "recall_at_k": overall_recall_at_k,
        "by_category": category_summary,
        "latency": timing,
        "video_delivery": video_summary,
        "case_results": case_details,
        "evaluation_method": {
            "ranking_source": (
                "Uses ranked_sign_ids returned by lookup_signs() when present; "
                "otherwise uses sign_ids in their returned order."
            ),
            "hybrid_order": (
                "The current lookup_signs() order is direct/exact matches first "
                "in input-text order, followed by accepted semantic matches "
                "in the order returned by select_semantic_units() "
                "(descending similarity among accepted candidates)."
            ),
            "recall_at_k_definition": (
                "For each supported query: relevant sign IDs within the first "
                "K returned IDs divided by the total expected relevant sign IDs."
            ),
            "macro_recall": (
                "Unweighted mean of per-query Recall@K over supported cases."
            ),
            "micro_recall": (
                "Total relevant IDs retrieved in top K divided by total expected "
                "relevant IDs across supported cases."
            ),
            "hit_rate": (
                "Fraction of supported queries with at least one relevant ID "
                "within the first K returned IDs."
            ),
            "unsupported_handling": (
                "Cases with an empty expected_sign_ids list are excluded from "
                "Recall@K and evaluated separately using correct rejection rate."
            ),
        },
        "notes": [
            "Gold labels are provisional and should be reviewed against the intended sign-language vocabulary.",
            "The 40 cases are a proposed evaluation set; do not tune thresholds on this set and then report it as an untouched final test set.",
            "Recall@K is computed over the ordered final IDs returned by the hybrid lookup pipeline, not over every raw semantic_search candidate.",
            "The ranked output uses exact/direct matches first and accepted semantic matches afterward; it is a hybrid retrieval order, not a globally calibrated cosine-similarity ranking across all IDs.",
            "Latency excludes model and embedding initialization because these are loaded when sign_lookup is imported.",
            "Video evaluation checks file existence only; it does not play videos.",
            "Playback should be tested separately through the API/frontend.",
        ],
    }
    SUMMARY_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== OVERALL SET-BASED METRICS ===")
    print(f"Precision (micro):       {overall['precision_micro']:.3f}")
    print(f"Recall (micro):          {overall['recall_micro']:.3f}")
    print(f"F1-score (micro):        {overall['f1_micro']:.3f}")
    print(f"Exact Match Accuracy:    {overall['exact_match_accuracy']:.3f}")

    print("\n=== RECALL@K (SUPPORTED CASES ONLY) ===")
    print(
        "Eligible queries:",
        overall_recall_at_k["eligible_cases"],
        "| Excluded unsupported/empty-gold queries:",
        overall_recall_at_k["excluded_cases_without_relevant_signs"],
    )
    for k in K_VALUES:
        key = f"recall@{k}"
        macro = overall_recall_at_k["macro"][key]
        micro = overall_recall_at_k["micro"][key]
        hit_rate = overall_recall_at_k["hit_rate"][f"hit_rate@{k}"]
        print(
            f"{key}: macro={macro:.3f} | micro={micro:.3f} "
            f"| hit-rate={hit_rate:.3f}"
        )

    print("\n=== CATEGORY METRICS ===")
    for category, metrics in category_summary.items():
        print(
            f"{category}: exact match={metrics['exact_match_accuracy']:.3f}, "
            f"P={metrics['precision_micro']:.3f}, "
            f"R={metrics['recall_micro']:.3f}, "
            f"F1={metrics['f1_micro']:.3f}"
        )
        for k in K_VALUES:
            value = metrics["recall_at_k"]["macro"][f"recall@{k}"]
            formatted = "N/A" if value is None else f"{value:.3f}"
            print(f"  Recall@{k}: {formatted}")

        if category == "unsupported":
            print(
                "  Correct rejection rate: "
                f"{metrics['correct_rejection_rate']:.3f}"
            )

    print("\n=== VIDEO FILE CHECK ===")
    print(f"Predicted signs:       {video_summary['predicted_sign_count']}")
    print(f"Videos found:          {video_summary['resolved_video_count']}")
    print(f"Videos missing:        {video_summary['missing_video_count']}")
    print(f"Video resolution rate: {video_summary['video_resolution_rate']:.3f}")
    print(
        "Cases with all videos:",
        video_summary["cases_with_all_predicted_videos_found"]
    )
    print(
        "Cases with missing videos:",
        video_summary["cases_with_missing_videos"]
    )

    print("\n=== INFERENCE TIME (model already loaded) ===")
    print(f"Mean:   {timing['mean_ms']:.1f} ms")
    print(f"Median: {timing['median_ms']:.1f} ms")
    print(f"Min:    {timing['min_ms']:.1f} ms")
    print(f"Max:    {timing['max_ms']:.1f} ms")

    print(f"\nDetailed results saved to: {RESULTS_CSV.name}")
    print(f"Summary saved to: {SUMMARY_JSON.name}")
    print("Note: video checks verify file existence; they do not play videos.")


if __name__ == "__main__":
    main()
