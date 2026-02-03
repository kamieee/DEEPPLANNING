#!/usr/bin/env python
"""
Evaluate shopping outputs against ground truth.

Usage:
  python evaluate_cases.py --case-dir database_level2/case_1 --output outputs_tools_qwen3_v3
  python evaluate_cases.py --cases-root database_level2 --output outputs_tools_qwen3_v3 --glob "case_*"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_budget_range(query: str) -> Tuple[float, float] | None:
    if not query:
        return None
    patterns = [
        r"budget\s*(?:is|:)?\s*between\s*(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*(\d+(?:\.\d+)?)",
        r"budget\s*(?:is|:)?\s*(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)",
        r"预算.*?(\d+(?:\.\d+)?)\s*(?:到|至|-)\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.I)
        if m:
            try:
                return float(m.group(1)), float(m.group(2))
            except Exception:
                return None
    return None


def load_pred_items(output_dir: Path) -> List[str]:
    resp_path = output_dir / "shopping_response.txt"
    if not resp_path.exists():
        return []
    text = resp_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
    except Exception:
        return []
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if not isinstance(obj, dict):
        return []
    items = obj.get("items") or []
    preds: List[str] = []
    for it in items:
        if isinstance(it, dict):
            pid = it.get("product_id")
            if pid:
                preds.append(pid)
        elif isinstance(it, str):
            preds.append(it)
    return preds


def compute_scores(truth: List[str], preds: List[str]) -> Dict[str, Any]:
    truth_set = set(truth)
    pred_set = set(preds)
    tp = len(truth_set & pred_set)
    fp = len(pred_set - truth_set)
    fn = len(truth_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    exact = (truth_set == pred_set) and (len(truth) == len(preds))
    return {
        "exact_match": exact,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missing": sorted(list(truth_set - pred_set)),
        "extra": sorted(list(pred_set - truth_set)),
    }


def evaluate_case(case_dir: Path, output_dir: Path) -> Dict[str, Any]:
    validation = read_json(case_dir / "validation_cases.json")
    truth = [p.get("product_id") for p in validation.get("ground_truth_products", []) if p.get("product_id")]
    preds = load_pred_items(output_dir)
    scores = compute_scores(truth, preds)

    budget = parse_budget_range(validation.get("query", ""))
    scores["budget_range"] = budget
    scores["pred_count"] = len(preds)
    scores["truth_count"] = len(truth)
    scores["case_dir"] = str(case_dir)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate shopping outputs vs ground truth.")
    parser.add_argument("--case-dir", default=None, help="Single case directory")
    parser.add_argument("--cases-root", default=None, help="Root with case_* subdirs")
    parser.add_argument("--glob", default="case_*", help="Glob for case dirs under cases-root")
    parser.add_argument("--output", required=True, help="Output directory that contains shopping_response.txt")
    parser.add_argument("--report", default="outputs_eval/report.json", help="Report output path")
    args = parser.parse_args()

    output_dir = Path(args.output)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    if args.case_dir:
        results.append(evaluate_case(Path(args.case_dir), output_dir))
    elif args.cases_root:
        for case_dir in sorted(Path(args.cases_root).glob(args.glob)):
            if (case_dir / "validation_cases.json").exists():
                results.append(evaluate_case(case_dir, output_dir))
    else:
        raise SystemExit("Provide --case-dir or --cases-root")

    summary = {
        "cases": results,
        "avg_f1": round(sum(r["f1"] for r in results) / len(results), 4) if results else 0.0,
        "exact_match_rate": round(sum(1 for r in results if r["exact_match"]) / len(results), 4) if results else 0.0,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
    print("Report written to", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
