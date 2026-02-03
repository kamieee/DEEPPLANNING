#!/usr/bin/env python
"""
Run multiple shopping and travel tasks with random sampling and generate an HTML report.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import run_single_tasks as rst


def list_case_dirs(root: Path) -> List[Path]:
    return [p for p in root.glob("case_*") if (p / "validation_cases.json").exists()]


def list_travel_dirs(root: Path) -> List[Path]:
    return [p for p in root.glob("id_*") if (p / "attractions" / "attractions.csv").exists()]


def round_robin_sample(groups: List[Tuple[str, List[Path]]], total: int, rng: random.Random) -> Tuple[List[Path], Dict[str, int]]:
    selected: List[Path] = []
    counts = {name: 0 for name, _ in groups}
    pools: List[Tuple[str, List[Path]]] = []
    for name, items in groups:
        items = list(items)
        rng.shuffle(items)
        pools.append((name, items))

    while len(selected) < total and any(items for _, items in pools):
        for name, items in pools:
            if len(selected) >= total:
                break
            if not items:
                continue
            selected.append(items.pop())
            counts[name] += 1
    rng.shuffle(selected)
    return selected, counts


def parse_query_from_messages(messages: List[Dict[str, str]]) -> str:
    payload = rst._extract_user_payload(messages)
    return str(payload.get("query") or "")


def parse_metrics_from_response(text: str) -> Dict[str, Any]:
    obj = rst._parse_json_obj(text)
    if not isinstance(obj, dict):
        return {}
    metrics = {}
    for key in ("total_price", "total_cost", "budget_ok", "constraints_violated", "constraints_satisfied"):
        if key in obj:
            metrics[key] = obj[key]
    return metrics


def compute_shopping_scores(case_dir: Path, reply_text: str, ctx: rst.ShoppingToolContext) -> Dict[str, Any]:
    validation = rst.read_json(case_dir / "validation_cases.json")
    truth = [p.get("product_id") for p in validation.get("ground_truth_products", []) if p.get("product_id")]
    pred_obj = rst._parse_json_obj(reply_text) or {}
    preds = rst._extract_product_ids_from_obj(pred_obj, ctx)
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
        "pred_count": len(preds),
        "truth_count": len(truth),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact_match": exact,
        "missing": sorted(list(truth_set - pred_set)),
        "extra": sorted(list(pred_set - truth_set)),
    }


def compute_travel_constraints(reply_text: str, ctx: rst.TravelToolContext, query: str) -> Dict[str, Any]:
    obj = rst._parse_json_obj(reply_text)
    if not isinstance(obj, dict):
        return {}
    hotel_id, schedule_ids = rst._extract_poi_ids_from_obj(obj, ctx)
    schedule_count = len(schedule_ids)
    attraction_count = 0
    restaurant_count = 0
    for pid in schedule_ids:
        poi = ctx.poi_map.get(pid) or {}
        ptype = (poi.get("type") or "").lower()
        if ptype == "attraction":
            attraction_count += 1
        elif ptype == "restaurant":
            restaurant_count += 1
    hotel_ok = bool(hotel_id) and (ctx.poi_map.get(hotel_id, {}).get("type") == "hotel")
    min_attractions_ok = attraction_count >= 2
    min_restaurants_ok = restaurant_count >= 2
    budget_limit = rst._parse_budget_limit(query)
    total_cost = obj.get("total_cost")
    budget_ok = obj.get("budget_ok")
    if budget_limit is not None and total_cost is not None:
        try:
            budget_ok = float(total_cost) <= float(budget_limit)
        except Exception:
            pass
    valid_ids = not rst._has_invalid_poi_ids(reply_text, ctx)
    checks = [
        ("valid_ids", valid_ids),
        ("has_hotel", hotel_ok),
        ("min_attractions_ok", min_attractions_ok),
        ("min_restaurants_ok", min_restaurants_ok),
    ]
    if budget_ok is not None:
        checks.append(("budget_ok", bool(budget_ok)))
    total_checks = len(checks)
    passed = sum(1 for _, ok in checks if ok)
    compliance_rate = round(passed / total_checks, 4) if total_checks else 0.0
    return {
        "schedule_count": schedule_count,
        "attraction_count": attraction_count,
        "restaurant_count": restaurant_count,
        "has_hotel": hotel_ok,
        "valid_ids": valid_ids,
        "budget_ok": budget_ok,
        "budget_limit": budget_limit,
        "total_cost": total_cost,
        "compliance_rate": compliance_rate,
    }


def run_shopping_case(case_dir: Path, out_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    messages = rst.build_shopping_tool_messages(case_dir) if args.use_tools else rst.build_shopping_messages(case_dir, args.max_products)
    query = parse_query_from_messages(messages)
    start = time.time()
    if args.use_tools:
        ctx = rst.ShoppingToolContext(case_dir)
        reply, messages = rst.run_with_tools(
            messages,
            ctx,
            model=args.model,
            max_rounds=args.max_tool_rounds,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            seed=args.seed,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
            require_tools=True,
        )
        raw_reply = reply
        for _ in range(args.final_retries):
            if not rst._has_invalid_product_ids(reply, ctx):
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": "Invalid product_id detected. Use tools to fetch valid product_id values and output FINAL JSON only.",
            })
            reply, messages = rst.run_with_tools(
                messages,
                ctx,
                model=args.model,
                max_rounds=args.max_tool_rounds,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                frequency_penalty=args.frequency_penalty,
                seed=args.seed,
                timeout=args.timeout,
                retries=args.retries,
                backoff=args.backoff,
                require_tools=True,
            )
            raw_reply = reply
        if args.auto_repair and rst._has_invalid_product_ids(reply, ctx):
            payload = rst._extract_user_payload(messages)
            auto_ids = rst._auto_select_products(payload.get("query", ""), ctx)
            reply = json.dumps({"items": [{"product_id": pid} for pid in auto_ids]}, ensure_ascii=False)
        reply = rst._normalize_shopping_output(reply, ctx, query)
        invalid_ids = rst._has_invalid_product_ids(reply, ctx)
        scores = compute_shopping_scores(case_dir, reply, ctx)
    else:
        reply = rst.call_llm(
            messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            seed=args.seed,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
        )
        raw_reply = reply
        invalid_ids = False
        ctx = rst.ShoppingToolContext(case_dir)
        reply = rst._normalize_shopping_output(reply, ctx, query)
        scores = compute_shopping_scores(case_dir, reply, ctx)

    rst.write_output(out_dir, "shopping", reply, messages, raw_content=raw_reply)
    duration = round(time.time() - start, 2)
    meta = {
        "task_type": "shopping",
        "case_id": case_dir.name,
        "case_dir": str(case_dir),
        "query": query,
        "model": args.model,
        "use_tools": args.use_tools,
        "invalid_ids": invalid_ids,
        "duration_sec": duration,
    }
    meta.update(parse_metrics_from_response(reply))
    meta.update(scores)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def run_travel_case(travel_dir: Path, out_dir: Path, args: argparse.Namespace) -> Dict[str, Any]:
    messages = rst.build_travel_tool_messages(travel_dir, args.travel_query) if args.use_tools else rst.build_travel_messages(travel_dir, args.travel_query)
    query = parse_query_from_messages(messages)
    start = time.time()
    if args.use_tools:
        ctx = rst.TravelToolContext(travel_dir)
        reply, messages = rst.run_with_tools(
            messages,
            ctx,
            model=args.model,
            max_rounds=args.max_tool_rounds,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            seed=args.seed,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
            require_tools=True,
        )
        raw_reply = reply
        for _ in range(args.final_retries):
            if not rst._has_invalid_poi_ids(reply, ctx):
                break
            messages.append({"role": "assistant", "content": reply})
            messages.append({
                "role": "user",
                "content": "Invalid poi_id detected or tool_calls returned. Use tools to fetch valid poi_id values and output FINAL JSON only.",
            })
            reply, messages = rst.run_with_tools(
                messages,
                ctx,
                model=args.model,
                max_rounds=args.max_tool_rounds,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                frequency_penalty=args.frequency_penalty,
                seed=args.seed,
                timeout=args.timeout,
                retries=args.retries,
                backoff=args.backoff,
                require_tools=True,
            )
            raw_reply = reply
        if args.auto_repair and rst._has_invalid_poi_ids(reply, ctx):
            candidates = rst._tool_list_poi_candidates({}, ctx)
            hotels = candidates.get("hotels") or []
            attractions = candidates.get("attractions") or []
            restaurants = candidates.get("restaurants") or []
            hotel_id = hotels[0]["poi_id"] if hotels else ""
            schedule = []
            if attractions:
                schedule.append({"time": "09:00", "activity": "Visit attraction", "poi_id": attractions[0]["poi_id"], "cost": attractions[0].get("ticket_price") or 0})
            if restaurants:
                schedule.append({"time": "12:00", "activity": "Lunch", "poi_id": restaurants[0]["poi_id"], "cost": restaurants[0].get("price_per_person") or 0})
            if len(attractions) > 1:
                schedule.append({"time": "14:30", "activity": "Visit attraction", "poi_id": attractions[1]["poi_id"], "cost": attractions[1].get("ticket_price") or 0})
            if len(restaurants) > 1:
                schedule.append({"time": "17:30", "activity": "Dinner", "poi_id": restaurants[1]["poi_id"], "cost": restaurants[1].get("price_per_person") or 0})
            reply = json.dumps({"hotel": {"poi_id": hotel_id}, "schedule": schedule, "total_cost": 0}, ensure_ascii=False)
        reply = rst._normalize_travel_output(reply, ctx, query)
        invalid_ids = rst._has_invalid_poi_ids(reply, ctx)
        travel_counts = compute_travel_constraints(reply, ctx, query)
    else:
        reply = rst.call_llm(
            messages,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            frequency_penalty=args.frequency_penalty,
            seed=args.seed,
            timeout=args.timeout,
            retries=args.retries,
            backoff=args.backoff,
        )
        raw_reply = reply
        ctx = rst.TravelToolContext(travel_dir)
        reply = rst._normalize_travel_output(reply, ctx, query)
        invalid_ids = rst._has_invalid_poi_ids(reply, ctx)
        travel_counts = compute_travel_constraints(reply, ctx, query)

    rst.write_output(out_dir, "travel", reply, messages, raw_content=raw_reply)
    duration = round(time.time() - start, 2)
    meta = {
        "task_type": "travel",
        "case_id": travel_dir.name,
        "case_dir": str(travel_dir),
        "query": query,
        "model": args.model,
        "use_tools": args.use_tools,
        "invalid_ids": invalid_ids,
        "duration_sec": duration,
    }
    meta.update(parse_metrics_from_response(reply))
    meta.update(travel_counts)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def build_report(output_root: Path, meta_rows: List[Dict[str, Any]], counts: Dict[str, int]) -> None:
    def escape(text: Any) -> str:
        return html.escape(str(text)) if text is not None else ""

    report = output_root / "report.html"
    rows = []
    for meta in meta_rows:
        task_dir = Path(meta["output_dir"])
        parsed_path = task_dir / f"{meta['task_type']}_response.txt"
        raw_path = task_dir / f"{meta['task_type']}_response_raw.txt"
        parsed_text = parsed_path.read_text(encoding="utf-8") if parsed_path.exists() else ""
        raw_text = raw_path.read_text(encoding="utf-8") if raw_path.exists() else ""
        rows.append({
            "meta": meta,
            "parsed": parsed_text,
            "raw": raw_text,
        })

    def label_counts() -> str:
        parts = [f"{k}: {v}" for k, v in counts.items()]
        return "，".join(parts)

    shopping_rows = [m for m in meta_rows if m.get("task_type") == "shopping"]
    travel_rows = [m for m in meta_rows if m.get("task_type") == "travel"]
    tp_sum = sum(m.get("tp", 0) for m in shopping_rows)
    fp_sum = sum(m.get("fp", 0) for m in shopping_rows)
    fn_sum = sum(m.get("fn", 0) for m in shopping_rows)
    avg_f1 = round(sum(m.get("f1", 0.0) for m in shopping_rows) / len(shopping_rows), 4) if shopping_rows else 0.0
    exact_rate = round(sum(1 for m in shopping_rows if m.get("exact_match")) / len(shopping_rows), 4) if shopping_rows else 0.0
    travel_budget_ok = sum(1 for m in travel_rows if m.get("budget_ok") is True)
    travel_invalid = sum(1 for m in travel_rows if m.get("invalid_ids") is True)
    travel_avg_compliance = round(
        sum(m.get("compliance_rate", 0.0) for m in travel_rows) / len(travel_rows), 4
    ) if travel_rows else 0.0

    html_rows = []
    for item in rows:
        meta = item["meta"]
        badge = "ok" if not meta.get("invalid_ids") else "bad"
        budget = meta.get("budget_ok")
        budget_flag = "unknown" if budget is None else ("ok" if budget else "bad")
        html_rows.append(
            f"""
<div class="card" data-type="{escape(meta['task_type'])}" data-status="{badge}" data-budget="{budget_flag}">
  <div class="card-header">
    <div class="title">{escape(meta['task_type']).upper()} / {escape(meta['case_id'])}</div>
    <div class="badges">
      <span class="badge {badge}">ID 合法: {badge}</span>
      <span class="badge {budget_flag}">预算: {budget_flag}</span>
      <span class="badge neutral">耗时:{escape(meta.get('duration_sec'))}s</span>
    </div>
  </div>
  <div class="meta">
    <div><strong>Query</strong>：{escape(meta.get('query'))}</div>
    <div><strong>模型</strong>：{escape(meta.get('model'))}</div>
    <div><strong>输出目录</strong>：{escape(meta.get('output_dir'))}</div>
    {'<div><strong>准确率（对比标准答案）</strong>：P=' + escape(meta.get('precision')) + ' R=' + escape(meta.get('recall')) + ' F1=' + escape(meta.get('f1')) + '（EM=' + escape(meta.get('exact_match')) + '）</div>' if meta.get('task_type') == 'shopping' else ''}
    {'<div><strong>统计</strong>：TP=' + escape(meta.get('tp')) + ' FP=' + escape(meta.get('fp')) + ' FN=' + escape(meta.get('fn')) + '（预测/真值=' + escape(meta.get('pred_count')) + '/' + escape(meta.get('truth_count')) + '）</div>' if meta.get('task_type') == 'shopping' else ''}
    {'<div><strong>行程约束</strong>：合规率=' + escape(meta.get('compliance_rate')) + '，预算通过=' + escape(meta.get('budget_ok')) + '</div>' if meta.get('task_type') == 'travel' else ''}
    {'<div><strong>行程统计</strong>：酒店=' + escape(meta.get('has_hotel')) + '，景点=' + escape(meta.get('attraction_count')) + '，餐厅=' + escape(meta.get('restaurant_count')) + '，安排=' + escape(meta.get('schedule_count')) + ' 项</div>' if meta.get('task_type') == 'travel' else ''}
  </div>
  {'<details><summary>标准答案对比</summary><pre>missing: ' + escape(meta.get('missing')) + '\\nextra: ' + escape(meta.get('extra')) + '</pre></details>' if meta.get('task_type') == 'shopping' else ''}
  <details>
    <summary>解析后输出（可读）</summary>
    <pre>{escape(item['parsed'])}</pre>
  </details>
  <details>
    <summary>原始输出</summary>
    <pre>{escape(item['raw'])}</pre>
  </details>
</div>
"""
        )

    html_doc = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>批量评测报告</title>
  <style>
    body {{ font-family: Arial, sans-serif; background: #f6f7f8; margin: 0; padding: 20px; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
    .summary {{ color: #333; font-size: 14px; }}
    .filters button {{ margin-right: 8px; padding: 6px 10px; border: 1px solid #bbb; background: #fff; cursor: pointer; }}
    .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-bottom: 12px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: center; }}
    .title {{ font-weight: bold; }}
    .badges {{ display: flex; gap: 6px; }}
    .badge {{ padding: 2px 6px; border-radius: 10px; font-size: 12px; }}
    .ok {{ background: #d9f7be; color: #135200; }}
    .bad {{ background: #ffe7ba; color: #874d00; }}
    .neutral {{ background: #e6f7ff; color: #0050b3; }}
    .meta {{ margin: 8px 0; font-size: 13px; color: #555; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #f2f2f2; padding: 8px; border-radius: 6px; }}
  </style>
</head>
<body>
  <div class="header">
    <div class="summary">
      <div><strong>样本数</strong>：{len(rows)}（购物 {len(shopping_rows)} / 旅行 {len(travel_rows)}）</div>
      <div><strong>抽样分布</strong>：{label_counts()}</div>
      <div><strong>购物准确率（对比标准答案）</strong>：F1均值 {avg_f1}，EM比例 {exact_rate}</div>
      <div><strong>购物统计</strong>：TP {tp_sum} / FP {fp_sum} / FN {fn_sum}</div>
      <div><strong>旅行预算通过</strong>：{travel_budget_ok} / {len(travel_rows)}，无效ID {travel_invalid}</div>
      <div><strong>旅行合规率</strong>：均值 {travel_avg_compliance}</div>
    </div>
    <div class="filters">
      <button onclick="filterCards('all')">全部</button>
      <button onclick="filterCards('shopping')">购物</button>
      <button onclick="filterCards('travel')">旅行</button>
      <button onclick="filterCards('bad')">无效ID</button>
      <button onclick="filterCards('budget_bad')">预算失败</button>
    </div>
  </div>
  <div id="cards">
    {''.join(html_rows)}
  </div>
  <script>
    function filterCards(mode) {{
      const cards = document.querySelectorAll('.card');
      cards.forEach(card => {{
        let show = true;
        if (mode === 'shopping' || mode === 'travel') {{
          show = card.dataset.type === mode;
        }} else if (mode === 'bad') {{
          show = card.dataset.status === 'bad';
        }} else if (mode === 'budget_bad') {{
          show = card.dataset.budget === 'bad';
        }}
        card.style.display = show ? 'block' : 'none';
      }});
    }}
  </script>
</body>
</html>"""
    report.write_text(html_doc, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch run shopping + travel tasks with random sampling.")
    parser.add_argument("--shopping-count", type=int, default=3, help="Number of shopping cases to sample")
    parser.add_argument("--travel-count", type=int, default=3, help="Number of travel cases to sample")
    parser.add_argument("--shopping-root", default="database_level1;database_level2;database_level3", help="Shopping roots separated by ';'")
    parser.add_argument("--travel-root", default="database_zh;database_en", help="Travel roots separated by ';'")
    parser.add_argument("--output-dir", default="outputs_batch", help="Root output directory")
    parser.add_argument("--model", default=None, help="LLM model name")
    parser.add_argument("--no-tools", action="store_false", dest="use_tools", help="Disable tool calling")
    parser.add_argument("--max-products", type=int, default=200, help="Max products for non-tool prompt")
    parser.add_argument("--max-tool-rounds", type=int, default=8, help="Max tool-call rounds")
    parser.add_argument("--max-tokens", type=int, default=1800, help="Max tokens per response")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling")
    parser.add_argument("--presence-penalty", type=float, default=None, help="Presence penalty")
    parser.add_argument("--frequency-penalty", type=float, default=None, help="Frequency penalty")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds")
    parser.add_argument("--retries", type=int, default=3, help="Retries for 429/5xx or network errors")
    parser.add_argument("--backoff", type=float, default=2.0, help="Exponential backoff base")
    parser.add_argument("--final-retries", type=int, default=3, help="Retries when final output is invalid")
    parser.add_argument("--auto-repair", action="store_true", help="Auto-repair invalid outputs")
    parser.add_argument("--travel-query", default=None, help="Override travel query text")
    parser.set_defaults(use_tools=True)
    args = parser.parse_args()

    if not args.model:
        args.model = os.environ.get("LLM_MODEL", "")

    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)

    shopping_roots = [Path(p.strip()) for p in args.shopping_root.split(";") if p.strip()]
    travel_roots = [Path(p.strip()) for p in args.travel_root.split(";") if p.strip()]

    shopping_groups: List[Tuple[str, List[Path]]] = []
    for root in shopping_roots:
        if root.exists():
            shopping_groups.append((root.name, list_case_dirs(root)))

    travel_groups: List[Tuple[str, List[Path]]] = []
    for root in travel_roots:
        if root.exists():
            travel_groups.append((root.name, list_travel_dirs(root)))

    if not shopping_groups or not any(items for _, items in shopping_groups):
        print("Warning: no shopping cases found.")
    if not travel_groups or not any(items for _, items in travel_groups):
        print("Warning: no travel cases found.")

    shopping_selected, shopping_counts = round_robin_sample(shopping_groups, args.shopping_count, rng)
    travel_selected, travel_counts = round_robin_sample(travel_groups, args.travel_count, rng)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_root = Path(args.output_dir) / f"run_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    meta_rows: List[Dict[str, Any]] = []
    counts = {}
    counts.update({f"shopping_{k}": v for k, v in shopping_counts.items()})
    counts.update({f"travel_{k}": v for k, v in travel_counts.items()})

    for case_dir in shopping_selected:
        case_out = output_root / "shopping" / case_dir.name
        case_out.mkdir(parents=True, exist_ok=True)
        meta = run_shopping_case(case_dir, case_out, args)
        meta["output_dir"] = str(case_out)
        meta_rows.append(meta)

    for travel_dir in travel_selected:
        travel_out = output_root / "travel" / travel_dir.name
        travel_out.mkdir(parents=True, exist_ok=True)
        meta = run_travel_case(travel_dir, travel_out, args)
        meta["output_dir"] = str(travel_out)
        meta_rows.append(meta)

    (output_root / "report.json").write_text(json.dumps(meta_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report(output_root, meta_rows, counts)

    print("Done. Output root:", output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
