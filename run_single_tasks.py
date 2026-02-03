#!/usr/bin/env python
"""
Run one shopping task and one travel task by calling a remote LLM API.

Expected env vars:
  LLM_API_BASE   e.g. https://api.example.com/v1 or https://api.example.com/v1/chat/completions
  LLM_API_KEY    your API key/token
  LLM_MODEL      model name
Optional:
  LLM_API_HEADER header name for the API key (default: Authorization)
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import random
import time
from urllib import request, error


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def call_llm(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    top_p: float | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    seed: int | None = None,
    timeout: int = 120,
    retries: int = 2,
    backoff: float = 2.0,
) -> str:
    base = os.environ.get("LLM_API_BASE", "").strip()
    key = os.environ.get("LLM_API_KEY", "").strip()
    if not base or not key:
        raise RuntimeError("LLM_API_BASE and LLM_API_KEY are required.")
    if not model:
        raise RuntimeError("LLM_MODEL is required (or pass --model).")

    if base.endswith("/chat/completions"):
        url = base
    else:
        url = base.rstrip("/") + "/chat/completions"

    header_name = os.environ.get("LLM_API_HEADER", "Authorization")
    headers = {"Content-Type": "application/json"}
    if header_name.lower() == "authorization":
        headers["Authorization"] = f"Bearer {key}"
    else:
        headers[header_name] = key

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if seed is not None:
        payload["seed"] = seed
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            last_err = None
            break
        except error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            msg = f"LLM API error: {e.code} {e.reason}\n{detail}"
            last_err = RuntimeError(msg)
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep((backoff ** attempt) + random.random())
                continue
            raise last_err from e
        except error.URLError as e:
            last_err = RuntimeError(f"LLM API connection error: {e}")
            if attempt < retries:
                time.sleep((backoff ** attempt) + random.random())
                continue
            raise last_err from e
    if last_err is not None:
        raise last_err

    try:
        return data["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Unexpected LLM response format: {data}") from e


def _extract_json_snippet(text: str) -> str | None:
    if not text:
        return None
    fenced = re.search(r"```json\\s*(.*?)\\s*```", text, re.S)
    if fenced:
        return fenced.group(1).strip()
    fenced = re.search(r"```\\s*(.*?)\\s*```", text, re.S)
    if fenced:
        return fenced.group(1).strip()
    start_candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not start_candidates:
        return None
    start = min(start_candidates)
    tail = text[start:]
    for end in range(len(tail), max(len(tail) - 5000, 0), -1):
        snippet = tail[:end].strip()
        if snippet.endswith("}") or snippet.endswith("]"):
            return snippet
    return None


def _parse_json_obj(text: str) -> Any | None:
    snippet = _extract_json_snippet(text)
    if not snippet:
        return None
    try:
        obj = json.loads(snippet)
        if isinstance(obj, str):
            inner = obj.strip()
            if (inner.startswith("{") and inner.endswith("}")) or (inner.startswith("[") and inner.endswith("]")):
                try:
                    return json.loads(inner)
                except Exception:
                    return obj
        return obj
    except Exception:
        pass
    try:
        cleaned = re.sub(r"\\btrue\\b", "True", snippet, flags=re.I)
        cleaned = re.sub(r"\\bfalse\\b", "False", cleaned, flags=re.I)
        cleaned = re.sub(r"\\bnull\\b", "None", cleaned, flags=re.I)
        return ast.literal_eval(cleaned)
    except Exception:
        return None


def _parse_tool_calls(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        if "tool" in obj:
            return [obj]
        if "tool_calls" in obj and isinstance(obj["tool_calls"], list):
            return obj["tool_calls"]
    if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
        if all("tool" in x for x in obj):
            return obj
    return []


def _tool_result_message(results: List[Dict[str, Any]]) -> Dict[str, str]:
    return {"role": "user", "content": json.dumps({"tool_results": results}, ensure_ascii=True)}


def _coerce_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _coerce_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()


def _norm_demo(value: Any) -> str:
    v = _norm_text(value)
    mapping = {
        "women": "Women",
        "woman": "Women",
        "female": "Women",
        "men": "Men",
        "man": "Men",
        "male": "Men",
        "unisex": "Unisex",
        "kids": "Kids",
        "kid": "Kids",
        "youth": "Youth",
    }
    return mapping.get(v, str(value).strip() if value is not None else "")


def _parse_budget_range(query: str) -> Tuple[float, float] | None:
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


def _parse_budget_limit(query: str) -> float | None:
    if not query:
        return None
    if _parse_budget_range(query) is not None:
        return None
    patterns = [
        r"budget\s*limit\s*(?:is)?\s*(\d+(?:\.\d+)?)",
        r"budget\s*(?:under|<=|less than)\s*(\d+(?:\.\d+)?)",
        r"budget\s*(?:is|:)?\s*(\d+(?:\.\d+)?)",
        r"预算.*?(?:不超过|低于|小于)\s*(\d+(?:\.\d+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.I)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                return None
    return None


def _unique_preserve(values: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for v in values:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def _product_score(p: Dict[str, Any]) -> Tuple[float, float, float]:
    sales_total = (p.get("sales_volume") or {}).get("total") or 0
    rating_avg = (p.get("rating") or {}).get("average_score") or 0.0
    price = p.get("price") or 0.0
    return (float(sales_total), float(rating_avg), -float(price))


def _match_product_id_by_name(name: str, ctx: "ShoppingToolContext") -> str | None:
    key = _norm_text(name)
    if not key:
        return None
    candidates = ctx.product_name_map.get(key, [])
    if not candidates:
        for p in ctx.products:
            pname = _norm_text(p.get("name"))
            if not pname:
                continue
            if key in pname or pname in key:
                candidates.append(p)
    if not candidates:
        return None
    best = max(candidates, key=_product_score)
    return best.get("product_id")


def _resolve_product_id(value: Any, ctx: "ShoppingToolContext") -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in ctx.product_map:
        return text
    pid = ctx.product_id_map_lower.get(text.lower())
    if pid:
        return pid
    return _match_product_id_by_name(text, ctx)


def _poi_score(p: Dict[str, Any]) -> float:
    rating = p.get("rating")
    try:
        return float(rating) if rating is not None else 0.0
    except Exception:
        return 0.0


def _match_poi_id_by_name(name: str, ctx: "TravelToolContext", poi_type: str | None = None) -> str | None:
    key = _norm_text(name)
    if not key:
        return None
    candidates = ctx.poi_name_map.get(key, [])
    if poi_type:
        candidates = [p for p in candidates if _norm_text(p.get("type")) == _norm_text(poi_type)]
    if not candidates:
        for p in ctx.poi_map.values():
            pname = _norm_text(p.get("name"))
            if not pname:
                continue
            if key in pname or pname in key:
                if poi_type and _norm_text(p.get("type")) != _norm_text(poi_type):
                    continue
                candidates.append(p)
    if not candidates:
        return None
    best = max(candidates, key=_poi_score)
    return best.get("poi_id")


def _resolve_poi_id(value: Any, ctx: "TravelToolContext", poi_type: str | None = None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text in ctx.poi_map:
        return text
    pid = ctx.poi_id_map_lower.get(text.lower())
    if pid:
        return pid
    return _match_poi_id_by_name(text, ctx, poi_type=poi_type)


def extract_keywords_from_query(query: str) -> List[str]:
    keywords: List[str] = []
    keywords.extend(re.findall(r"'([^']+)'", query))
    keywords.extend(re.findall(r"\"([^\"]+)\"", query))
    return [k.strip() for k in keywords if k.strip()]


def filter_products_for_prompt(products: List[Dict[str, Any]], query: str) -> List[Dict[str, Any]]:
    query_l = query.lower()
    brands = {p.get("brand", "") for p in products if p.get("brand")}
    colors = {p.get("color", "") for p in products if p.get("color")}

    picked_brands = {b for b in brands if b.lower() in query_l}
    picked_colors = {c for c in colors if c.lower() in query_l}
    keywords = extract_keywords_from_query(query)

    if not picked_brands and not picked_colors and not keywords:
        return products

    def match(p: Dict[str, Any]) -> bool:
        if picked_brands and p.get("brand") in picked_brands:
            return True
        if picked_colors and p.get("color") in picked_colors:
            return True
        name = p.get("name", "")
        for k in keywords:
            if k.lower() in name.lower():
                return True
        return False

    return [p for p in products if match(p)]


def summarize_product(p: Dict[str, Any], transport_time: int | None = None) -> Dict[str, Any]:
    rating = p.get("rating", {})
    sales = p.get("sales_volume", {})
    summary = {
        "product_id": p.get("product_id"),
        "name": p.get("name"),
        "price": p.get("price"),
        "brand": p.get("brand"),
        "color": p.get("color"),
        "size": p.get("size"),
        "stock_quantity": p.get("stock_quantity"),
        "target_demographic": p.get("target_demographic"),
        "sales_volume_monthly": sales.get("monthly"),
        "sales_volume_total": sales.get("total"),
        "rating_average": rating.get("average_score"),
        "rating_total_reviews": rating.get("total_reviews"),
        "rating_5_star": rating.get("distribution", {}).get("5_star"),
        "rating_4_star": rating.get("distribution", {}).get("4_star"),
        "rating_3_star": rating.get("distribution", {}).get("3_star"),
        "rating_2_star": rating.get("distribution", {}).get("2_star"),
        "rating_1_star": rating.get("distribution", {}).get("1_star"),
        "shipping_origin": p.get("shipping_info", {}).get("origin"),
        "shipping_provider": p.get("shipping_info", {}).get("provider"),
    }
    if transport_time is not None:
        summary["transport_time_est_days"] = transport_time
    return summary


def estimate_transport_time(origin: str | None, user_province: str | None) -> int | None:
    if not origin or not user_province:
        return None
    if origin == user_province:
        return 1
    return 2


class ShoppingToolContext:
    def __init__(self, case_dir: Path) -> None:
        self.case_dir = case_dir
        self.products = read_jsonl(case_dir / "products.jsonl")
        self.product_map = {p.get("product_id"): p for p in self.products}
        self.product_id_map_lower = {
            str(pid).lower(): pid for pid in self.product_map if pid is not None
        }
        self.product_name_map: Dict[str, List[Dict[str, Any]]] = {}
        for p in self.products:
            name = p.get("name")
            if name:
                key = _norm_text(name)
                if key:
                    self.product_name_map.setdefault(key, []).append(p)
        self.user_info = read_json(case_dir / "user_info.json")
        self.cart = read_json(case_dir / "cart.json")
        self.user_province = (self.user_info.get("shipping_addresses") or {}).get("province")


class TravelToolContext:
    def __init__(self, travel_dir: Path) -> None:
        self.travel_dir = travel_dir
        self.attractions = read_csv_rows(travel_dir / "attractions" / "attractions.csv")
        self.hotels = read_csv_rows(travel_dir / "hotels" / "hotels.csv")
        self.restaurants = read_csv_rows(travel_dir / "restaurants" / "restaurants.csv")
        self.distance_rows = read_csv_rows(travel_dir / "transportation" / "distance_matrix.csv")
        self.distance_lookup = build_distance_lookup(self.distance_rows)
        self.poi_map: Dict[str, Dict[str, Any]] = {}
        self.default_city = self._infer_city()
        self._build_poi_map()
        self.poi_id_map_lower: Dict[str, str] = {}
        self.poi_name_map: Dict[str, List[Dict[str, Any]]] = {}
        for pid, poi in self.poi_map.items():
            if pid:
                self.poi_id_map_lower[str(pid).lower()] = pid
            name = poi.get("name")
            if name:
                key = _norm_text(name)
                if key:
                    self.poi_name_map.setdefault(key, []).append(poi)

    def _infer_city(self) -> str | None:
        cities = []
        for row in self.attractions:
            city = (row.get("city") or "").strip()
            if city:
                cities.append(city)
        uniq = sorted(set(cities))
        if len(uniq) == 1:
            return uniq[0]
        return None

    def _build_poi_map(self) -> None:
        poi_id = 1
        for row in self.attractions:
            self.poi_map[f"A{poi_id}"] = {
                "poi_id": f"A{poi_id}",
                "name": row.get("attraction_name"),
                "type": "attraction",
                "city": row.get("city"),
                "rating": _coerce_float(row.get("rating")),
                "open": row.get("opening_time"),
                "close": row.get("closing_time"),
                "min_hours": _coerce_float(row.get("min_visit_hours")),
                "max_hours": _coerce_float(row.get("max_visit_hours")),
                "ticket_price": _coerce_float(row.get("ticket_price")),
                "coord": coord_str(row),
            }
            poi_id += 1
        for row in self.hotels:
            self.poi_map[f"H{poi_id}"] = {
                "poi_id": f"H{poi_id}",
                "name": row.get("name"),
                "type": "hotel",
                "city": row.get("city"),
                "rating": _coerce_float(row.get("score")),
                "price": _coerce_float(row.get("price")),
                "coord": coord_str(row),
            }
            poi_id += 1
        for row in self.restaurants:
            self.poi_map[f"R{poi_id}"] = {
                "poi_id": f"R{poi_id}",
                "name": row.get("restaurant_name"),
                "type": "restaurant",
                "city": row.get("city"),
                "rating": _coerce_float(row.get("rating")),
                "open": row.get("opening_time"),
                "close": row.get("closing_time"),
                "price_per_person": _coerce_float(row.get("price_per_person")),
                "coord": coord_str(row),
            }
            poi_id += 1


def _tool_search_products(args: Dict[str, Any], ctx: ShoppingToolContext) -> List[Dict[str, Any]]:
    brand = _norm_text(args.get("brand"))
    color = _norm_text(args.get("color"))
    size = str(args.get("size")).strip() if args.get("size") is not None else ""
    target_demo = _norm_demo(args.get("target_demographic"))
    name_contains = _norm_text(args.get("name_contains"))
    min_sales_monthly = _coerce_int(args.get("min_sales_monthly"))
    min_sales_total = _coerce_int(args.get("min_sales_total"))
    min_total_reviews = _coerce_int(args.get("min_total_reviews"))
    min_rating_avg = _coerce_float(args.get("min_rating_avg"))
    min_4_star = _coerce_int(args.get("min_4_star"))
    min_5_star = _coerce_int(args.get("min_5_star"))
    max_1_star = _coerce_int(args.get("max_1_star"))
    max_2_star = _coerce_int(args.get("max_2_star"))
    max_3_star = _coerce_int(args.get("max_3_star"))
    min_stock = _coerce_int(args.get("min_stock"))
    price_min = _coerce_float(args.get("price_min"))
    price_max = _coerce_float(args.get("price_max"))
    transport_time_max = _coerce_int(args.get("transport_time_max"))
    top_k = _coerce_int(args.get("top_k")) or 20
    top_k = min(max(top_k, 1), 50)
    sort_by = args.get("sort_by") or "sales_total_desc"

    def match(p: Dict[str, Any], f_brand: str, f_color: str, f_size: str, f_demo: str,
              f_name: str, f_tmax: int | None) -> bool:
        if f_brand and _norm_text(p.get("brand")) != f_brand:
            return False
        if f_color and _norm_text(p.get("color")) != f_color:
            return False
        if f_size and str(p.get("size")).strip() != f_size:
            return False
        if f_demo and _norm_demo(p.get("target_demographic")) != f_demo:
            return False
        if f_name:
            name = _norm_text(p.get("name"))
            if f_name not in name:
                return False
        sales = p.get("sales_volume") or {}
        rating = p.get("rating") or {}
        dist = rating.get("distribution") or {}
        if min_sales_monthly is not None and (sales.get("monthly") or 0) < min_sales_monthly:
            return False
        if min_sales_total is not None and (sales.get("total") or 0) < min_sales_total:
            return False
        if min_total_reviews is not None and (rating.get("total_reviews") or 0) < min_total_reviews:
            return False
        if min_rating_avg is not None and (rating.get("average_score") or 0.0) < min_rating_avg:
            return False
        if max_1_star is not None and (dist.get("1_star") or 0) > max_1_star:
            return False
        if max_2_star is not None and (dist.get("2_star") or 0) > max_2_star:
            return False
        if max_3_star is not None and (dist.get("3_star") or 0) > max_3_star:
            return False
        if min_4_star is not None and (dist.get("4_star") or 0) < min_4_star:
            return False
        if min_5_star is not None and (dist.get("5_star") or 0) < min_5_star:
            return False
        if min_stock is not None and (p.get("stock_quantity") or 0) < min_stock:
            return False
        if price_min is not None and (p.get("price") or 0.0) < price_min:
            return False
        if price_max is not None and (p.get("price") or 0.0) > price_max:
            return False
        if f_tmax is not None:
            est = estimate_transport_time((p.get("shipping_info") or {}).get("origin"), ctx.user_province)
            if est is None or est > f_tmax:
                return False
        return True

    def search_with_filters(f_brand: str, f_color: str, f_size: str, f_demo: str,
                            f_name: str, f_tmax: int | None) -> List[Dict[str, Any]]:
        return [p for p in ctx.products if match(p, f_brand, f_color, f_size, f_demo, f_name, f_tmax)]

    relaxed: List[str] = []
    # Primary search
    matched = search_with_filters(brand, color, size, target_demo, name_contains, transport_time_max)

    # Relax strategy if empty (drop name_contains -> transport_time -> target_demo -> color)
    if not matched and name_contains:
        relaxed.append("dropped name_contains")
        matched = search_with_filters(brand, color, size, target_demo, "", transport_time_max)
    if not matched and transport_time_max is not None:
        relaxed.append("dropped transport_time_max")
        matched = search_with_filters(brand, color, size, target_demo, name_contains, None)
    if not matched and target_demo:
        relaxed.append("dropped target_demographic")
        matched = search_with_filters(brand, color, size, "", name_contains, transport_time_max)
    if not matched and color:
        relaxed.append("dropped color")
        matched = search_with_filters(brand, "", size, target_demo, name_contains, transport_time_max)

    def sort_key(p: Dict[str, Any]) -> Tuple[float, float]:
        rating = p.get("rating") or {}
        sales = p.get("sales_volume") or {}
        if sort_by == "price_asc":
            return (p.get("price") or 0.0, 0.0)
        if sort_by == "price_desc":
            return (-(p.get("price") or 0.0), 0.0)
        if sort_by == "rating_desc":
            return (-(rating.get("average_score") or 0.0), 0.0)
        if sort_by == "reviews_desc":
            return (-(rating.get("total_reviews") or 0), 0.0)
        return (-(sales.get("total") or 0), -(rating.get("average_score") or 0.0))

    matched = sorted(matched, key=sort_key)[:top_k]
    summaries = [
        summarize_product(p, estimate_transport_time((p.get("shipping_info") or {}).get("origin"), ctx.user_province))
        for p in matched
    ]
    if relaxed:
        return {"items": summaries, "relaxed_filters": relaxed}
    return {"items": summaries, "relaxed_filters": []}


def _tool_get_product(args: Dict[str, Any], ctx: ShoppingToolContext) -> Dict[str, Any]:
    pid = args.get("product_id")
    if not pid or pid not in ctx.product_map:
        return {"error": f"product_id not found: {pid}"}
    p = ctx.product_map[pid]
    return summarize_product(p, estimate_transport_time((p.get("shipping_info") or {}).get("origin"), ctx.user_province))


def _tool_search_pois(args: Dict[str, Any], ctx: TravelToolContext) -> List[Dict[str, Any]]:
    poi_type = _norm_text(args.get("type"))
    name_contains = _norm_text(args.get("name_contains"))
    requested_city = (args.get("city") or "").strip()
    rating_min = _coerce_float(args.get("rating_min"))
    price_max = _coerce_float(args.get("price_max"))
    limit = _coerce_int(args.get("limit")) or 10
    limit = min(max(limit, 1), 30)

    def filter_with_city(city_value: str | None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for p in ctx.poi_map.values():
            if poi_type and _norm_text(p.get("type")) != poi_type:
                continue
            if city_value and (p.get("city") or "").strip() != city_value:
                continue
            if name_contains and name_contains not in _norm_text(p.get("name")):
                continue
            if rating_min is not None and (p.get("rating") or 0.0) < rating_min:
                continue
            if price_max is not None:
                price = p.get("price")
                if price is None:
                    price = p.get("ticket_price")
                if price is None:
                    price = p.get("price_per_person")
                if price is not None and price > price_max:
                    continue
            results.append(p)
        results = sorted(results, key=lambda r: r.get("rating") or 0.0, reverse=True)[:limit]
        return results

    effective_city = ctx.default_city or requested_city
    relaxed: List[str] = []
    results = filter_with_city(effective_city if effective_city else None)
    if not results and effective_city:
        # Relax city constraint if it yields no results.
        relaxed.append("dropped city")
        results = filter_with_city(None)
    return {"items": results, "relaxed_filters": relaxed}


def _tool_get_poi(args: Dict[str, Any], ctx: TravelToolContext) -> Dict[str, Any]:
    pid = args.get("poi_id")
    if not pid or pid not in ctx.poi_map:
        return {"error": f"poi_id not found: {pid}"}
    return ctx.poi_map[pid]


def _tool_get_distance(args: Dict[str, Any], ctx: TravelToolContext) -> Dict[str, Any]:
    from_id = args.get("from_poi_id")
    to_id = args.get("to_poi_id")
    if not from_id or not to_id:
        return {"error": "from_poi_id and to_poi_id are required"}
    if from_id not in ctx.poi_map or to_id not in ctx.poi_map:
        return {"error": "poi_id not found"}
    origin = ctx.poi_map[from_id]["coord"]
    dest = ctx.poi_map[to_id]["coord"]
    row = ctx.distance_lookup.get((origin, dest))
    if not row:
        return {"error": "distance not found"}
    return {
        "from": from_id,
        "to": to_id,
        "distance_meters": _coerce_int(row.get("distance_meters")),
        "duration_minutes": _coerce_int(row.get("duration_minutes")),
        "cost": _coerce_float(row.get("cost")),
    }


def _tool_list_poi_candidates(args: Dict[str, Any], ctx: TravelToolContext) -> Dict[str, Any]:
    hotel_k = _coerce_int(args.get("hotel_k")) or 5
    attraction_k = _coerce_int(args.get("attraction_k")) or 8
    restaurant_k = _coerce_int(args.get("restaurant_k")) or 8
    hotel_k = min(max(hotel_k, 1), 15)
    attraction_k = min(max(attraction_k, 1), 20)
    restaurant_k = min(max(restaurant_k, 1), 20)

    def top_by_type(poi_type: str, k: int) -> List[Dict[str, Any]]:
        items = [p for p in ctx.poi_map.values() if p.get("type") == poi_type]
        items = sorted(items, key=lambda r: r.get("rating") or 0.0, reverse=True)[:k]
        return items

    return {
        "hotels": top_by_type("hotel", hotel_k),
        "attractions": top_by_type("attraction", attraction_k),
        "restaurants": top_by_type("restaurant", restaurant_k),
    }


def _extract_user_payload(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        obj = _parse_json_obj(msg.get("content", ""))
        if isinstance(obj, dict) and obj.get("task"):
            return obj
    return {}


def _extract_product_id_from_item(item: Any, ctx: ShoppingToolContext) -> str | None:
    if isinstance(item, dict):
        pid = (
            item.get("product_id")
            or item.get("productId")
            or item.get("productID")
            or item.get("id")
            or item.get("sku")
        )
        if pid:
            return _resolve_product_id(pid, ctx)
        name = item.get("name") or item.get("product_name") or item.get("title")
        if name:
            return _resolve_product_id(name, ctx)
        return None
    if isinstance(item, str):
        return _resolve_product_id(item, ctx)
    return None


def _extract_product_ids_from_obj(obj: Any, ctx: ShoppingToolContext) -> List[str]:
    if not isinstance(obj, dict):
        return []
    items = obj.get("items")
    if items is None:
        items = obj.get("products") or obj.get("product_ids") or obj.get("productIds")
    if isinstance(items, str):
        items = [items]
    if isinstance(items, dict):
        items = list(items.values())
    if not isinstance(items, list):
        return []
    product_ids: List[str] = []
    for it in items:
        pid = _extract_product_id_from_item(it, ctx)
        if pid:
            product_ids.append(pid)
    return _unique_preserve(product_ids)


def _extract_product_reasons(obj: Any, ctx: ShoppingToolContext) -> Dict[str, str]:
    if not isinstance(obj, dict):
        return {}
    items = obj.get("items") or []
    if not isinstance(items, list):
        return {}
    reasons: Dict[str, str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        pid = _extract_product_id_from_item(it, ctx)
        reason = it.get("reason") or it.get("why") or it.get("rationale")
        if pid and reason:
            reasons[pid] = str(reason).strip()
    return reasons


def _extract_poi_id_from_entry(entry: Any, ctx: TravelToolContext, default_type: str | None = None) -> str | None:
    if isinstance(entry, dict):
        pid = entry.get("poi_id") or entry.get("poiId") or entry.get("id")
        poi_type = entry.get("type") or entry.get("poi_type") or entry.get("poiType") or default_type
        if pid:
            return _resolve_poi_id(pid, ctx, poi_type=poi_type)
        if "poi" in entry:
            poi = entry.get("poi")
            if isinstance(poi, dict):
                inner_pid = poi.get("poi_id") or poi.get("poiId") or poi.get("id")
                if inner_pid:
                    return _resolve_poi_id(inner_pid, ctx, poi_type=poi_type)
                name = poi.get("name")
                if name:
                    return _resolve_poi_id(name, ctx, poi_type=poi_type)
            elif isinstance(poi, str):
                return _resolve_poi_id(poi, ctx, poi_type=poi_type)
        name = entry.get("name") or entry.get("poi_name") or entry.get("poiName")
        if name:
            return _resolve_poi_id(name, ctx, poi_type=poi_type)
        return None
    if isinstance(entry, str):
        return _resolve_poi_id(entry, ctx, poi_type=default_type)
    return None


def _extract_poi_ids_from_obj(obj: Any, ctx: TravelToolContext) -> Tuple[str | None, List[str]]:
    if not isinstance(obj, dict):
        return None, []
    hotel_entry = obj.get("hotel") or {}
    hotel_id = _extract_poi_id_from_entry(hotel_entry, ctx, default_type="hotel")
    schedule = obj.get("schedule") or []
    if isinstance(schedule, dict):
        schedule = [schedule]
    schedule_ids: List[str] = []
    if isinstance(schedule, list):
        for s in schedule:
            pid = _extract_poi_id_from_entry(s, ctx)
            if pid:
                schedule_ids.append(pid)
    return hotel_id, _unique_preserve(schedule_ids)


def _normalize_shopping_output(reply_text: str, ctx: ShoppingToolContext, query: str) -> str:
    obj = _parse_json_obj(reply_text)
    if obj is None:
        return reply_text
    if isinstance(obj, list) and obj:
        if isinstance(obj[0], dict):
            obj = obj[0]
    if not isinstance(obj, dict):
        return reply_text

    product_ids = _extract_product_ids_from_obj(obj, ctx)
    reasons = _extract_product_reasons(obj, ctx)

    enriched_items: List[Dict[str, Any]] = []
    total_price = 0.0
    for pid in product_ids:
        p = ctx.product_map.get(pid)
        if not p:
            enriched_items.append({"product_id": pid, "error": "not found"})
            continue
        total_price += float(p.get("price") or 0.0)
        item = {
            "product_id": pid,
            "name": p.get("name"),
            "price": p.get("price"),
        }
        reason = reasons.get(pid)
        if reason:
            item["reason"] = reason
        enriched_items.append(item)

    constraints_satisfied = obj.get("constraints_satisfied") or []
    constraints_violated = obj.get("constraints_violated") or []

    budget_range = _parse_budget_range(query)
    budget_ok = True
    if budget_range is not None:
        min_b, max_b = budget_range
        budget_ok = min_b <= total_price <= max_b
        if not budget_ok:
            constraints_violated = list(constraints_violated)
            constraints_violated.append(
                f"Budget out of range: total_price={total_price:.2f}, expected {min_b} to {max_b}"
            )

    violations_detail = _validate_constraints(query, ctx, product_ids)
    if violations_detail:
        constraints_violated = list(constraints_violated)
        constraints_violated.append("Some query constraints are not covered by selected items.")

    normalized = {
        "items": enriched_items,
        "total_price": round(total_price, 2),
        "constraints_satisfied": constraints_satisfied,
        "constraints_violated": constraints_violated,
        "budget_ok": budget_ok,
        "violations_detail": violations_detail,
    }
    return json.dumps(normalized, ensure_ascii=False)


def _extract_constraints_from_sentence(sentence: str, ctx: ShoppingToolContext) -> Dict[str, Any]:
    s = sentence.strip()
    s_l = s.lower()
    if not s:
        return {}
    constraints: Dict[str, Any] = {}

    brands = sorted({p.get("brand") for p in ctx.products if p.get("brand")}, key=len, reverse=True)
    for b in brands:
        if b and re.search(rf"\\b{re.escape(b.lower())}\\b", s_l):
            constraints["brand"] = b
            break

    colors = sorted({p.get("color") for p in ctx.products if p.get("color")}, key=len, reverse=True)
    for c in colors:
        if c and re.search(rf"\\b{re.escape(c.lower())}\\b", s_l):
            constraints["color"] = c
            break

    m = re.search(r"size\\s+([A-Za-z0-9]+)", s, re.I)
    if m:
        constraints["size"] = m.group(1)

    if "women" in s_l or "female" in s_l:
        constraints["target_demographic"] = "Women"
    elif "men" in s_l or "male" in s_l:
        constraints["target_demographic"] = "Men"
    elif "unisex" in s_l:
        constraints["target_demographic"] = "Unisex"
    elif "kids" in s_l:
        constraints["target_demographic"] = "Kids"
    elif "youth" in s_l:
        constraints["target_demographic"] = "Youth"

    for phrase in extract_keywords_from_query(s):
        if phrase:
            constraints["name_contains"] = phrase
            break

    m = re.search(r"monthly sales (?:over|greater than)\\s*(\\d+)", s_l)
    if m:
        constraints["min_sales_monthly"] = int(m.group(1))

    m = re.search(r"total sales (?:over|greater than)\\s*(\\d+)", s_l)
    if m:
        constraints["min_sales_total"] = int(m.group(1))

    m = re.search(r"total reviews (?:over|greater than)\\s*(\\d+)", s_l)
    if m:
        constraints["min_total_reviews"] = int(m.group(1))

    m = re.search(r"average (?:rating|score) (?:above|greater than)\\s*(\\d+(?:\\.\\d+)?)", s_l)
    if m:
        constraints["min_rating_avg"] = float(m.group(1))

    m = re.search(r"fewer than\\s*(\\d+)\\s*one-?star", s_l)
    if m:
        constraints["max_1_star"] = int(m.group(1)) - 1
    m = re.search(r"fewer than\\s*(\\d+)\\s*two-?star", s_l)
    if m:
        constraints["max_2_star"] = int(m.group(1)) - 1
    m = re.search(r"fewer than\\s*(\\d+)\\s*three-?star", s_l)
    if m:
        constraints["max_3_star"] = int(m.group(1)) - 1
    m = re.search(r"(?:over|greater than|more than)\\s*(\\d+)\\s*five-?star", s_l)
    if m:
        constraints["min_5_star"] = int(m.group(1))
    m = re.search(r"(?:over|greater than|more than)\\s*(\\d+)\\s*four-?star", s_l)
    if m:
        constraints["min_4_star"] = int(m.group(1))

    m = re.search(r"stock quantity (?:over|greater than)\\s*(\\d+)", s_l)
    if m:
        constraints["min_stock"] = int(m.group(1))

    m = re.search(r"transport time (?:under|less than)\\s*(\\d+)", s_l)
    if m:
        constraints["transport_time_max"] = int(m.group(1)) - 1

    return constraints


def _item_matches_constraints(p: Dict[str, Any], constraints: Dict[str, Any], ctx: ShoppingToolContext) -> bool:
    brand = constraints.get("brand")
    color = constraints.get("color")
    size = constraints.get("size")
    target_demo = constraints.get("target_demographic")
    name_contains = constraints.get("name_contains")
    min_sales_monthly = constraints.get("min_sales_monthly")
    min_sales_total = constraints.get("min_sales_total")
    min_total_reviews = constraints.get("min_total_reviews")
    min_rating_avg = constraints.get("min_rating_avg")
    max_1_star = constraints.get("max_1_star")
    max_2_star = constraints.get("max_2_star")
    max_3_star = constraints.get("max_3_star")
    min_4_star = constraints.get("min_4_star")
    min_5_star = constraints.get("min_5_star")
    min_stock = constraints.get("min_stock")
    transport_time_max = constraints.get("transport_time_max")

    if brand and _norm_text(p.get("brand")) != _norm_text(brand):
        return False
    if color and _norm_text(p.get("color")) != _norm_text(color):
        return False
    if size and str(p.get("size")).strip() != str(size).strip():
        return False
    if target_demo and _norm_demo(p.get("target_demographic")) != _norm_demo(target_demo):
        return False
    if name_contains and _norm_text(name_contains) not in _norm_text(p.get("name")):
        return False

    sales = p.get("sales_volume") or {}
    rating = p.get("rating") or {}
    dist = rating.get("distribution") or {}
    if min_sales_monthly is not None and (sales.get("monthly") or 0) < min_sales_monthly:
        return False
    if min_sales_total is not None and (sales.get("total") or 0) < min_sales_total:
        return False
    if min_total_reviews is not None and (rating.get("total_reviews") or 0) < min_total_reviews:
        return False
    if min_rating_avg is not None and (rating.get("average_score") or 0.0) < min_rating_avg:
        return False
    if max_1_star is not None and (dist.get("1_star") or 0) > max_1_star:
        return False
    if max_2_star is not None and (dist.get("2_star") or 0) > max_2_star:
        return False
    if max_3_star is not None and (dist.get("3_star") or 0) > max_3_star:
        return False
    if min_4_star is not None and (dist.get("4_star") or 0) < min_4_star:
        return False
    if min_5_star is not None and (dist.get("5_star") or 0) < min_5_star:
        return False
    if min_stock is not None and (p.get("stock_quantity") or 0) < min_stock:
        return False
    if transport_time_max is not None:
        est = estimate_transport_time((p.get("shipping_info") or {}).get("origin"), ctx.user_province)
        if est is None or est > transport_time_max:
            return False
    return True


def _validate_constraints(query: str, ctx: ShoppingToolContext, pred_ids: List[str]) -> List[Dict[str, Any]]:
    sentences = [s.strip() for s in re.split(r"[\\n\\.]+", query) if s.strip()]
    violations: List[Dict[str, Any]] = []
    products = [ctx.product_map.get(pid) for pid in pred_ids if pid in ctx.product_map]
    for sent in sentences:
        cons = _extract_constraints_from_sentence(sent, ctx)
        if not cons:
            continue
        matched = False
        for p in products:
            if not p:
                continue
            # Use same matching logic by reusing search on single item constraints.
            if _item_matches_constraints(p, cons, ctx):
                matched = True
                break
        if not matched:
            violations.append({"sentence": sent, "constraints": cons})
    return violations


def _split_query_clauses(query: str) -> List[str]:
    if not query:
        return []
    text = " ".join(query.split())
    parts = re.split(r"(?i)\\b(?:first|next|additionally|finally|also|lastly|for layering)\\b[:,]?\\s*", text)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        subparts = re.split(r"\\.\\s+", p)
        for s in subparts:
            s = s.strip()
            if s:
                out.append(s)
    return out


def _auto_select_products(query: str, ctx: ShoppingToolContext) -> List[str]:
    clauses = _split_query_clauses(query)
    budget_range = _parse_budget_range(query)
    budget_limit = _parse_budget_limit(query)
    budget_cap = None
    if budget_range is not None:
        budget_cap = budget_range[1]
    elif budget_limit is not None:
        budget_cap = budget_limit
    per_item_cap = None
    if budget_cap is not None:
        per_item_cap = budget_cap / max(len(clauses), 1)
    selected: List[str] = []
    for clause in clauses:
        cons = _extract_constraints_from_sentence(clause, ctx)
        if not cons:
            continue
        cons["top_k"] = 10
        cons["sort_by"] = "rating_desc"
        if per_item_cap is not None and cons.get("price_max") is None:
            cons["price_max"] = per_item_cap
        result = _tool_search_products(cons, ctx)
        items = result.get("items", []) if isinstance(result, dict) else result
        if not items:
            continue
        best = max(
            items,
            key=lambda x: (
                x.get("rating_average") or 0.0,
                x.get("sales_volume_total") or 0,
                -(x.get("price") or 0.0),
            ),
        )
        pid = best.get("product_id")
        if pid and pid not in selected:
            selected.append(pid)
    if not selected:
        top_items = sorted(
            ctx.products,
            key=lambda p: (
                (p.get("sales_volume") or {}).get("total") or 0,
                (p.get("rating") or {}).get("average_score") or 0.0,
            ),
            reverse=True,
        )[:3]
        selected = [p.get("product_id") for p in top_items if p.get("product_id")]
    return selected


def _normalize_travel_output(reply_text: str, ctx: TravelToolContext, query: str) -> str:
    obj = _parse_json_obj(reply_text)
    if obj is None or not isinstance(obj, dict):
        return reply_text
    # If model still outputs tool_calls, keep as-is.
    if "tool_calls" in obj:
        return reply_text

    hotel = obj.get("hotel") or {}
    schedule = obj.get("schedule") or []

    def enrich_poi(pid: str) -> Dict[str, Any]:
        poi = ctx.poi_map.get(pid)
        if not poi:
            return {"poi_id": pid, "error": "not found"}
        return {"poi_id": pid, "name": poi.get("name"), "type": poi.get("type")}

    hotel_pid = _extract_poi_id_from_entry(hotel, ctx, default_type="hotel")
    hotel_enriched = enrich_poi(hotel_pid) if hotel_pid else {"error": "missing hotel"}

    schedule_enriched: List[Dict[str, Any]] = []
    total_cost = 0.0
    schedule_ids: List[str] = []
    if isinstance(schedule, dict):
        schedule = [schedule]
    for s in schedule if isinstance(schedule, list) else []:
        if not isinstance(s, dict):
            continue
        pid = _extract_poi_id_from_entry(s, ctx)
        if pid:
            schedule_ids.append(pid)
        cost = _coerce_float(s.get("cost"))
        if cost is None and pid:
            poi = ctx.poi_map.get(pid) or {}
            poi_type = poi.get("type")
            if poi_type == "attraction":
                cost = _coerce_float(poi.get("ticket_price"))
            elif poi_type == "restaurant":
                cost = _coerce_float(poi.get("price_per_person"))
            elif poi_type == "hotel":
                cost = _coerce_float(poi.get("price"))
        cost = cost or 0.0
        total_cost += cost
        entry = {
            "time": s.get("time"),
            "activity": s.get("activity"),
            "poi": enrich_poi(pid) if pid else {"error": "missing poi_id"},
            "cost": cost,
        }
        schedule_enriched.append(entry)

    if hotel_pid and hotel_pid not in schedule_ids:
        hotel_poi = ctx.poi_map.get(hotel_pid) or {}
        hotel_price = _coerce_float(hotel_poi.get("price")) or 0.0
        total_cost += hotel_price

    budget_limit = _parse_budget_limit(query)
    budget_ok = True
    if budget_limit is not None and total_cost > budget_limit:
        budget_ok = False

    normalized = {
        "hotel": hotel_enriched,
        "schedule": schedule_enriched,
        "total_cost": round(total_cost, 2),
        "budget_ok": budget_ok,
    }
    return json.dumps(normalized, ensure_ascii=False)


def _has_invalid_product_ids(reply_text: str, ctx: ShoppingToolContext) -> bool:
    obj = _parse_json_obj(reply_text)
    if obj is None:
        return True
    if isinstance(obj, list) and obj:
        obj = obj[0]
    if not isinstance(obj, dict):
        return True
    product_ids = _extract_product_ids_from_obj(obj, ctx)
    if not product_ids:
        return True
    return any(pid not in ctx.product_map for pid in product_ids)


def _has_invalid_poi_ids(reply_text: str, ctx: TravelToolContext) -> bool:
    obj = _parse_json_obj(reply_text)
    if obj is None or not isinstance(obj, dict):
        return True
    if "tool_calls" in obj:
        return True
    hotel_id, schedule_ids = _extract_poi_ids_from_obj(obj, ctx)
    if not hotel_id or hotel_id not in ctx.poi_map:
        return True
    if not schedule_ids:
        return True
    return any(pid not in ctx.poi_map for pid in schedule_ids)


def run_with_tools(
    messages: List[Dict[str, str]],
    tool_ctx: Any,
    model: str,
    max_rounds: int,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    presence_penalty: float | None,
    frequency_penalty: float | None,
    seed: int | None,
    timeout: int,
    retries: int,
    backoff: float,
    require_tools: bool,
) -> Tuple[str, List[Dict[str, str]]]:
    tool_registry = {
        "search_products": _tool_search_products,
        "get_product": _tool_get_product,
        "search_pois": _tool_search_pois,
        "get_poi": _tool_get_poi,
        "get_distance": _tool_get_distance,
        "list_poi_candidates": _tool_list_poi_candidates,
    }
    seen_calls: set[str] = set()
    tool_cache: Dict[str, Any] = {}
    last_reply = ""
    tools_used = False

    for _ in range(max_rounds):
        reply = call_llm(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            timeout=timeout,
            retries=retries,
            backoff=backoff,
        )
        last_reply = reply
        obj = _parse_json_obj(reply)
        tool_calls = _parse_tool_calls(obj) if obj is not None else []
        if not tool_calls:
            if require_tools and not tools_used:
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": "You must call tools to fetch data. Output a tool call JSON.",
                })
                continue
            return reply, messages

        results: List[Dict[str, Any]] = []
        repeated_detected = False
        tools_used = True
        for call in tool_calls:
            tool = call.get("tool")
            args = call.get("args") or {}
            if tool not in tool_registry:
                results.append({"tool": tool, "error": "unknown tool"})
                continue
            sig = json.dumps({"tool": tool, "args": args}, ensure_ascii=True, sort_keys=True)
            if sig in seen_calls:
                cached = tool_cache.get(sig)
                results.append({"tool": tool, "result": cached, "cached": True})
                repeated_detected = True
                continue
            seen_calls.add(sig)
            try:
                result = tool_registry[tool](args, tool_ctx)
                tool_cache[sig] = result
                results.append({"tool": tool, "result": result})
            except Exception as e:  # noqa: BLE001
                results.append({"tool": tool, "error": str(e)})

        messages.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=True)})
        messages.append(_tool_result_message(results))
        if repeated_detected:
            messages.append({
                "role": "user",
                "content": "Repeated tool call detected. Output FINAL JSON only, without any tool calls.",
            })

    return last_reply, messages


def build_shopping_messages(case_dir: Path, max_products: int) -> List[Dict[str, str]]:
    validation = read_json(case_dir / "validation_cases.json")
    query = validation["query"]
    products = read_jsonl(case_dir / "products.jsonl")
    user_info = read_json(case_dir / "user_info.json")
    cart = read_json(case_dir / "cart.json")

    filtered = filter_products_for_prompt(products, query)
    if max_products > 0 and len(filtered) > max_products:
        def sort_key(p: Dict[str, Any]) -> Tuple[int, float]:
            sales_total = (p.get("sales_volume") or {}).get("total") or 0
            rating_avg = (p.get("rating") or {}).get("average_score") or 0.0
            return (sales_total, rating_avg)
        filtered = sorted(filtered, key=sort_key, reverse=True)[:max_products]

    user_province = (user_info.get("shipping_addresses") or {}).get("province")
    product_summaries = [
        summarize_product(p, estimate_transport_time((p.get("shipping_info") or {}).get("origin"), user_province))
        for p in filtered
    ]

    system = (
        "You are a shopping planner. Select products that satisfy the user's constraints and budget. "
        "Use only the provided catalog. Return JSON only."
    )
    user = {
        "task": "shopping_planning",
        "query": query,
        "user_profile": {
            "gender": (user_info.get("demographics") or {}).get("gender"),
            "age": (user_info.get("demographics") or {}).get("age"),
            "standard_sizes": (user_info.get("body_profile") or {}).get("standard_sizes"),
            "shipping_province": user_province,
        },
        "cart": {
            "items": cart.get("items"),
            "summary": cart.get("summary"),
        },
        "catalog": product_summaries,
        "output_schema": {
            "items": [{"product_id": "string", "name": "string", "reason": "string"}],
            "total_price": "number",
            "constraints_satisfied": ["string"],
            "constraints_violated": ["string"],
        },
        "notes": (
            "Use transport_time_est_days as a proxy if transport time is required. "
            "If you cannot fully verify a constraint, list it in constraints_violated."
        ),
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=True)},
    ]


def build_shopping_tool_messages(case_dir: Path) -> List[Dict[str, str]]:
    validation = read_json(case_dir / "validation_cases.json")
    query = validation["query"]
    user_info = read_json(case_dir / "user_info.json")
    cart = read_json(case_dir / "cart.json")

    system = (
        "You are a shopping planner. You MUST use tools to fetch product data; do not invent products. "
        "Tool call format (JSON only): "
        "{\"tool\": \"search_products\", \"args\": {...}} or "
        "{\"tool_calls\": [{\"tool\": \"search_products\", \"args\": {...}}]} . "
        "When you are done, output FINAL JSON only, without a tool key. "
        "Do NOT output product names; only output product_id values. "
        "Final output schema: "
        "{\"items\": [{\"product_id\": \"string\", \"reason\": \"string\"}], "
        "\"total_price\": number, \"constraints_satisfied\": [string], \"constraints_violated\": [string]}."
    )
    user = {
        "task": "shopping_planning",
        "query": query,
        "user_profile": {
            "gender": (user_info.get("demographics") or {}).get("gender"),
            "age": (user_info.get("demographics") or {}).get("age"),
            "standard_sizes": (user_info.get("body_profile") or {}).get("standard_sizes"),
            "shipping_province": (user_info.get("shipping_addresses") or {}).get("province"),
        },
        "cart": {
            "items": cart.get("items"),
            "summary": cart.get("summary"),
        },
        "tools": {
            "search_products": {
                "args": [
                    "brand", "color", "size", "target_demographic", "name_contains",
                    "min_sales_monthly", "min_sales_total", "min_total_reviews",
                    "min_rating_avg", "min_4_star", "min_5_star",
                    "max_1_star", "max_2_star", "max_3_star",
                    "min_stock", "price_min", "price_max", "transport_time_max",
                    "top_k", "sort_by"
                ],
                "sort_by": ["sales_total_desc", "rating_desc", "reviews_desc", "price_asc", "price_desc"],
            },
            "get_product": {
                "args": ["product_id"]
            },
        },
        "notes": "If a constraint can't be verified, list it in constraints_violated.",
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=True)},
    ]


def pick_top(rows: List[Dict[str, str]], key: str, n: int) -> List[Dict[str, str]]:
    def parse_float(v: str) -> float:
        try:
            return float(v)
        except Exception:
            return 0.0
    return sorted(rows, key=lambda r: parse_float(r.get(key, "")), reverse=True)[:n]


def coord_str(row: Dict[str, str]) -> str:
    return f"{row.get('latitude')},{row.get('longitude')}"


def build_distance_lookup(distance_rows: List[Dict[str, str]]) -> Dict[Tuple[str, str], Dict[str, str]]:
    lookup: Dict[Tuple[str, str], Dict[str, str]] = {}
    for r in distance_rows:
        origin = r.get("origin", "").strip("\"")
        dest = r.get("destination", "").strip("\"")
        if origin and dest:
            lookup[(origin, dest)] = r
    return lookup


def build_travel_messages(travel_dir: Path, travel_query: str | None) -> List[Dict[str, str]]:
    attractions = read_csv_rows(travel_dir / "attractions" / "attractions.csv")
    hotels = read_csv_rows(travel_dir / "hotels" / "hotels.csv")
    restaurants = read_csv_rows(travel_dir / "restaurants" / "restaurants.csv")
    distance_rows = read_csv_rows(travel_dir / "transportation" / "distance_matrix.csv")
    distance_lookup = build_distance_lookup(distance_rows)

    top_attractions = pick_top(attractions, "rating", 5)
    top_hotels = pick_top(hotels, "score", 3)
    top_restaurants = pick_top(restaurants, "rating", 6)

    poi_list: List[Dict[str, Any]] = []
    poi_id = 1
    for row in top_attractions:
        poi_list.append({
            "poi_id": f"A{poi_id}",
            "name": row.get("attraction_name"),
            "type": "attraction",
            "rating": row.get("rating"),
            "open": row.get("opening_time"),
            "close": row.get("closing_time"),
            "min_hours": row.get("min_visit_hours"),
            "max_hours": row.get("max_visit_hours"),
            "ticket_price": row.get("ticket_price"),
            "coord": coord_str(row),
        })
        poi_id += 1

    for row in top_hotels:
        poi_list.append({
            "poi_id": f"H{poi_id}",
            "name": row.get("name"),
            "type": "hotel",
            "rating": row.get("score"),
            "price": row.get("price"),
            "coord": coord_str(row),
        })
        poi_id += 1

    for row in top_restaurants:
        poi_list.append({
            "poi_id": f"R{poi_id}",
            "name": row.get("restaurant_name"),
            "type": "restaurant",
            "rating": row.get("rating"),
            "open": row.get("opening_time"),
            "close": row.get("closing_time"),
            "price_per_person": row.get("price_per_person"),
            "coord": coord_str(row),
        })
        poi_id += 1

    coords = {p["poi_id"]: p["coord"] for p in poi_list}
    distance_table: List[Dict[str, Any]] = []
    ids = list(coords.keys())
    for i in range(len(ids)):
        for j in range(len(ids)):
            if i == j:
                continue
            origin = coords[ids[i]]
            dest = coords[ids[j]]
            row = distance_lookup.get((origin, dest))
            if not row:
                continue
            distance_table.append({
                "from": ids[i],
                "to": ids[j],
                "duration_minutes": row.get("duration_minutes"),
                "cost": row.get("cost"),
            })

    city = (top_attractions[0].get("city") if top_attractions else "Unknown")
    default_query = (
        "Plan a 1-day trip. Requirements: choose 1 hotel, 2 attractions, and 2 restaurants "
        "from the candidate POIs. Respect opening hours. Use the distance table for travel time "
        "and cost. Budget limit is 600 (sum of tickets + meals + transport + hotel). "
        "Return JSON only with schedule and total_cost."
    )
    system = (
        "You are a travel planner. Use only the provided POIs and distance table. "
        "Return JSON only."
    )
    user = {
        "task": "travel_planning",
        "city": city,
        "query": travel_query or default_query,
        "candidate_pois": poi_list,
        "distance_table": distance_table,
        "output_schema": {
            "hotel": {"poi_id": "string", "name": "string"},
            "schedule": [
                {
                    "time": "HH:MM",
                    "activity": "string",
                    "poi_id": "string",
                    "cost": "number",
                }
            ],
            "total_cost": "number",
        },
    }

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=True)},
    ]


def build_travel_tool_messages(travel_dir: Path, travel_query: str | None) -> List[Dict[str, str]]:
    attractions = read_csv_rows(travel_dir / "attractions" / "attractions.csv")
    city = (attractions[0].get("city") if attractions else "Unknown")
    default_query = (
        "Plan a 1-day trip. Requirements: choose 1 hotel, 2 attractions, and 2 restaurants. "
        "Respect opening hours and budget 600 (tickets + meals + transport + hotel). "
        "Use get_distance for travel time/cost. Return JSON only."
    )
    system = (
        "You are a travel planner. You MUST use tools to fetch POIs and distances; do not invent POIs. "
        "First call list_poi_candidates to get allowed poi_id values, then select only from those IDs. "
        "Tool call format (JSON only): "
        "{\"tool\": \"list_poi_candidates\", \"args\": {...}} or "
        "{\"tool_calls\": [{\"tool\": \"search_pois\", \"args\": {...}}]} . "
        "When you are done, output FINAL JSON only, without a tool key. "
        "Do NOT output POI names; only output poi_id values. "
        "Final output schema: "
        "{\"hotel\": {\"poi_id\": \"string\"}, "
        "\"schedule\": [{\"time\": \"HH:MM\", \"activity\": \"string\", \"poi_id\": \"string\", \"cost\": number}], "
        "\"total_cost\": number}."
    )
    user = {
        "task": "travel_planning",
        "city": city,
        "query": travel_query or default_query,
        "tools": {
            "list_poi_candidates": {"args": ["hotel_k", "attraction_k", "restaurant_k"]},
            "search_pois": {
                "args": ["type", "city", "name_contains", "rating_min", "price_max", "limit"],
            },
            "get_poi": {"args": ["poi_id"]},
            "get_distance": {"args": ["from_poi_id", "to_poi_id"]},
        },
        "notes": "Only use poi_id values returned by tools.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=True)},
    ]


def write_output(
    out_dir: Path,
    name: str,
    content: str,
    messages: List[Dict[str, str]],
    raw_content: str | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{name}_response_raw.txt"
    raw_text = raw_content if raw_content is not None else content
    raw_path.write_text(raw_text, encoding="utf-8")
    parsed = _parse_json_obj(content) or _parse_json_obj(raw_text)
    if parsed is not None:
        pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
        (out_dir / f"{name}_response.txt").write_text(pretty, encoding="utf-8")
        (out_dir / f"{name}_response.json").write_text(pretty, encoding="utf-8")
    else:
        (out_dir / f"{name}_response.txt").write_text(raw_text, encoding="utf-8")
    (out_dir / f"{name}_messages.json").write_text(
        json.dumps(messages, ensure_ascii=True, indent=2), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one shopping and one travel task with a remote LLM.")
    parser.add_argument("--shopping-case", default="database_level2/case_1", help="Path to shopping case directory")
    parser.add_argument("--travel-id", default="database_zh/id_0", help="Path to travel dataset id directory")
    parser.add_argument("--travel-query", default=None, help="Override travel query text")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", ""), help="LLM model name")
    parser.add_argument("--max-products", type=int, default=200, help="Max products to include in the prompt")
    parser.add_argument("--use-tools", action="store_true", help="Use tool-calling loop instead of full catalog")
    parser.add_argument("--max-tool-rounds", type=int, default=8, help="Max tool-call rounds per task")
    parser.add_argument("--max-tokens", type=int, default=1800, help="Max tokens per response")
    parser.add_argument("--temperature", type=float, default=0.3, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling")
    parser.add_argument("--presence-penalty", type=float, default=None, help="Presence penalty")
    parser.add_argument("--frequency-penalty", type=float, default=None, help="Frequency penalty")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output-dir", default="outputs", help="Directory to write outputs")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP timeout seconds")
    parser.add_argument("--retries", type=int, default=3, help="Retries for 429/5xx or network errors")
    parser.add_argument("--backoff", type=float, default=2.0, help="Exponential backoff base")
    parser.add_argument("--final-retries", type=int, default=3, help="Retries when final output is invalid")
    parser.add_argument("--auto-repair", action="store_true", help="Auto-repair invalid outputs with deterministic fallback")
    parser.add_argument("--dry-run", action="store_true", help="Only print prompts, do not call API")
    args = parser.parse_args()

    shopping_case = Path(args.shopping_case)
    travel_dir = Path(args.travel_id)
    out_dir = Path(args.output_dir)

    if args.use_tools:
        shopping_messages = build_shopping_tool_messages(shopping_case)
        travel_messages = build_travel_tool_messages(travel_dir, args.travel_query)
    else:
        shopping_messages = build_shopping_messages(shopping_case, args.max_products)
        travel_messages = build_travel_messages(travel_dir, args.travel_query)

    if args.dry_run:
        print("=== Shopping messages ===")
        print(json.dumps(shopping_messages, ensure_ascii=True, indent=2))
        print("\n=== Travel messages ===")
        print(json.dumps(travel_messages, ensure_ascii=True, indent=2))
        return 0

    if args.use_tools:
        shopping_ctx = ShoppingToolContext(shopping_case)
        travel_ctx = TravelToolContext(travel_dir)
        shopping_reply, shopping_messages = run_with_tools(
            shopping_messages,
            shopping_ctx,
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
        travel_reply, travel_messages = run_with_tools(
            travel_messages,
            travel_ctx,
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
        shopping_raw_reply = shopping_reply
        travel_raw_reply = travel_reply
        for _ in range(args.final_retries):
            if not _has_invalid_product_ids(shopping_reply, shopping_ctx):
                break
            shopping_messages.append({"role": "assistant", "content": shopping_reply})
            shopping_messages.append({
                "role": "user",
                "content": "Invalid product_id detected. Use tools to fetch valid product_id values and output FINAL JSON only.",
            })
            shopping_reply, shopping_messages = run_with_tools(
                shopping_messages,
                shopping_ctx,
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
            shopping_raw_reply = shopping_reply
        for _ in range(args.final_retries):
            if not _has_invalid_poi_ids(travel_reply, travel_ctx):
                break
            travel_messages.append({"role": "assistant", "content": travel_reply})
            travel_messages.append({
                "role": "user",
                "content": "Invalid poi_id detected or tool_calls returned. Use tools to fetch valid poi_id values and output FINAL JSON only.",
            })
            travel_reply, travel_messages = run_with_tools(
                travel_messages,
                travel_ctx,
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
            travel_raw_reply = travel_reply
        shopping_payload = _extract_user_payload(shopping_messages)
        travel_payload = _extract_user_payload(travel_messages)

        if args.auto_repair and _has_invalid_product_ids(shopping_reply, shopping_ctx):
            auto_ids = _auto_select_products(shopping_payload.get("query", ""), shopping_ctx)
            shopping_reply = json.dumps({"items": [{"product_id": pid} for pid in auto_ids]}, ensure_ascii=True)
        if args.auto_repair and _has_invalid_poi_ids(travel_reply, travel_ctx):
            # Build a simple fallback plan from candidate list
            candidates = _tool_list_poi_candidates({}, travel_ctx)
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
            travel_reply = json.dumps({"hotel": {"poi_id": hotel_id}, "schedule": schedule, "total_cost": 0}, ensure_ascii=True)

        shopping_reply = _normalize_shopping_output(shopping_reply, shopping_ctx, shopping_payload.get("query", ""))
        travel_reply = _normalize_travel_output(travel_reply, travel_ctx, travel_payload.get("query", ""))
    else:
        shopping_reply = call_llm(
            shopping_messages,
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
        travel_reply = call_llm(
            travel_messages,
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
        shopping_raw_reply = shopping_reply
        travel_raw_reply = travel_reply

    write_output(out_dir, "shopping", shopping_reply, shopping_messages, raw_content=shopping_raw_reply)
    write_output(out_dir, "travel", travel_reply, travel_messages, raw_content=travel_raw_reply)

    print("Done. Outputs written to:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
