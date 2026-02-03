#!/usr/bin/env python
"""
Smoke test for LLM connectivity, normal response, and task execution.

Expected env vars:
  LLM_API_BASE   e.g. https://api.example.com/v1 or https://api.example.com/v1/chat/completions
  LLM_API_KEY    your API key/token
  LLM_MODEL      model name
Optional:
  LLM_API_HEADER header name for the API key (default: Authorization)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib import error, request

import run_single_tasks


def call_llm_raw(
    messages: List[Dict[str, str]],
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 64,
    timeout: int = 60,
) -> Tuple[Dict[str, Any], str]:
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
    req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
    except error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"LLM API error: {e.code} {e.reason}\n{detail}") from e
    except error.URLError as e:
        raise RuntimeError(f"LLM API connection error: {e}") from e

    try:
        content = data["choices"][0]["message"]["content"]
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Unexpected LLM response format: {data}") from e
    return data, content or ""


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=True, indent=2), encoding="utf-8")


def run_ping(model: str, out_dir: Path, timeout: int) -> bool:
    messages = [
        {"role": "system", "content": "Reply with 'pong' only."},
        {"role": "user", "content": "ping"},
    ]
    raw, content = call_llm_raw(messages, model=model, temperature=0.0, max_tokens=4, timeout=timeout)
    write_json(out_dir / "ping_raw.json", raw)
    write_text(out_dir / "ping_response.txt", content)
    return bool(content.strip())


def run_sample(model: str, out_dir: Path, timeout: int) -> bool:
    messages = [
        {"role": "system", "content": "Return JSON only."},
        {
            "role": "user",
            "content": (
                "Return a JSON object with keys: ok (boolean), model (string), answer (string). "
                "Set ok=true and answer='sample'."
            ),
        },
    ]
    raw, content = call_llm_raw(messages, model=model, temperature=0.0, max_tokens=64, timeout=timeout)
    write_json(out_dir / "sample_raw.json", raw)
    write_text(out_dir / "sample_response.txt", content)
    try:
        parsed = json.loads(content)
        write_json(out_dir / "sample_parsed.json", parsed)
        return True
    except Exception:
        return False


def run_tasks(
    model: str,
    out_dir: Path,
    timeout: int,
    shopping_case: Path,
    travel_id: Path,
    travel_query: str | None,
    max_products: int,
) -> Tuple[bool, bool]:
    shopping_messages = run_single_tasks.build_shopping_messages(shopping_case, max_products)
    travel_messages = run_single_tasks.build_travel_messages(travel_id, travel_query)

    s_raw, s_content = call_llm_raw(
        shopping_messages, model=model, temperature=0.2, max_tokens=1200, timeout=timeout
    )
    t_raw, t_content = call_llm_raw(
        travel_messages, model=model, temperature=0.2, max_tokens=1200, timeout=timeout
    )

    write_json(out_dir / "shopping_raw.json", s_raw)
    write_text(out_dir / "shopping_response.txt", s_content)
    write_json(out_dir / "shopping_messages.json", shopping_messages)

    write_json(out_dir / "travel_raw.json", t_raw)
    write_text(out_dir / "travel_response.txt", t_content)
    write_json(out_dir / "travel_messages.json", travel_messages)

    return bool(s_content.strip()), bool(t_content.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM connectivity and task smoke tests.")
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", ""), help="LLM model name")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP timeout seconds")
    parser.add_argument("--output-dir", default="outputs_smoketest", help="Directory to write outputs")
    parser.add_argument("--shopping-case", default="database_level2/case_1", help="Shopping case directory")
    parser.add_argument("--travel-id", default="database_zh/id_0", help="Travel dataset id directory")
    parser.add_argument("--travel-query", default=None, help="Override travel query text")
    parser.add_argument("--max-products", type=int, default=50, help="Max products included in shopping prompt")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: ping")
    ping_ok = run_ping(args.model, out_dir, args.timeout)
    print("  ping_ok:", ping_ok)

    print("Step 2: sample JSON response")
    sample_ok = run_sample(args.model, out_dir, args.timeout)
    print("  sample_ok:", sample_ok)

    print("Step 3: tasks")
    shop_ok, travel_ok = run_tasks(
        args.model,
        out_dir,
        args.timeout,
        Path(args.shopping_case),
        Path(args.travel_id),
        args.travel_query,
        args.max_products,
    )
    print("  shopping_ok:", shop_ok)
    print("  travel_ok:", travel_ok)

    if not ping_ok or not sample_ok or not shop_ok or not travel_ok:
        print("Some steps failed. See outputs in:", out_dir)
        return 2

    print("All steps passed. Outputs in:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
