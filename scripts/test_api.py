"""Lightweight connectivity check for the external GPT-6.3 Astra API (.env).

Compliance reminder:
    External LLM API is strictly restricted to post-training AutoInterp and
    optional Steering Judge (ZERO DISTILLATION). This script only checks
    ``/v1/models`` and sends one minimal plain-text smoke-test prompt.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def normalize_v1_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url:
        raise ValueError("OPENAI_BASE_URL is empty in .env")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def build_auth_headers() -> tuple[dict[str, str], dict[str, bool]]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    actor_header_raw = os.getenv("ASTRA_ACTOR_AUTH_HEADER", "").strip()

    if not api_key:
        raise ValueError("OPENAI_API_KEY is empty in .env")

    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    has_actor_header = False
    if actor_header_raw:
        # Support either "x-openai-actor-authorization: <value>" or raw "<value>"
        if ":" in actor_header_raw:
            left, right = actor_header_raw.split(":", 1)
            left_clean = left.strip()
            if left_clean and " " not in left_clean and (
                left_clean.lower().startswith("x-")
                or "auth" in left_clean.lower()
            ):
                headers[left_clean] = right.strip()
                has_actor_header = True
        if not has_actor_header:
            headers["x-openai-actor-authorization"] = actor_header_raw
            has_actor_header = True

    meta = {
        "has_api_key": bool(api_key),
        "has_actor_header": has_actor_header,
    }
    return headers, meta


def extract_response_text(data: dict[str, Any]) -> str:
    """Extract plain text from either OpenAI Responses API or Chat Completions payloads."""
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()

    # Responses API structured output list
    output_items = data.get("output")
    if isinstance(output_items, list):
        parts: list[str] = []
        for item in output_items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        txt = block.get("text")
                        if isinstance(txt, str):
                            parts.append(txt)
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts).strip()

    # Fallback: Chat Completions format
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {})
        if isinstance(msg.get("content"), str):
            return msg["content"].strip()

    return ""


def main() -> int:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        print(f"[ERROR] .env not found at {env_path}")
        return 1

    load_dotenv(env_path, override=True)

    base_v1 = normalize_v1_base_url(os.getenv("OPENAI_BASE_URL", ""))
    configured_model = os.getenv("ASTRA_MODEL", "").strip()
    wire_api = os.getenv("ASTRA_WIRE_API", "responses").strip().lower()
    max_concurrency = os.getenv("ASTRA_MAX_CONCURRENCY", "50").strip()
    headers, meta = build_auth_headers()

    print("=== API Configuration Summary (secrets redacted) ===")
    print(f"Base URL (v1)      : {base_v1}")
    print(f"ASTRA_MODEL        : {configured_model or '(unset)'}")
    print(f"ASTRA_WIRE_API     : {wire_api}")
    print(f"ASTRA_MAX_CONC.    : {max_concurrency}")
    print(f"API Key loaded     : {meta['has_api_key']}")
    print(f"Actor header loaded: {meta['has_actor_header']}")

    timeout = httpx.Timeout(connect=20.0, read=60.0, write=20.0, pool=20.0)
    with httpx.Client(headers=headers, timeout=timeout) as client:
        # 1. GET /v1/models
        print("\n=== Step 1: GET /v1/models ===")
        t0 = time.time()
        models_resp = client.get(f"{base_v1}/models")
        print(f"Status: {models_resp.status_code} ({time.time() - t0:.2f}s)")
        models_resp.raise_for_status()
        models_json = models_resp.json()

        raw_list = models_json.get("data", models_json if isinstance(models_json, list) else [])
        all_ids = [
            m["id"] for m in raw_list if isinstance(m, dict) and isinstance(m.get("id"), str)
        ]
        astra_ids = [mid for mid in all_ids if "astra" in mid.lower()]
        print(f"Total models returned: {len(all_ids)}")
        print(f"Models matching 'astra' ({len(astra_ids)}):")
        for mid in astra_ids:
            marker = "  <-- configured" if mid == configured_model else ""
            print(f"  - {mid}{marker}")

        if not astra_ids:
            print("  (none matched 'astra'; sample IDs:", all_ids[:10], ")")

        # Choose target model for connectivity test
        target_model = configured_model or (astra_ids[0] if astra_ids else "")
        if not target_model:
            print("[ERROR] No target model available to test.")
            return 1
        if configured_model and astra_ids and configured_model not in all_ids:
            print(
                f"[WARN] Configured ASTRA_MODEL='{configured_model}' not in /v1/models; "
                f"testing '{astra_ids[0]}' instead."
            )
            target_model = astra_ids[0]

        # 2. Minimal plain-text request
        print(f"\n=== Step 2: Minimal Plain-Text Request ({wire_api}) ===")
        t1 = time.time()
        if wire_api == "responses":
            endpoint = f"{base_v1}/responses"
            payload: dict[str, Any] = {
                "model": target_model,
                "input": "Reply with exactly one word: PONG",
            }
        else:
            endpoint = f"{base_v1}/chat/completions"
            payload = {
                "model": target_model,
                "messages": [{"role": "user", "content": "Reply with exactly one word: PONG"}],
                "max_tokens": 16,
            }

        resp = client.post(endpoint, json=payload)
        elapsed = time.time() - t1
        print(f"Endpoint: {endpoint}")
        print(f"Model   : {target_model}")
        print(f"Status  : {resp.status_code} ({elapsed:.2f}s)")
        if resp.status_code >= 400:
            print("Error body:", resp.text[:500])
            return 1

        body = resp.json()
        reply_text = extract_response_text(body)
        usage = body.get("usage", {})
        print(f"Reply   : {reply_text!r}")
        if usage:
            print(f"Usage   : {usage}")

    print("\n[OK] Astra API connectivity verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
