#!/usr/bin/env python3

"""Azure OpenAI runtime probe for input and output token limits.

How to use:
1. Edit the configuration block below:
   - Set AZURE_OPENAI_ENDPOINT to your Azure OpenAI base URL or full Responses URL.
   - Set AZURE_OPENAI_API_VERSION only if your deployment requires it.
   - Set DEPLOYMENTS to the deployment names you want to probe.
2. Export your API key:
   export AZURE_OPENAI_API_KEY="YOUR_KEY"
3. Run the probe with Pixi:
    pixi run probe
4. Review stdout and the saved JSON file:
   common/azure_runtime_probe_results_<timestamp>.json

Notes:
- The API key is read only from AZURE_OPENAI_API_KEY.
- The endpoint can be either the base URL or the full `/openai/v1/responses` URL.
- A 429 or quota failure is not a context-limit result.
- Large probes can be slow and expensive.
- Output probes only test request acceptance for `max_output_tokens`, not actual generated length.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
import tiktoken

# Configuration: edit these values before running the probe.
# This can be either the base endpoint or the full `/openai/v1/responses` URL.
# format example: https://YOUR-RESOURCE.services.ai.azure.com or https://YOUR-RESOURCE.services.ai.azure.com/openai/v1/responses
AZURE_OPENAI_ENDPOINT = "YOURENDPOINT.azure.com"
AZURE_OPENAI_API_VERSION = None
DEPLOYMENTS = [
    "gpt-5.4",
    # "gpt-5.4-pro",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
]

INPUT_PROBE_POINTS = [
    190_000,
    210_000,
    270_000,
    280_000,
    399_000,
    401_000,
    920_000,
    923_000,
]
OUTPUT_PROBE_POINTS = [100_000, 100_001, 128_000, 128_001]

OUTPUT_TEST_INPUT_TOKENS = 1_000
REQUEST_TIMEOUT_SECONDS = 180
PAUSE_BETWEEN_REQUESTS_SECONDS = 5
RESULTS_DIR = Path("common")
API_KEY_ENV_VAR = "AZURE_OPENAI_API_KEY"
STOP_AFTER_INPUT_LIMIT_REJECTION = True
STOP_AFTER_OUTPUT_LIMIT_REJECTION = True
RUN_OUTPUT_PROBES = False

ENCODING = tiktoken.get_encoding("o200k_base")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_api_key() -> str:
    api_key = os.getenv(API_KEY_ENV_VAR)
    if api_key:
        return api_key

    raise SystemExit(
        f"Missing required environment variable {API_KEY_ENV_VAR}. "
        f"Set it before running `pixi run probe`."
    )


def normalize_endpoint(raw_endpoint: str) -> str:
    parsed = urlsplit(raw_endpoint.strip())
    if not parsed.scheme or not parsed.netloc:
        raise SystemExit("AZURE_OPENAI_ENDPOINT must be a full URL, including scheme and host.")

    path = parsed.path.rstrip("/")
    responses_suffix = "/openai/v1/responses"
    if path.endswith(responses_suffix):
        path = path[: -len(responses_suffix)]

    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def build_results_path() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base_name = f"azure_runtime_probe_results_{timestamp}"
    candidate = RESULTS_DIR / f"{base_name}.json"

    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = RESULTS_DIR / f"{base_name}_{suffix}.json"

    return candidate


def build_payload_text(target_tokens: int) -> tuple[str, int]:
    text = " a" * max(1, target_tokens)
    actual_tokens = len(ENCODING.encode(text))
    return text, actual_tokens


def build_request_body(deployment: str, input_tokens: int, max_output_tokens: int) -> tuple[dict, int, int]:
    prefix = "Return exactly OK.\n\n"
    prefix_tokens = len(ENCODING.encode(prefix))

    # Leave a small token cushion for server-side wrapping and request overhead.
    payload_tokens = max(1, input_tokens - prefix_tokens - 64)
    payload_text, local_payload_tokens = build_payload_text(payload_tokens)

    body = {
        "model": deployment,
        "input": prefix + payload_text,
        "max_output_tokens": max_output_tokens,
        "reasoning": {"effort": "low"},
    }
    local_input_tokens = len(ENCODING.encode(body["input"]))
    return body, local_payload_tokens, local_input_tokens


def classify_result(status_code: int, response_json: dict | list | str) -> str:
    if 200 <= status_code < 300:
        return "accepted"

    error = response_json.get("error", response_json) if isinstance(response_json, dict) else response_json
    code = ""
    error_type = ""
    param = ""
    message = ""
    if isinstance(error, dict):
        code = str(error.get("code", "")).lower()
        error_type = str(error.get("type", "")).lower()
        param = str(error.get("param", "")).lower()
        message = str(error.get("message", "")).lower()
    else:
        message = str(error).lower()

    if "quota" in code or "rate" in code or "429" in code:
        return "quota_or_rate_limit"
    if "quota" in message or "rate limit" in message or status_code == 429:
        return "quota_or_rate_limit"
    if code == "context_length_exceeded":
        return "rejected_likely_limit"
    if error_type == "invalid_request_error" and param in {"input", "max_output_tokens"}:
        if any(text in message for text in ["context window", "token", "maximum", "exceeds", "too large"]):
            return "rejected_likely_limit"
    if "context" in message or "token" in message or "maximum" in message:
        return "rejected_likely_limit"
    return "rejected_other"


def call_responses(
    session: requests.Session,
    endpoint: str,
    api_key: str,
    deployment: str,
    input_tokens: int,
    max_output_tokens: int,
) -> dict:
    body, local_payload_tokens, local_input_tokens = build_request_body(
        deployment=deployment,
        input_tokens=input_tokens,
        max_output_tokens=max_output_tokens,
    )

    params = {}
    if AZURE_OPENAI_API_VERSION:
        params["api-version"] = AZURE_OPENAI_API_VERSION

    try:
        response = session.post(
            f"{endpoint}/openai/v1/responses",
            params=params,
            headers={
                "api-key": api_key,
                "content-type": "application/json",
            },
            json=body,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.RequestException as exc:
        return {
            "timestamp": now_iso(),
            "deployment": deployment,
            "target_input_tokens": input_tokens,
            "local_payload_tokens": local_payload_tokens,
            "local_input_tokens": local_input_tokens,
            "max_output_tokens": max_output_tokens,
            "status_code": None,
            "ok": False,
            "classification": "request_exception",
            "apim_request_id": None,
            "x_ms_request_id": None,
            "response": {
                "error": {
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                }
            },
        }

    try:
        response_json = response.json()
    except ValueError:
        response_json = {"raw_text": response.text[:4000]}

    result = {
        "timestamp": now_iso(),
        "deployment": deployment,
        "target_input_tokens": input_tokens,
        "local_payload_tokens": local_payload_tokens,
        "local_input_tokens": local_input_tokens,
        "max_output_tokens": max_output_tokens,
        "status_code": response.status_code,
        "ok": response.ok,
        "classification": classify_result(response.status_code, response_json),
        "apim_request_id": response.headers.get("apim-request-id"),
        "x_ms_request_id": response.headers.get("x-ms-request-id"),
        "response": response_json,
    }
    return result


def summarize(result: dict) -> None:
    print("\n---")
    print(f"deployment: {result['deployment']}")
    print(f"target_input_tokens: {result['target_input_tokens']:,}")
    print(f"local_input_tokens: {result['local_input_tokens']:,}")
    print(f"local_payload_tokens: {result['local_payload_tokens']:,}")
    print(f"max_output_tokens: {result['max_output_tokens']:,}")
    print(f"status_code: {result['status_code']}")
    print(f"classification: {result['classification']}")
    if result.get("apim_request_id"):
        print(f"apim_request_id: {result['apim_request_id']}")
    if result.get("x_ms_request_id"):
        print(f"x_ms_request_id: {result['x_ms_request_id']}")

    response_json = result["response"]
    if result["ok"]:
        usage = response_json.get("usage", {}) if isinstance(response_json, dict) else {}
        print("usage:", usage)
        print("result: ACCEPTED")
        return

    error = response_json.get("error", response_json) if isinstance(response_json, dict) else response_json
    print("error:", error)
    print("result: REJECTED")


def should_stop_input_probes(result: dict) -> bool:
    return STOP_AFTER_INPUT_LIMIT_REJECTION and result["classification"] == "rejected_likely_limit"


def should_stop_output_probes(result: dict) -> bool:
    return STOP_AFTER_OUTPUT_LIMIT_REJECTION and result["classification"] == "rejected_likely_limit"


def save_results(results_path: Path, results: list[dict]) -> None:
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved detailed results to {results_path}")


def validate_top_level_config() -> None:
    if "YOUR-RESOURCE" in AZURE_OPENAI_ENDPOINT:
        raise SystemExit(
            "Update AZURE_OPENAI_ENDPOINT at the top of azure_runtime_probe.py before running the probe."
        )

    if not DEPLOYMENTS:
        raise SystemExit("Add at least one deployment name to DEPLOYMENTS before running the probe.")


def run_probe() -> int:
    validate_top_level_config()
    api_key = load_api_key()
    endpoint = normalize_endpoint(AZURE_OPENAI_ENDPOINT)
    results_path = build_results_path()
    results: list[dict] = []

    try:
        with requests.Session() as session:
            for deployment in DEPLOYMENTS:
                print(f"\n=== Testing deployment {deployment} ===")

                print("\nTesting input limits...")
                for input_tokens in INPUT_PROBE_POINTS:
                    result = call_responses(
                        session=session,
                        endpoint=endpoint,
                        api_key=api_key,
                        deployment=deployment,
                        input_tokens=input_tokens,
                        max_output_tokens=16,
                    )
                    results.append(result)
                    save_results(results_path, results)
                    summarize(result)
                    if should_stop_input_probes(result):
                        print("Stopping remaining input probes for this deployment after likely size-limit rejection.")
                        break
                    time.sleep(PAUSE_BETWEEN_REQUESTS_SECONDS)

                if not RUN_OUTPUT_PROBES:
                    print("\nSkipping output probes. Set RUN_OUTPUT_PROBES = True to enable them.")
                    continue

                print("\nTesting output limits...")
                for max_output_tokens in OUTPUT_PROBE_POINTS:
                    result = call_responses(
                        session=session,
                        endpoint=endpoint,
                        api_key=api_key,
                        deployment=deployment,
                        input_tokens=OUTPUT_TEST_INPUT_TOKENS,
                        max_output_tokens=max_output_tokens,
                    )
                    results.append(result)
                    save_results(results_path, results)
                    summarize(result)
                    if should_stop_output_probes(result):
                        print("Stopping remaining output probes for this deployment after likely size-limit rejection.")
                        break
                    time.sleep(PAUSE_BETWEEN_REQUESTS_SECONDS)
    finally:
        if results:
            print()
            save_results(results_path, results)

    return 0


if __name__ == "__main__":
    sys.exit(run_probe())
