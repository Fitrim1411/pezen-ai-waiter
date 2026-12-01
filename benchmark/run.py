#!/usr/bin/env python3
"""
Pipeline Evaluation Script — Pezen AI Waiter
=============================================
Evaluates STT accuracy (WER, CER), LLM quality (intent accuracy, action accuracy,
hallucination rate), and latency (RTFx, LLM latency) against a labeled test set.

Usage:
    python eval_pipeline.py                           # default: test set + localhost:8001
    python eval_pipeline.py --test-set my_tests.json  # custom test set
    python eval_pipeline.py --pipeline-url http://192.168.1.141:8001
    python eval_pipeline.py --output results.json     # save detailed results

Requirements:
    pip install requests jiwer
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Optional

import requests

# ── WER / CER computation (uses jiwer if available, fallback built-in) ────────

try:
    from jiwer import wer as compute_wer, cer as compute_cer
    HAS_JIWER = True
except ImportError:
    HAS_JIWER = False

def _edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance."""
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if ref[i-1] == hyp[j-1] else 1 + min(dp[j], dp[j-1], prev)
            prev = temp
    return dp[n]

def calc_wer(reference: str, hypothesis: str) -> float:
    if HAS_JIWER:
        return compute_wer(reference.lower(), hypothesis.lower())
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _edit_distance(ref_words, hyp_words) / len(ref_words)

def calc_cer(reference: str, hypothesis: str) -> float:
    if HAS_JIWER:
        return compute_cer(reference.lower(), hypothesis.lower())
    ref_chars = list(reference.lower().replace(" ", ""))
    hyp_chars = list(hypothesis.lower().replace(" ", ""))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return _edit_distance(ref_chars, hyp_chars) / len(ref_chars)

# ── Action comparison ─────────────────────────────────────────────────────────

def normalize_action(a: dict) -> dict:
    """Normalize action for comparison (ignore extra fields)."""
    out = {"type": a.get("type", "")}
    if "menu_id" in a and a["menu_id"]:
        out["menu_id"] = a["menu_id"]
    if "quantity" in a and a.get("type") not in ("remove", "clear_cart", "checkout"):
        out["quantity"] = a["quantity"]
    if "note" in a and a["note"] is not None:
        out["note"] = a["note"].lower().strip()
    if "new_note" in a and a["new_note"] is not None:
        out["new_note"] = a["new_note"].lower().strip()
    return out

def actions_match(expected: list, actual: list) -> dict:
    """Compare expected vs actual actions. Returns detailed match info."""
    exp_norm = [normalize_action(a) for a in expected]
    act_norm = [normalize_action(a) for a in actual]

    # Check type-level match
    exp_types = [a["type"] for a in exp_norm]
    act_types = [a["type"] for a in act_norm]
    type_match = exp_types == act_types

    # Same action; a note matches if the expected words appear in it ("sambal" ~ "tambah sambal").
    def same(e, a):
        if {k: v for k, v in e.items() if k != "note"} != {k: v for k, v in a.items() if k != "note"}:
            return False
        return ("note" in e) == ("note" in a) and e.get("note", "") in a.get("note", "")

    # Check full match (type + menu_id + quantity + note)
    full_match = len(exp_norm) == len(act_norm) and all(same(e, a) for e, a in zip(exp_norm, act_norm))

    # Check individual action matches
    matched = sum(any(same(e, a) for a in act_norm) for e in exp_norm)

    # Hallucinated menu_ids
    valid_ids = {a.get("menu_id") for a in exp_norm if "menu_id" in a}
    hallucinated = [
        a for a in act_norm
        if "menu_id" in a and a["menu_id"] and a["menu_id"] not in valid_ids
    ]

    return {
        "full_match": full_match,
        "type_match": type_match,
        "expected_count": len(exp_norm),
        "actual_count": len(act_norm),
        "matched_actions": matched,
        "hallucinated_ids": len(hallucinated),
        "expected": exp_norm,
        "actual": act_norm,
    }

# ── Intent mapping ────────────────────────────────────────────────────────────

def infer_intent(response: dict) -> str:
    """Infer intent from pipeline response (since pipeline returns actions, not intent)."""
    actions = response.get("actions", [])
    if not actions:
        reply = response.get("reply", "").lower()
        if any(w in reply for w in ["bayar", "pembayaran", "checkout"]):
            return "checkout"
        if "?" in reply or any(w in reply for w in ["mau pesan", "yang mana", "pilih"]):
            return "clarification"
        if any(w in reply for w in ["tidak tersedia", "sold out", "habis"]):
            return "question"
        return "question"  # no actions = informational or clarification

    action_types = [a.get("type", "") if isinstance(a, dict) else a for a in actions]
    if "checkout" in action_types:
        return "checkout"
    if "clear_cart" in action_types:
        return "clear"
    if any(t in action_types for t in ["add", "remove", "set_quantity", "set_note"]):
        return "order"
    return "order"

# ── Pipeline caller ───────────────────────────────────────────────────────────

def call_pipeline(url: str, test_case: dict, metadata: dict, timeout: int = 30) -> dict:
    """Send a test case to the pipeline and return response + timing."""
    payload = {
        "session_id": f"eval-{test_case['id']}",
        "restaurant_id": metadata["restaurant_id"],
        "restaurant_name": metadata["restaurant_name"],
        "table_number": metadata["table_number"],
        "input": {
            "transcript": test_case["input_transcript"],
            "has_transcript_chip": True,
        },
        "cart": test_case.get("cart_before", []),
        "catalog": metadata["catalog"],
        "history": test_case.get("history", []),
    }

    t0 = time.time()
    try:
        resp = requests.post(f"{url}/infer", json=payload, timeout=timeout)
        latency = time.time() - t0

        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}", "latency_s": latency}

        data = resp.json()
        data["latency_s"] = latency
        return data
    except requests.exceptions.Timeout:
        return {"error": "timeout", "latency_s": timeout}
    except Exception as e:
        return {"error": str(e), "latency_s": time.time() - t0}

# ── Report printer ────────────────────────────────────────────────────────────

def print_header(text: str):
    print(f"\n{'='*60}")
    print(f"  {text}")
    print(f"{'='*60}")

def print_report(results: list, test_cases: list):
    """Print a formatted evaluation report."""

    total = len(results)
    errors = sum(1 for r in results if "error" in r.get("response", {}))
    successful = total - errors

    print_header("PIPELINE EVALUATION REPORT")
    print(f"\n  Total test cases : {total}")
    print(f"  Successful       : {successful}")
    print(f"  Errors           : {errors}")

    if successful == 0:
        print("\n  No successful responses to evaluate.")
        return

    # ── STT Metrics (text input = WER/CER should be ~0 for chip taps) ────
    print_header("STT METRICS (WER / CER)")

    stt_results = [r for r in results if r.get("wer") is not None]
    if stt_results:
        avg_wer = sum(r["wer"] for r in stt_results) / len(stt_results)
        avg_cer = sum(r["cer"] for r in stt_results) / len(stt_results)
        print(f"\n  Avg WER : {avg_wer:.1%}  (lower = better, target < 15%)")
        print(f"  Avg CER : {avg_cer:.1%}  (lower = better, target < 10%)")

        # Per-case breakdown
        bad_stt = [r for r in stt_results if r["wer"] > 0.15]
        if bad_stt:
            print(f"\n  High WER cases ({len(bad_stt)}):")
            for r in bad_stt:
                print(f"    {r['test_id']}: WER={r['wer']:.0%}")
                print(f"      expected : {r['expected_transcript']}")
                print(f"      got      : {r['actual_transcript']}")
    else:
        print("\n  (transcript input only — STT not tested)")
        print("  To test STT, add audio files to test cases")

    # ── LLM Metrics ───────────────────────────────────────────────────────
    print_header("LLM METRICS")

    ok_results = [r for r in results if "error" not in r.get("response", {})]

    # Intent accuracy
    intent_correct = sum(1 for r in ok_results if r.get("intent_correct"))
    intent_acc = intent_correct / len(ok_results) if ok_results else 0
    print(f"\n  Intent Accuracy     : {intent_acc:.1%}  ({intent_correct}/{len(ok_results)})")

    # Action accuracy (full match)
    action_full = sum(1 for r in ok_results if r.get("action_match", {}).get("full_match"))
    action_acc = action_full / len(ok_results) if ok_results else 0
    print(f"  Action Accuracy     : {action_acc:.1%}  ({action_full}/{len(ok_results)})")

    # Action type match (right actions, maybe wrong details)
    type_match = sum(1 for r in ok_results if r.get("action_match", {}).get("type_match"))
    type_acc = type_match / len(ok_results) if ok_results else 0
    print(f"  Action Type Match   : {type_acc:.1%}  ({type_match}/{len(ok_results)})")

    # Hallucination rate
    total_halluc = sum(r.get("action_match", {}).get("hallucinated_ids", 0) for r in ok_results)
    total_actions = sum(r.get("action_match", {}).get("actual_count", 0) for r in ok_results)
    halluc_rate = total_halluc / total_actions if total_actions else 0
    print(f"  Hallucination Rate  : {halluc_rate:.1%}  ({total_halluc} hallucinated / {total_actions} total)")

    # Per-category breakdown
    print(f"\n  Per-category breakdown:")
    categories = defaultdict(list)
    for r in ok_results:
        categories[r.get("category", "unknown")].append(r)
    for cat, cat_results in sorted(categories.items()):
        cat_intent = sum(1 for r in cat_results if r.get("intent_correct"))
        cat_action = sum(1 for r in cat_results if r.get("action_match", {}).get("full_match"))
        n = len(cat_results)
        print(f"    {cat:<20s}  intent={cat_intent}/{n} ({cat_intent/n:.0%})  "
              f"action={cat_action}/{n} ({cat_action/n:.0%})")

    # Failed cases detail
    failed = [r for r in ok_results if not r.get("action_match", {}).get("full_match")]
    if failed:
        print(f"\n  Failed cases ({len(failed)}):")
        for r in failed:
            am = r.get("action_match", {})
            print(f"    {r['test_id']} [{r.get('category','')}]:")
            print(f"      input    : {r.get('input_transcript', '')}")
            print(f"      expected : {am.get('expected', [])}")
            print(f"      got      : {am.get('actual', [])}")
            print(f"      reply    : {r.get('response', {}).get('reply', '')[:80]}")

    # ── Latency ───────────────────────────────────────────────────────────
    print_header("LATENCY")

    latencies = [r["response"]["latency_s"] for r in ok_results if "latency_s" in r.get("response", {})]
    if latencies:
        avg_lat = sum(latencies) / len(latencies)
        min_lat = min(latencies)
        max_lat = max(latencies)
        p95_lat = sorted(latencies)[int(len(latencies) * 0.95)]
        print(f"\n  Avg latency  : {avg_lat:.2f}s")
        print(f"  Min latency  : {min_lat:.2f}s")
        print(f"  Max latency  : {max_lat:.2f}s")
        print(f"  P95 latency  : {p95_lat:.2f}s")
        print(f"  Target       : < 15s (chip tap), < 30s (audio)")

    # ── Summary score ─────────────────────────────────────────────────────
    print_header("SUMMARY")

    overall = (intent_acc * 0.3 + action_acc * 0.5 + (1 - halluc_rate) * 0.2) * 100
    print(f"\n  Overall Score : {overall:.1f}/100")
    print(f"    = Intent Accuracy ({intent_acc:.0%}) x 30%")
    print(f"    + Action Accuracy ({action_acc:.0%}) x 50%")
    print(f"    + No-Hallucination ({1-halluc_rate:.0%}) x 20%")

    if overall >= 80:
        print(f"\n  ✅ PASS — Pipeline ready for testing")
    elif overall >= 60:
        print(f"\n  ⚠️  MARGINAL — Needs improvement on failed cases")
    else:
        print(f"\n  ❌ FAIL — Significant issues, review failed cases above")

    print()

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate Pezen AI Waiter Pipeline")
    parser.add_argument("--test-set", default="test_set.json", help="Path to test set JSON")
    parser.add_argument("--pipeline-url", default="http://localhost:8001", help="Pipeline server URL")
    parser.add_argument("--output", default=None, help="Save detailed results to JSON file")
    parser.add_argument("--timeout", type=int, default=30, help="Request timeout in seconds")
    args = parser.parse_args()

    # Load test set
    if not os.path.exists(args.test_set):
        print(f"Error: Test set not found: {args.test_set}")
        sys.exit(1)

    with open(args.test_set) as f:
        test_data = json.load(f)

    metadata = test_data["metadata"]
    test_cases = test_data["test_cases"]

    print(f"\n  Pipeline URL  : {args.pipeline_url}")
    print(f"  Test set      : {args.test_set} ({len(test_cases)} cases)")
    print(f"  Restaurant    : {metadata['restaurant_name']}")
    print(f"\n  Running evaluation...\n")

    # Check pipeline is reachable
    try:
        r = requests.get(f"{args.pipeline_url}/health", timeout=5)
        print(f"  Pipeline health: {r.json()}")
    except Exception:
        print(f"  ⚠️  Pipeline not reachable at {args.pipeline_url}")
        print(f"     Make sure coba_server.py is running.\n")
        sys.exit(1)

    # Run test cases
    results = []
    for i, tc in enumerate(test_cases):
        test_id = tc["id"]
        print(f"  [{i+1:>2}/{len(test_cases)}] {test_id} ({tc.get('category', '')}) ... ", end="", flush=True)

        response = call_pipeline(args.pipeline_url, tc, metadata, args.timeout)

        result = {
            "test_id": test_id,
            "category": tc.get("category", ""),
            "input_transcript": tc["input_transcript"],
            "response": response,
        }

        if "error" in response:
            print(f"ERROR: {response['error']}")
            results.append(result)
            continue

        # STT metrics (compare transcript if returned)
        actual_transcript = response.get("transcript") or tc["input_transcript"]
        expected_transcript = tc.get("expected_stt", tc["input_transcript"])
        result["expected_transcript"] = expected_transcript
        result["actual_transcript"] = actual_transcript
        result["wer"] = calc_wer(expected_transcript, actual_transcript)
        result["cer"] = calc_cer(expected_transcript, actual_transcript)

        # Intent
        actual_intent = infer_intent(response)
        expected_intent = tc.get("expected_intent", "order")
        # Treat "clarification" as acceptable for "question" and vice versa
        intent_ok = (actual_intent == expected_intent or
                     {actual_intent, expected_intent} <= {"question", "clarification"})
        result["intent_correct"] = intent_ok
        result["expected_intent"] = expected_intent
        result["actual_intent"] = actual_intent

        # Actions
        expected_actions = tc.get("expected_actions", [])
        actual_actions = response.get("actions", [])
        # Normalize string actions (e.g. "checkout" -> {"type": "checkout"})
        actual_actions = [a if isinstance(a, dict) else {"type": a} for a in actual_actions]
        result["action_match"] = actions_match(expected_actions, actual_actions)

        status = "✅" if result["action_match"]["full_match"] else "❌"
        lat = response.get("latency_s", 0)
        print(f"{status}  {lat:.2f}s  reply: {response.get('reply', '')[:50]}")

        results.append(result)
        time.sleep(0.5)  # small delay between requests

    # Print report
    print_report(results, test_cases)

    # Save detailed results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"  Detailed results saved to: {args.output}\n")

if __name__ == "__main__":
    main()
