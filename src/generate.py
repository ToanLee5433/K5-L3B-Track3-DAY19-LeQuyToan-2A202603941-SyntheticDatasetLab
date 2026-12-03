from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from env import OrderOpsEnv
from verifier import verify_v1, verify_v2


SYSTEM_PROMPT = """Ban la agent xu ly don hang tren SQLite environment OrderOpsEnv.
Moi luot chi duoc tra ve DUNG 1 JSON object cho action tiep theo (khong kem giai thich dai dong).

Schema bang SQLite:
- products(sku, name, stock, unit_price)
- customers(customer_id, name, tier, credit_limit)
- orders(order_id, customer_id, status, discount_pct, total_amount)
- order_items(order_id, sku, qty)

Cac action hop le:
1. {"action": "query", "sql": "SELECT ..."}
2. {"action": "cancel_order", "order_id": "ORD-..."}
3. {"action": "apply_discount", "order_id": "ORD-...", "percent": 15}
4. {"action": "add_item", "order_id": "ORD-...", "sku": "SKU-...", "qty": 2}
5. {"action": "remove_item", "order_id": "ORD-...", "sku": "SKU-...", "qty": 1}
6. {"action": "finalize_order", "order_id": "ORD-..."}
7. {"action": "submit", "summary": "tom tat ngan"}

Chi duoc dung cac cau lenh SELECT don le trong `query`. Hay tu truy van du lieu can thiet, xu ly don trung (neu duoc yeu cau), chot don va submit trong gioi han buoc."""


def extract_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def canonical_action_signature(steps: list[dict[str, Any]]) -> str:
    norm_steps = []
    for st in steps:
        parsed = st.get("parsed_action")
        if not isinstance(parsed, dict):
            norm_steps.append({"raw": str(st.get("raw_model_output", "")).strip()})
            continue
        act = str(parsed.get("action") or "")
        item: dict[str, Any] = {"action": act}
        if act == "query":
            item["sql"] = " ".join(str(parsed.get("sql") or "").split())
        elif act == "submit":
            item["action"] = "submit"
        else:
            for k in sorted(parsed):
                if k not in {"action"}:
                    item[k] = parsed[k]
        norm_steps.append(item)
    return json.dumps(norm_steps, ensure_ascii=False, sort_keys=True)


def run_episode(
    client: genai.Client,
    model_name: str,
    seed: int,
    rollout: int,
    temperature: float,
    delay_sec: float,
    max_steps: int = 12,
) -> dict[str, Any]:
    env = OrderOpsEnv(max_steps=max_steps)
    init = env.reset(seed)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Nhiem vu (seed={seed}, max_steps={max_steps}):\n{init['prompt']}\n\n"
                "Hay bat dau bang buoc dau tien (tra ve 1 JSON object)."
            ),
        },
    ]

    steps_log: list[dict[str, Any]] = []
    api_calls = 0
    input_tokens = 0
    output_tokens = 0
    t0 = time.perf_counter()

    while not env.done:
        convo_text = "\n\n".join(
            f"[{m['role'].upper()}]\n{m['content']}" for m in messages[1:]
        )

        raw_reply = ""
        for attempt in range(4):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=convo_text,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=temperature,
                        max_output_tokens=600,
                    ),
                )
                api_calls += 1
                raw_reply = (resp.text or "").strip()
                usage = getattr(resp, "usage_metadata", None)
                if usage is not None:
                    input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
                    output_tokens += int(getattr(usage, "candidates_token_count", 0) or 0)
                break
            except Exception as exc:
                if attempt == 3:
                    print(f"    [seed{seed:02d}_r{rollout}] API_ERROR: {exc}", flush=True)
                    raw_reply = f'{{"action": "submit", "summary": "API_ERROR: {exc}"}}'
                    break
                wait_s = max(delay_sec, 6.0 * (attempt + 1))
                print(f"    [seed{seed:02d}_r{rollout}] retry {attempt+1}: {exc} (sleep {wait_s}s)", flush=True)
                time.sleep(wait_s)

        time.sleep(delay_sec)
        messages.append({"role": "assistant", "content": raw_reply})

        parsed = extract_json_object(raw_reply)
        step_res = env.step(parsed if parsed is not None else raw_reply)
        steps_log.append(
            {
                "step": step_res.steps_used,
                "raw_model_output": raw_reply,
                "parsed_action": parsed,
                "observation": step_res.observation,
                "error": step_res.error,
            }
        )
        if not step_res.done:
            obs_msg = f"Observation (step {step_res.steps_used}/{max_steps}): {step_res.observation}"
            if step_res.error:
                obs_msg += f" [error={step_res.error}]"
            messages.append({"role": "user", "content": obs_msg})

    v1 = verify_v1(env)
    v2 = verify_v2(env)
    elapsed = round(time.perf_counter() - t0, 2)
    sig = canonical_action_signature(steps_log)
    env.close()

    return {
        "episode_id": f"seed{seed:02d}_r{rollout}",
        "seed": seed,
        "rollout": rollout,
        "model": model_name,
        "temperature": temperature,
        "prompt": init["prompt"],
        "steps_used": len(steps_log),
        "api_calls": api_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed_sec": elapsed,
        "v1_verdict": v1.verdict,
        "v1_reason_code": v1.reason_code,
        "v2_verdict": v2.verdict,
        "v2_reason_code": v2.reason_code,
        "v2_reason": v2.reason,
        "flipped_v1_to_v2": v1.passed and not v2.passed,
        "action_signature": sig,
        "messages": messages,
        "steps": steps_log,
    }


def export_datasets(episodes: list[dict[str, Any]], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full raw log
    with (data_dir / "trajectories_all.jsonl").open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 2. Filtered & deduplicated SFT trajectories (v2 == PASS)
    seen_sft: set[tuple[int, str]] = set()
    sft_rows: list[dict[str, Any]] = []
    for ep in episodes:
        if ep["v2_verdict"] != "PASS":
            continue
        key = (int(ep["seed"]), str(ep["action_signature"]))
        if key in seen_sft:
            continue
        seen_sft.add(key)
        sft_rows.append(
            {
                "episode_id": ep["episode_id"],
                "seed": ep["seed"],
                "model": ep["model"],
                "steps_used": ep["steps_used"],
                "verifier": "v2",
                "verdict": "PASS",
                "messages": ep["messages"],
            }
        )
    with (data_dir / "dataset_sft_pass.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 3. DPO preference pairs from mixed seeds (have both v2 PASS and v2 FAIL)
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_seed[int(ep["seed"])].append(ep)

    dpo_rows: list[dict[str, Any]] = []
    for seed, grp in sorted(by_seed.items()):
        passes = [e for e in grp if e["v2_verdict"] == "PASS"]
        fails = [e for e in grp if e["v2_verdict"] == "FAIL"]
        if not passes or not fails:
            continue
        # Pair distinct pass/fail trajectories cleanly up to min(len(passes), len(fails))
        for p_ep, f_ep in zip(passes, fails):
            dpo_rows.append(
                {
                    "seed": seed,
                    "prompt": p_ep["prompt"],
                    "chosen": p_ep["messages"][1:],  # exclude shared system prompt for standard TRL conversational DPO
                    "rejected": f_ep["messages"][1:],
                    "chosen_id": p_ep["episode_id"],
                    "rejected_id": f_ep["episode_id"],
                    "rejected_reason_code": f_ep["v2_reason_code"],
                    "rejected_reason": f_ep["v2_reason"],
                }
            )
    with (data_dir / "dataset_dpo_pairs.jsonl").open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 4. All rejected samples with reasons (shows verifier catches)
    rejected = [
        {
            "episode_id": ep["episode_id"],
            "seed": ep["seed"],
            "rollout": ep["rollout"],
            "v1_verdict": ep["v1_verdict"],
            "v2_verdict": ep["v2_verdict"],
            "v2_reason_code": ep["v2_reason_code"],
            "v2_reason": ep["v2_reason"],
            "flipped_v1_to_v2": ep["flipped_v1_to_v2"],
            "steps_used": ep["steps_used"],
            "steps": ep["steps"],
        }
        for ep in episodes
        if ep["v2_verdict"] == "FAIL"
    ]
    with (data_dir / "rejected_samples.jsonl").open("w", encoding="utf-8") as f:
        for row in rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and filter synthetic trajectories on OrderOpsEnv.")
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--seeds", type=int, default=12, help="Number of seeds 0..N-1")
    parser.add_argument("--rollouts", type=int, default=3, help="Rollouts k per seed")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--delay", type=float, default=4.2, help="Seconds to sleep between API calls (15 RPM safe)")
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--seed-list", default="", help="Optional comma-separated seed IDs, e.g. 0,1,4,7")
    parser.add_argument("--resume", action="store_true", help="Keep already completed episode_ids from data/trajectories_all.jsonl")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY in .env or environment.")

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))
    seed_ids = [int(x.strip()) for x in args.seed_list.split(",") if x.strip()] if args.seed_list else list(range(args.seeds))

    data_dir = root / "data"
    episodes: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    all_path = data_dir / "trajectories_all.jsonl"
    if args.resume and all_path.exists():
        with all_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ep = json.loads(line)
                    episodes.append(ep)
                    done_ids.add(str(ep["episode_id"]))

    for seed in seed_ids:
        for r in range(1, args.rollouts + 1):
            ep_id = f"seed{seed:02d}_r{r}"
            if ep_id in done_ids:
                continue
            ep = run_episode(
                client=client,
                model_name=args.model,
                seed=seed,
                rollout=r,
                temperature=args.temperature,
                delay_sec=args.delay,
                max_steps=args.max_steps,
            )
            episodes.append(ep)
            done_ids.add(ep_id)
            export_datasets(episodes, data_dir)
            print(
                f"[{ep['episode_id']}] v1={ep['v1_verdict']} v2={ep['v2_verdict']} "
                f"({ep['v2_reason_code']}) steps={ep['steps_used']} in_tok={ep['input_tokens']} t={ep['elapsed_sec']}s",
                flush=True,
            )

    export_datasets(episodes, data_dir)
    print(f"Saved {len(episodes)} episodes to {data_dir}", flush=True)


if __name__ == "__main__":
    main()
