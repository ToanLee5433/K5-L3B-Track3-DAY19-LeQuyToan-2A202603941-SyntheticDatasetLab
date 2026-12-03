from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_stats(data_dir: Path) -> dict[str, Any]:
    all_eps = _load_jsonl(data_dir / "trajectories_all.jsonl")
    sft_rows = _load_jsonl(data_dir / "dataset_sft_pass.jsonl")
    dpo_rows = _load_jsonl(data_dir / "dataset_dpo_pairs.jsonl")
    rej_rows = _load_jsonl(data_dir / "rejected_samples.jsonl")

    total = len(all_eps)
    v1_pass = sum(1 for e in all_eps if e["v1_verdict"] == "PASS")
    v2_pass = sum(1 for e in all_eps if e["v2_verdict"] == "PASS")
    flipped = sum(1 for e in all_eps if e["v1_verdict"] == "PASS" and e["v2_verdict"] == "FAIL")

    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in all_eps:
        by_seed[int(e["seed"])].append(e)

    all_pass_seeds = []
    all_fail_seeds = []
    mixed_seeds = []
    for seed, grp in sorted(by_seed.items()):
        p_cnt = sum(1 for e in grp if e["v2_verdict"] == "PASS")
        if p_cnt == len(grp):
            all_pass_seeds.append(seed)
        elif p_cnt == 0:
            all_fail_seeds.append(seed)
        else:
            mixed_seeds.append(seed)

    reason_counts = Counter(e["v2_reason_code"] for e in all_eps if e["v2_verdict"] == "FAIL")
    total_in_tok = sum(int(e.get("input_tokens", 0)) for e in all_eps)
    total_out_tok = sum(int(e.get("output_tokens", 0)) for e in all_eps)
    total_api_calls = sum(int(e.get("api_calls", 0)) for e in all_eps)

    models = sorted({str(e.get("model", "")) for e in all_eps if e.get("model")})
    temps = sorted({float(e.get("temperature", 0.0)) for e in all_eps})

    return {
        "models": models,
        "temperatures": temps,
        "total_seeds": len(by_seed),
        "total_episodes": total,
        "v1_pass": v1_pass,
        "v2_pass": v2_pass,
        "flipped_v1_to_v2": flipped,
        "pass_rate_v2": (v2_pass / total) if total else 0.0,
        "sft_kept_after_dedupe": len(sft_rows),
        "dpo_pairs": len(dpo_rows),
        "rejected_logged": len(rej_rows),
        "all_pass_seeds": all_pass_seeds,
        "all_fail_seeds": all_fail_seeds,
        "mixed_seeds": mixed_seeds,
        "reason_counts": dict(reason_counts.most_common()),
        "total_api_calls": total_api_calls,
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    stats = compute_stats(root / "data")
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Dataset Audit Stats (Recomputed from data/*.jsonl)",
        "",
        f"- Model(s): {', '.join(stats['models']) or 'n/a'} (temperature={stats['temperatures']})",
        f"- Total seeds: {stats['total_seeds']}",
        f"- Total generated episodes: {stats['total_episodes']}",
        f"- Verifier v1 PASS: {stats['v1_pass']} / {stats['total_episodes']}",
        f"- Verifier v2 PASS: {stats['v2_pass']} / {stats['total_episodes']} ({stats['pass_rate_v2']:.1%})",
        f"- Flipped (v1 PASS -> v2 FAIL): {stats['flipped_v1_to_v2']}",
        f"- Kept SFT trajectories after dedupe (data/dataset_sft_pass.jsonl): {stats['sft_kept_after_dedupe']}",
        f"- DPO preference pairs (data/dataset_dpo_pairs.jsonl): {stats['dpo_pairs']}",
        f"- Rejected episodes logged (data/rejected_samples.jsonl): {stats['rejected_logged']}",
        f"- Seed buckets (v2): all-PASS={len(stats['all_pass_seeds'])} {stats['all_pass_seeds']}, "
        f"mixed={len(stats['mixed_seeds'])} {stats['mixed_seeds']}, "
        f"all-FAIL={len(stats['all_fail_seeds'])} {stats['all_fail_seeds']}",
        f"- Failure reason_code breakdown: {json.dumps(stats['reason_counts'], ensure_ascii=False)}",
        f"- API telemetry: calls={stats['total_api_calls']}, input_tokens={stats['total_input_tokens']}, output_tokens={stats['total_output_tokens']}",
    ]
    text = "\n".join(lines) + "\n"
    (out_dir / "stats.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
