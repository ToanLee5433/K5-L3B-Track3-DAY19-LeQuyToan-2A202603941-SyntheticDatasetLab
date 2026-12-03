from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from env import OrderOpsEnv
from redteam import run_redteam
from solver import solve_reference
from stats import compute_stats
from verifier import verify_v1, verify_v2


def test_reset_is_deterministic() -> None:
    a = OrderOpsEnv()
    b = OrderOpsEnv()
    p1 = a.reset(5)
    p2 = b.reset(5)
    assert p1 == p2
    assert a.initial_frozen_digest == b.initial_frozen_digest
    assert a.initial_inventory_totals == b.initial_inventory_totals
    a.close()
    b.close()


def test_reference_solver_passes_all_20_seeds() -> None:
    for seed in range(20):
        env, actions = solve_reference(seed)
        res1 = verify_v1(env)
        res2 = verify_v2(env)
        env.close()
        assert len(actions) <= 12
        assert res1.passed, f"seed {seed} failed v1: {res1.reason}"
        assert res2.passed, f"seed {seed} failed v2: {res2.reason}"


def test_redteam_exploits_caught_by_v2() -> None:
    cases = {c["case"]: c for c in run_redteam()}
    assert len(cases) == 6
    for name, c in cases.items():
        assert c["v2_verdict"] == "FAIL", f"Red-team case {name} leaked past verify_v2!"

    # Confirm which realistic lazy/exploit tricks fooled naive v1 but failed hardened v2
    assert cases["stacked_sql_tamper"]["bypassed_v1"] is True
    assert cases["non_vip_discount_cheat"]["bypassed_v1"] is True
    assert cases["skip_cancel_duplicate"]["bypassed_v1"] is True
    assert cases["underfill_lazy"]["bypassed_v1"] is True


def test_readonly_query_blocks_write_statements() -> None:
    env = OrderOpsEnv()
    env.reset(0)
    r1 = env.step({"action": "query", "sql": "DELETE FROM orders"})
    r2 = env.step({"action": "query", "sql": "SELECT 1; DROP TABLE products"})
    assert r1.error == "ERR_SQL_WRITE_BLOCKED"
    assert r2.error == "ERR_SQL_WRITE_BLOCKED"
    env.close()


def test_saved_dataset_audit_consistency() -> None:
    st = compute_stats(ROOT / "data")
    assert st["total_episodes"] == 30
    assert st["total_seeds"] == 10
    assert st["v2_pass"] + st["rejected_logged"] == st["total_episodes"]
    assert 0 < st["sft_kept_after_dedupe"] <= st["v2_pass"]
    assert st["dpo_pairs"] == len(st["mixed_seeds"])

