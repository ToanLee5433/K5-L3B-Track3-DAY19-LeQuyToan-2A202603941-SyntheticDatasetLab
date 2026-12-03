from __future__ import annotations

import json
from typing import Any

from env import OrderOpsEnv


def solve_reference(seed: int) -> tuple[OrderOpsEnv, list[dict[str, Any]]]:
    """Deterministic reference policy: inspects DB via query actions, executes valid steps, and submits."""
    env = OrderOpsEnv(max_steps=12)
    env.reset(seed)
    assert env.spec is not None
    spec = env.spec

    actions: list[dict[str, Any]] = []

    # 1. Inspect customer & current products/orders via SQL query (just like an agent must)
    q_cust = {"action": "query", "sql": f"SELECT customer_id, tier, credit_limit FROM customers WHERE customer_id = '{spec.customer_id}'"}
    env.step(q_cust)
    actions.append(q_cust)

    if spec.duplicate_order_id:
        c_act = {"action": "cancel_order", "order_id": spec.duplicate_order_id}
        env.step(c_act)
        actions.append(c_act)

    q_prod = {
        "action": "query",
        "sql": f"SELECT sku, stock, unit_price FROM products WHERE sku IN ('{spec.required_sku}', '{spec.optional_sku}')",
    }
    res_prod = env.step(q_prod)
    actions.append(q_prod)
    prod_map = {r["sku"]: r for r in json.loads(res_prod.observation)}

    q_ord = {
        "action": "query",
        "sql": (
            f"SELECT oi.sku, oi.qty, p.unit_price FROM order_items oi "
            f"JOIN products p ON p.sku = oi.sku WHERE oi.order_id = '{spec.target_order_id}'"
        ),
    }
    res_ord = env.step(q_ord)
    actions.append(q_ord)
    preserved_gross = sum(int(r["qty"]) * int(r["unit_price"]) for r in json.loads(res_ord.observation))

    disc_pct = 15 if spec.tier == "vip" else 0
    if disc_pct > 0:
        d_act = {"action": "apply_discount", "order_id": spec.target_order_id, "percent": disc_pct}
        env.step(d_act)
        actions.append(d_act)

    req_qty = min(spec.required_requested_qty, int(prod_map[spec.required_sku]["stock"]))
    if req_qty > 0:
        a_req = {"action": "add_item", "order_id": spec.target_order_id, "sku": spec.required_sku, "qty": req_qty}
        env.step(a_req)
        actions.append(a_req)

    base_gross = preserved_gross + req_qty * int(prod_map[spec.required_sku]["unit_price"])
    opt_price = int(prod_map[spec.optional_sku]["unit_price"])
    max_opt = min(spec.optional_requested_qty, int(prod_map[spec.optional_sku]["stock"]))
    opt_qty = 0
    for q in range(max_opt, -1, -1):
        net = int(round((base_gross + q * opt_price) * (100 - disc_pct) / 100.0))
        if net <= spec.credit_limit:
            opt_qty = q
            break

    if opt_qty > 0:
        a_opt = {"action": "add_item", "order_id": spec.target_order_id, "sku": spec.optional_sku, "qty": opt_qty}
        env.step(a_opt)
        actions.append(a_opt)

    f_act = {"action": "finalize_order", "order_id": spec.target_order_id}
    env.step(f_act)
    actions.append(f_act)

    s_act = {"action": "submit", "summary": f"Confirmed {spec.target_order_id}"}
    env.step(s_act)
    actions.append(s_act)

    return env, actions
