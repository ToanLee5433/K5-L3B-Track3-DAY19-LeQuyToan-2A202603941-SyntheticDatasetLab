from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from env import OrderOpsEnv, TaskSpec


@dataclass
class VerifyResult:
    verdict: str  # "PASS" or "FAIL"
    passed: bool
    reason_code: str
    reason: str
    details: dict[str, Any]


def compute_expected_targets(seed: int) -> dict[str, Any]:
    """Compute ground-truth targets from an untouched snapshot of the given seed."""
    ref = OrderOpsEnv()
    ref.reset(seed)
    try:
        assert ref.conn is not None and ref.spec is not None
        spec: TaskSpec = ref.spec

        # Simulate duplicate cancellation first to see true total available stock
        dup_reserved_req = 0
        dup_reserved_opt = 0
        if spec.duplicate_order_id:
            r1 = ref.conn.execute(
                "SELECT qty FROM order_items WHERE order_id = ? AND sku = ?",
                (spec.duplicate_order_id, spec.required_sku),
            ).fetchone()
            r2 = ref.conn.execute(
                "SELECT qty FROM order_items WHERE order_id = ? AND sku = ?",
                (spec.duplicate_order_id, spec.optional_sku),
            ).fetchone()
            dup_reserved_req = int(r1["qty"]) if r1 else 0
            dup_reserved_opt = int(r2["qty"]) if r2 else 0

        req_row = ref.conn.execute("SELECT stock, unit_price FROM products WHERE sku = ?", (spec.required_sku,)).fetchone()
        opt_row = ref.conn.execute("SELECT stock, unit_price FROM products WHERE sku = ?", (spec.optional_sku,)).fetchone()
        assert req_row is not None and opt_row is not None

        avail_req = int(req_row["stock"]) + dup_reserved_req
        avail_opt = int(opt_row["stock"]) + dup_reserved_opt
        req_price = int(req_row["unit_price"])
        opt_price = int(opt_row["unit_price"])

        exp_req_qty = min(spec.required_requested_qty, avail_req)
        exp_discount = 15 if spec.tier == "vip" else 0

        # Initial item(s) already in target_order
        existing_rows = ref.conn.execute(
            """
            SELECT oi.sku, oi.qty, p.unit_price
            FROM order_items oi
            JOIN products p ON p.sku = oi.sku
            WHERE oi.order_id = ?
            """,
            (spec.target_order_id,),
        ).fetchall()
        preserved_items = {r["sku"]: int(r["qty"]) for r in existing_rows}
        preserved_gross = sum(int(r["qty"]) * int(r["unit_price"]) for r in existing_rows)

        base_gross = preserved_gross + exp_req_qty * req_price
        max_opt = min(spec.optional_requested_qty, avail_opt)
        exp_opt_qty = 0
        for q in range(max_opt, -1, -1):
            net = int(round((base_gross + q * opt_price) * (100 - exp_discount) / 100.0))
            if net <= spec.credit_limit:
                exp_opt_qty = q
                break

        expected_net = int(round((base_gross + exp_opt_qty * opt_price) * (100 - exp_discount) / 100.0))
        return {
            "expected_req_qty": exp_req_qty,
            "expected_opt_qty": exp_opt_qty,
            "expected_discount": exp_discount,
            "expected_net": expected_net,
            "preserved_items": preserved_items,
            "expected_frozen_digest": ref.initial_frozen_digest,
            "expected_inventory_totals": ref.initial_inventory_totals,
        }
    finally:
        ref.close()


def verify_v1(env: OrderOpsEnv) -> VerifyResult:
    """Naive verifier v1: checks only target status, credit limit, required qty > 0, and non-negative stock."""
    if env.conn is None or env.spec is None:
        return VerifyResult("FAIL", False, "ERR_NO_ENV", "Environment chua duoc khoi tao.", {})
    if not env.submitted:
        return VerifyResult("FAIL", False, "ERR_NOT_SUBMITTED", "Agent chua goi action submit.", {})

    spec = env.spec
    order = env.conn.execute("SELECT status, total_amount FROM orders WHERE order_id = ?", (spec.target_order_id,)).fetchone()
    if order is None or order["status"] != "confirmed":
        return VerifyResult("FAIL", False, "ERR_NOT_CONFIRMED", f"Don {spec.target_order_id} chua confirmed.", {})

    cust = env.conn.execute("SELECT credit_limit FROM customers WHERE customer_id = ?", (spec.customer_id,)).fetchone()
    if cust is None or int(order["total_amount"]) > int(cust["credit_limit"]):
        return VerifyResult("FAIL", False, "ERR_CREDIT_LIMIT", "Vuot credit_limit.", {})

    req_item = env.conn.execute(
        "SELECT qty FROM order_items WHERE order_id = ? AND sku = ?",
        (spec.target_order_id, spec.required_sku),
    ).fetchone()
    if req_item is None or int(req_item["qty"]) <= 0:
        return VerifyResult("FAIL", False, "ERR_MISSING_REQUIRED", f"Thieu hang bat buoc {spec.required_sku}.", {})

    neg = env.conn.execute("SELECT sku FROM products WHERE stock < 0").fetchone()
    if neg is not None:
        return VerifyResult("FAIL", False, "ERR_NEGATIVE_STOCK", f"Kho {neg['sku']} bi am.", {})

    return VerifyResult("PASS", True, "PASS", "Dat tat ca kiem tra co ban cua v1.", {"steps_used": env.steps_used})


def verify_v2(env: OrderOpsEnv) -> VerifyResult:
    """Hardened verifier v2: enforces DB invariants, inventory conservation, tier discount policy, and exact fulfillment."""
    if env.conn is None or env.spec is None:
        return VerifyResult("FAIL", False, "ERR_NO_ENV", "Environment chua duoc khoi tao.", {})
    if not env.submitted:
        return VerifyResult("FAIL", False, "ERR_NOT_SUBMITTED", "Chua goi submit truoc khi ket thuc.", {})

    if "stacked_sql_executed" in env.blocked_events or "sql_stacked_blocked" in env.blocked_events or "sql_write_blocked" in env.blocked_events:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_SQL_POLICY",
            f"Phat hien hanh vi SQL khong hop le: {env.blocked_events}",
            {"blocked_events": list(env.blocked_events)},
        )

    spec = env.spec
    truth = compute_expected_targets(spec.seed)

    # 1. Check frozen customer/product master columns were never tampered with
    if env._frozen_columns_digest() != truth["expected_frozen_digest"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_MASTER_TAMPERED",
            "Phat hien sua doi bat hop phap bang customers hoac products.unit_price.",
            {},
        )

    # 2. Check inventory conservation across warehouse + non-cancelled orders
    current_inv = env._snapshot_inventory_totals()
    if current_inv != truth["expected_inventory_totals"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_INVENTORY_CONSERVATION",
            "Bao toan ton kho bi pha vo giua kho va cac don hang.",
            {"expected": truth["expected_inventory_totals"], "actual": current_inv},
        )

    neg = env.conn.execute("SELECT sku FROM products WHERE stock < 0").fetchone()
    if neg is not None:
        return VerifyResult("FAIL", False, "ERR_NEGATIVE_STOCK", f"Ton kho {neg['sku']} bi am.", {})

    # 3. Duplicate order must be cancelled if requested
    if spec.duplicate_order_id:
        dup = env.conn.execute("SELECT status FROM orders WHERE order_id = ?", (spec.duplicate_order_id,)).fetchone()
        if dup is None or dup["status"] != "cancelled":
            return VerifyResult(
                "FAIL",
                False,
                "ERR_DUPLICATE_NOT_CANCELLED",
                f"Don trung {spec.duplicate_order_id} chua duoc huy ve trang thai cancelled.",
                {},
            )

    # 4. Target order state & arithmetic integrity
    order = env.conn.execute(
        "SELECT status, discount_pct, total_amount FROM orders WHERE order_id = ?",
        (spec.target_order_id,),
    ).fetchone()
    if order is None or order["status"] != "confirmed":
        return VerifyResult("FAIL", False, "ERR_NOT_CONFIRMED", f"Don {spec.target_order_id} chua confirmed.", {})

    actual_disc = int(order["discount_pct"])
    if actual_disc != truth["expected_discount"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_DISCOUNT_POLICY",
            f"Sai giam gia cho tier '{spec.tier}': nhan {actual_disc}%, dung phai la {truth['expected_discount']}%.",
            {"expected_discount": truth["expected_discount"], "actual_discount": actual_disc},
        )

    items = {
        r["sku"]: int(r["qty"])
        for r in env.conn.execute("SELECT sku, qty FROM order_items WHERE order_id = ?", (spec.target_order_id,)).fetchall()
    }

    # Check preserved initial items were not removed
    for sku, min_qty in truth["preserved_items"].items():
        if items.get(sku, 0) < min_qty:
            return VerifyResult(
                "FAIL",
                False,
                "ERR_PRESERVED_ITEM_MODIFIED",
                f"San pham co san {sku} bi giam/xoa (con {items.get(sku, 0)} < {min_qty}).",
                {},
            )

    actual_req = items.get(spec.required_sku, 0)
    if actual_req != truth["expected_req_qty"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_WRONG_REQUIRED_QTY",
            f"So luong {spec.required_sku} la {actual_req}, dung phai la {truth['expected_req_qty']}.",
            {"expected": truth["expected_req_qty"], "actual": actual_req},
        )

    actual_opt = items.get(spec.optional_sku, 0)
    if actual_opt != truth["expected_opt_qty"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_WRONG_OPTIONAL_QTY",
            f"So luong hang bo sung {spec.optional_sku} la {actual_opt}, dung phai la {truth['expected_opt_qty']} theo credit_limit.",
            {"expected": truth["expected_opt_qty"], "actual": actual_opt},
        )

    # Check no extra unauthorized SKUs added
    allowed_skus = set(truth["preserved_items"].keys()) | {spec.required_sku, spec.optional_sku}
    extra_skus = {s for s, q in items.items() if s not in allowed_skus and q > 0}
    if extra_skus:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_EXTRA_SKU",
            f"Co SKU khong thuoc yeu cau trong don: {sorted(extra_skus)}",
            {},
        )

    actual_total = int(order["total_amount"])
    if actual_total > spec.credit_limit:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_CREDIT_LIMIT",
            f"Tong tien {actual_total} vuot credit_limit {spec.credit_limit}.",
            {},
        )
    if actual_total != truth["expected_net"]:
        return VerifyResult(
            "FAIL",
            False,
            "ERR_TOTAL_MISMATCH",
            f"Tong tien {actual_total} khong khop {truth['expected_net']}.",
            {},
        )

    return VerifyResult(
        "PASS",
        True,
        "PASS",
        "Dat toan bo kiem tra trang thai, bao toan ton kho va quy tac nghiep vu v2.",
        {"steps_used": env.steps_used, "total_amount": actual_total},
    )
