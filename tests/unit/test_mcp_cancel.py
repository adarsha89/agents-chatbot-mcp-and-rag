"""Deterministic tests for the MCP server's rules (G1, G2, G6): no HTTP, no model.

The rules are plain functions with `now` passed in, so expiry is tested without waiting or
patching the clock. The MCP adapters are called directly with a fake Context.
"""
import asyncio
from types import SimpleNamespace

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server_and_client import simple_mcp_server as server
from mcp_server_and_client.simple_mcp_server import (
    REQUEST_TTL_SECONDS,
    OrderError,
    caller_id,
    confirm_cancel_request,
    create_cancel_request,
    find_own_order,
    open_cancel_requests,
)


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(server, "ORDERS", {"ORD-1": {"customer": "C1", "status": "shipped"},
                                           "ORD-2": {"customer": "C1", "status": "placed"},
                                           "ORD-9": {"customer": "C3", "status": "placed"}})
    monkeypatch.setattr(server, "PENDING", {})


def ctx_for(customer_id: str | None):
    """Fake FastMCP Context: only what caller_id reads (the HTTP request's headers)."""
    headers = {} if customer_id is None else {"x-customer-id": customer_id}
    return SimpleNamespace(request_context=SimpleNamespace(request=SimpleNamespace(headers=headers)))


# ---- G2: ownership and identity ----------------------------------------------------------------

def test_foreign_and_missing_orders_look_the_same():
    errors = []
    for order_id in ("ORD-9", "ORD-404"):
        with pytest.raises(OrderError) as exc:
            find_own_order(order_id, "C1")
        errors.append(str(exc.value))
    assert errors == ["Order not found", "Order not found"]


def test_identity_comes_from_the_header():
    assert caller_id(ctx_for("C1")) == "C1"


@pytest.mark.parametrize("ctx", [
    ctx_for(None),                                                     # no header
    SimpleNamespace(request_context=SimpleNamespace(request=None)),    # not an HTTP request (e.g. stdio)
])
def test_no_identity_is_rejected(ctx):
    with pytest.raises(ToolError, match="Not authenticated"):
        caller_id(ctx)


def test_get_order_status_checks_ownership():
    assert asyncio.run(server.get_order_status("ORD-1", ctx_for("C1"))).status == "shipped"
    with pytest.raises(ToolError, match="Order not found"):
        asyncio.run(server.get_order_status("ORD-9", ctx_for("C1")))


# ---- G6: request / confirm split ---------------------------------------------------------------

def test_request_does_not_cancel():
    create_cancel_request("C1", "ORD-2", now=0)
    assert server.ORDERS["ORD-2"]["status"] == "placed"


def test_only_placed_orders_can_be_requested():
    with pytest.raises(OrderError, match="shipped"):
        create_cancel_request("C1", "ORD-1", now=0)


def test_cannot_request_someone_elses_order():
    with pytest.raises(OrderError, match="Order not found"):
        create_cancel_request("C1", "ORD-9", now=0)
    assert server.PENDING == {}


def test_confirm_cancels_once():
    req = create_cancel_request("C1", "ORD-2", now=0)
    assert confirm_cancel_request("C1", req.request_id, now=1) == "Order ORD-2 cancelled."
    assert server.ORDERS["ORD-2"]["status"] == "cancelled"
    with pytest.raises(OrderError):                          # single use
        confirm_cancel_request("C1", req.request_id, now=2)


@pytest.mark.parametrize("customer, request_id, now", [
    ("C3", "own", 1),                            # someone else's request
    ("C1", "made-up", 1),                        # a model guessing an id
    ("C1", "own", REQUEST_TTL_SECONDS + 1),      # expired
])
def test_confirm_rejects(customer, request_id, now):
    req = create_cancel_request("C1", "ORD-2", now=0)
    with pytest.raises(OrderError, match="not found or expired"):
        confirm_cancel_request(customer, req.request_id if request_id == "own" else request_id, now)
    assert server.ORDERS["ORD-2"]["status"] == "placed"


def test_request_ids_are_unguessable_and_unique():
    ids = {create_cancel_request("C1", "ORD-2", now=0).request_id for _ in range(20)}
    assert len(ids) == 20 and all(len(i) >= 16 for i in ids)


def test_open_requests_only_show_callers_own_and_unexpired():
    create_cancel_request("C1", "ORD-2", now=0)
    assert [r.order_id for r in open_cancel_requests("C1", now=1)] == ["ORD-2"]
    assert open_cancel_requests("C3", now=1) == []
    assert open_cancel_requests("C1", now=REQUEST_TTL_SECONDS + 1) == []


def test_tool_adapters_map_rule_errors_to_tool_errors():
    with pytest.raises(ToolError, match="Order not found"):
        server.request_cancel("ORD-9", ctx_for("C1"))
    with pytest.raises(ToolError, match="not found or expired"):
        server.confirm_cancel("made-up", ctx_for("C1"))


def test_request_then_confirm_through_the_tools():
    req = server.request_cancel("ORD-2", ctx_for("C1"))
    assert [r.request_id for r in server.pending_cancellations(ctx_for("C1"))] == [req.request_id]
    assert server.confirm_cancel(req.request_id, ctx_for("C1")) == "Order ORD-2 cancelled."


# ---- G1: schema the clients see ----------------------------------------------------------------

def test_order_id_pattern_is_in_every_tool_schema():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    for name in ("get_order_status", "request_cancel"):
        assert tools[name].inputSchema["properties"]["order_id"]["pattern"] == server.ORDER_ID_PATTERN


def test_confirm_flag_is_gone():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert "cancel_order" not in tools
    assert "confirm" not in tools["request_cancel"].inputSchema["properties"]


def test_annotations_mark_only_confirm_as_destructive():
    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert tools["confirm_cancel"].annotations.destructiveHint is True
    assert tools["request_cancel"].annotations.destructiveHint is False
    assert tools["get_order_status"].annotations.readOnlyHint is True
