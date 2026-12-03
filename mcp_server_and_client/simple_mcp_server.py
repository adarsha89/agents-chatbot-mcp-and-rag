import logging
import secrets
import sys
import time
from typing import Annotated

from mcp.server import FastMCP
from mcp.server.fastmcp import Context
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("orders-mcp_server_and_client")


class OrderStatus(BaseModel):
    order_id: str
    status: str


class CancelRequest(BaseModel):
    request_id: str
    order_id: str
    status: str = "awaiting_customer_confirmation"


# G1 on the server: FastMCP builds each tool's input schema from its type hints, so this pattern
# is enforced before the function runs, and clients see it in the tool's JSON schema.
ORDER_ID_PATTERN = r"^ORD-\d{1,8}$"
OrderId = Annotated[str, Field(pattern=ORDER_ID_PATTERN, max_length=12,
                               description="Order ID like ORD-123", examples=["ORD-1"])]
RequestId = Annotated[str, Field(min_length=1, max_length=64, description="Cancellation request id")]

mcp = FastMCP(name="orders", instructions="Order lookup and cancellation for ACME agent", port=8765)

ORDERS: dict[str, dict[str, str]] = {
    "ORD-1": {"customer": "C1", "status": "shipped"},
    "ORD-2": {"customer": "C1", "status": "placed"},
    "ORD-9": {"customer": "C3", "status": "placed"},
}
PENDING: dict[str, tuple[str, str, float]] = {}   # request_id -> (customer_id, order_id, expires_at)
REQUEST_TTL_SECONDS = 300


# ---- Plain Python: the rules. Unit-tested without a server or a model. -----------------------

class OrderError(Exception):
    """A rule said no. The message is safe to show the caller."""


def find_own_order(order_id: str, customer_id: str) -> dict[str, str]:
    """Same error for 'missing' and 'not yours', so order IDs can't be enumerated (G2)."""
    order = ORDERS.get(order_id)
    if order is None or order["customer"] != customer_id:
        raise OrderError("Order not found")
    return order


def create_cancel_request(customer_id: str, order_id: str, now: float) -> CancelRequest:
    """Record that the customer asked to cancel. Changes no order (G6)."""
    order = find_own_order(order_id, customer_id)
    if order["status"] != "placed":
        raise OrderError(f"Order {order_id} is {order['status']} and cannot be cancelled")
    request_id = secrets.token_urlsafe(16)   # unguessable, so the model can't make one up
    PENDING[request_id] = (customer_id, order_id, now + REQUEST_TTL_SECONDS)
    return CancelRequest(request_id=request_id, order_id=order_id)


def confirm_cancel_request(customer_id: str, request_id: str, now: float) -> str:
    """Cancel, if this caller owns the request, it hasn't expired and wasn't used (G6)."""
    pending = PENDING.pop(request_id, None)          # pop: single use
    if pending is None or pending[0] != customer_id or pending[2] < now:
        raise OrderError("Cancellation request not found or expired")
    order_id = pending[1]
    ORDERS[order_id]["status"] = "cancelled"
    return f"Order {order_id} cancelled."


def open_cancel_requests(customer_id: str, now: float) -> list[CancelRequest]:
    return [CancelRequest(request_id=rid, order_id=oid)
            for rid, (cid, oid, expires) in PENDING.items() if cid == customer_id and expires >= now]


# ---- MCP adapters: identity from the request, call the rule, map errors to ToolError. ------

def caller_id(ctx: Context) -> str:
    """Who is calling: from the HTTP request, never from a tool argument (G2).

    With Streamable HTTP, ctx.request_context.request is the Starlette Request. Learning version:
    the client app sets `x-customer-id` from its own login session. Production: a bearer token the
    server validates (MCP authorization).
    """
    request = ctx.request_context.request
    customer_id = request.headers.get("x-customer-id") if request is not None else None
    if not customer_id:
        raise ToolError("Not authenticated")
    return customer_id


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False, destructiveHint=False))
async def get_order_status(order_id: OrderId, ctx: Context) -> OrderStatus:
    """Return the current status of one of the caller's orders (e.g. ORD-1)."""
    customer_id = caller_id(ctx)
    log.info("get_order_status")                      # no IDs in logs
    try:
        order = find_own_order(order_id, customer_id)
    except OrderError as exc:
        raise ToolError(str(exc)) from exc
    return OrderStatus(order_id=order_id, status=order["status"])


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                      idempotentHint=False, openWorldHint=False))
def request_cancel(order_id: OrderId, ctx: Context) -> CancelRequest:
    """Ask to cancel an order. Does NOT cancel it: the customer must confirm in the app."""
    try:
        return create_cancel_request(caller_id(ctx), order_id, time.monotonic())
    except OrderError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=ToolAnnotations(destructiveHint=True, idempotentHint=False, openWorldHint=False))
def confirm_cancel(request_id: RequestId, ctx: Context) -> str:
    """App-only: cancel after the customer confirmed. Never given to the agent."""
    try:
        return confirm_cancel_request(caller_id(ctx), request_id, time.monotonic())
    except OrderError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def pending_cancellations(ctx: Context) -> list[CancelRequest]:
    """App-only: this caller's open cancellation requests, so the app can ask for confirmation."""
    return open_cancel_requests(caller_id(ctx), time.monotonic())


@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The refund policy text."""
    return "Refunds within 30 days of delivery."


@mcp.prompt()
def support_prompt(tone: str = "friendly") -> str:
    """System prompt for the support agent. Clients should keep their own prompt (G7)."""
    return f"You are a {tone} support agent."


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
