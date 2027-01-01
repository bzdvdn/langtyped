# Northstar Refund Policy (v2026.01)

Refunds are available within **30 days of delivery** for delivered orders.
Orders that are still in transit are not eligible for a refund yet; ask the
customer to return once the carrier confirms delivery.

Refunds at or below **$200.00** are approved automatically by the support
assistant and reserved in the refund ledger immediately.

Refunds above **$200.00** require **manager approval**. The approval request
binds the exact decision (order, amount, currency and policy version) and
expires after **15 minutes**. Stale or expired approvals are never applied;
the customer must ask again so a fresh decision can be made.

Every approved refund uses the stable business idempotency key
`refund:<order_id>`. Asking about the same order in another session or after a
policy version bump returns the same key and never creates a second refund.
