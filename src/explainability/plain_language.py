"""Plain-language explanation template for flagged customers."""

from __future__ import annotations

TEMPLATE = (
    "Customer {customer_id} is flagged as {risk_level} churn risk "
    "(probability {prob:.0%}). Key drivers: {drivers}. "
    "Recommended action: {action}."
)


def explain_customer(customer_id, prob: float, top_features: list[str]) -> str:
    risk_level = "high" if prob >= 0.7 else "medium" if prob >= 0.4 else "low"
    drivers = ", ".join(top_features[:3]) if top_features else "no dominant drivers"
    if risk_level == "high":
        action = "prioritize for retention offer"
    elif risk_level == "medium":
        action = "monitor and send re-engagement email"
    else:
        action = "no action needed"
    return TEMPLATE.format(customer_id=customer_id, risk_level=risk_level, prob=prob, drivers=drivers, action=action)