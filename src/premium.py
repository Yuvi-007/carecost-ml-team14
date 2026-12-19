"""Stretch goal: turn a predicted claim into a yearly premium."""
import pandas as pd

EXPENSES = 0.15  # running costs, as a share of the expected claim (assumption)
MARGIN = 0.10    # profit and safety margin, as a share of the expected claim (assumption)


def premium_k(claim_k, expenses=EXPENSES, margin=MARGIN):
    """Yearly premium in thousand rupees."""
    return claim_k * (1 + expenses + margin)


def assess(member, claim_model, risk_model, expenses=EXPENSES, margin=MARGIN):
    """Claim, risk and premium for one member (dict), as they are and as a non-smoker."""
    cases = {"As entered": member, "Same person, non-smoker": {**member, "smoker": "no"}}
    rows = pd.DataFrame(list(cases.values()))
    claim = claim_model.predict(rows)
    risk = risk_model.predict_proba(rows)[:, 1]
    return pd.DataFrame({"Predicted claim (Rs thousand)": claim,
                         "Hospitalisation risk": risk,
                         "Suggested premium (Rs thousand)": premium_k(claim, expenses, margin)},
                        index=list(cases))


DEMO_MEMBER = {
    "age": 52, "sex": "M", "bmi": 33.0, "children": 2, "smoker": "yes", "region": "West",
    "city_tier": 1, "occupation": "Desk", "exercise_days_wk": 1, "alcohol": "Occasional",
    "chronic_conditions": 2, "policy_type": "Silver", "deductible_inr": 10000,
    "prior_claims": 1, "income_lakh": 9.0,
}
