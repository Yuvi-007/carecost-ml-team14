"""CareCost prediction app:  streamlit run app/app.py"""
import json
import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.premium import DEMO_MEMBER, assess  # noqa: E402

REGIONS = ["North", "South", "East", "West", "Central", "North-East"]
DEDUCTIBLES = [0, 10000, 25000, 50000]


@st.cache_resource
def load():
    models = ROOT / "models"
    return (joblib.load(models / "claim_model.joblib"),
            joblib.load(models / "hospitalised_model.joblib"),
            json.loads((models / "final.json").read_text()))


def pick(label, options, default):
    return st.selectbox(label, options, index=options.index(default))


st.set_page_config(page_title="CareCost", layout="wide")
st.title("CareCost: claim and hospitalisation risk")
st.caption("The form opens on the demo member: age 52, smoker, BMI 33, two chronic conditions.")
claim_model, risk_model, final = load()
d = DEMO_MEMBER
results = st.container()  # shown above the form, filled in after it is read

with st.form("member"):
    a, b, c, e = st.columns(4)
    with a:
        age = st.number_input("Age", 18, 65, d["age"])
        sex = pick("Sex", ["M", "F"], d["sex"])
        children = st.number_input("Children", 0, 4, d["children"])
        income = st.number_input("Income (Rs lakh a year)", 1.0, 100.0, d["income_lakh"])
    with b:
        knows_bmi = st.checkbox("BMI is known", True)
        bmi = st.number_input("BMI", 12.0, 45.0, d["bmi"])
        smoker = pick("Smoker", ["yes", "no"], d["smoker"])
        alcohol = pick("Alcohol", ["Never", "Occasional", "Regular"], d["alcohol"])
    with c:
        chronic = st.number_input("Chronic conditions", 0, 4, d["chronic_conditions"])
        prior = st.number_input("Prior claims", 0, 5, d["prior_claims"])
        exercise = st.slider("Exercise days a week", 0, 7, d["exercise_days_wk"])
        occupation = pick("Occupation", ["Desk", "Field", "Manual"], d["occupation"])
    with e:
        region = pick("Region", REGIONS, d["region"])
        tier = pick("City tier", [1, 2, 3], d["city_tier"])
        policy = pick("Policy", ["Basic", "Silver", "Gold"], d["policy_type"])
        deductible = pick("Deductible (Rs)", DEDUCTIBLES, d["deductible_inr"])
    f, g = st.columns(2)
    expenses = f.slider("Running costs, % of claim (assumption)", 0, 40, 15) / 100
    margin = g.slider("Margin, % of claim (assumption)", 0, 40, 10) / 100
    st.form_submit_button("Predict", type="primary")

member = {
    "age": age, "sex": sex, "bmi": bmi if knows_bmi else float("nan"), "children": children,
    "smoker": smoker, "region": region, "city_tier": tier, "occupation": occupation,
    "exercise_days_wk": exercise, "alcohol": alcohol, "chronic_conditions": chronic,
    "policy_type": policy, "deductible_inr": deductible, "prior_claims": prior,
    "income_lakh": income,
}
result = assess(member, claim_model, risk_model, expenses, margin)
shown = result if smoker == "yes" else result.iloc[:1]
base = shown.iloc[0]

with results:
    for name, row in shown.iterrows():
        st.subheader(name)
        x, y, z = st.columns(3)
        first = name == shown.index[0]
        claim, risk, premium = row
        x.metric("Predicted claim this year", f"Rs {claim * 1000:,.0f}",
                 None if first else f"{(claim - base.iloc[0]) * 1000:,.0f}", delta_color="inverse")
        y.metric("Hospitalisation risk", f"{risk:.1%}",
                 None if first else f"{(risk - base.iloc[1]) * 100:.1f} points", delta_color="inverse")
        z.metric("Suggested yearly premium", f"Rs {premium * 1000:,.0f}",
                 None if first else f"{(premium - base.iloc[2]) * 1000:,.0f}", delta_color="inverse")
        flagged = risk >= final["threshold"]
        st.write(("Offer wellness outreach" if flagged else "No outreach flag")
                 + f" (cut-off {final['threshold']:.1%}).")

    if smoker == "yes":
        st.info("The second row compares this member with a similar non-smoker. The model learnt it "
                "from past members, so it does not prove how far one person's costs fall after quitting.")
