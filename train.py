"""Rebuild every result in this repository:  python train.py

Tunes and cross-validates each model for both targets, picks the final models,
then writes results/, models/, results/submission.csv and the README tables.
"""
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # same numbers on every run

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src import evaluate as ev
from src import plots
from src.config import CLF_TARGET, ID, MODELS, N_JOBS, REG_TARGET, RESULTS, ROOT, SEED
from src.data import load_test, load_train
from src.models import classifiers, regressors
from src.premium import DEMO_MEMBER, assess

BLEND = {"claim": ["Elastic Net (log)", "XGBoost", "ANN (MLP)"],
         "hospitalised": ["Logistic regression", "XGBoost", "ANN (MLP)"]}


def eda_summary(X, claim, hosp):
    """The numbers quoted in the README's insights."""
    smoker, obese = X.smoker == "yes", X.bmi >= 30
    return pd.Series({
        "rows": len(X),
        "bmi_missing": X.bmi.isna().sum(),
        "bmi_below_12": (X.bmi < 12).sum(),
        "claim_mean": claim.mean(), "claim_median": claim.median(), "claim_max": claim.max(),
        "claim_skew": claim.skew(), "log_claim_skew": np.log(claim).skew(),
        "top_1pct_share_of_claims": claim.nlargest(len(claim) // 100).sum() / claim.sum(),
        "hospitalised_rate": hosp.mean(),
        "mean_claim_smoker_obese": claim[smoker & obese].mean(),
        "mean_claim_smoker_not_obese": claim[smoker & ~obese].mean(),
        "mean_claim_nonsmoker_obese": claim[~smoker & obese].mean(),
        "mean_claim_neither": claim[~smoker & ~obese].mean(),
        "hosp_rate_smoker_obese": hosp[smoker & obese].mean(),
        "hosp_rate_neither": hosp[~smoker & ~obese].mean(),
        "mean_claim_chronic_0": claim[X.chronic_conditions == 0].mean(),
        "mean_claim_chronic_2plus": claim[X.chronic_conditions >= 2].mean(),
        "hosp_rate_no_exercise": hosp[X.exercise_days_wk == 0].mean(),
        "hosp_rate_exercise_6_7": hosp[X.exercise_days_wk >= 6].mean(),
        "corr_age_log_claim": X.age.corr(np.log(claim)),
        "corr_income_claim": X.income_lakh.corr(claim),
    }, name="value").rename_axis("measure")


def run_target(name, models, X, y, hosp, classify, scoring):
    """Tune, cross-validate and compare all models for one target."""
    rows, oofs, tuned, params = {}, {}, {}, {}
    for label, (pipe, space) in models.items():
        tuned[label], params[label] = ev.tune(pipe, space, X, y, hosp, scoring)
        oofs[label], fold_rows = ev.cross_validate(tuned[label], X, y, hosp, classify)
        rows[label] = ev.summarise(fold_rows)
        print(f"  {name:13s} {label:26s} {rows[label][scoring_key(classify)]:.4f}", flush=True)

    members = [(m, tuned[m]) for m in BLEND[name]]
    tuned["Blend"] = (VotingClassifier(members, voting="soft") if classify
                      else VotingRegressor(members))
    oofs["Blend"] = np.mean([oofs[m] for m in BLEND[name]], axis=0)
    rows["Blend"] = ev.summarise(ev.fold_metrics(oofs["Blend"], y, hosp, classify))
    params["Blend"] = {"equal_weights_of": BLEND[name]}

    table = pd.DataFrame(rows).T.rename_axis("Model")
    table = table.sort_values(scoring_key(classify), ascending=False)
    return table, oofs, tuned, params


def scoring_key(classify):
    return "ROC_AUC" if classify else "R2"


def group_report(X, claim, hosp, claim_oof, prob_oof, threshold):
    """Out-of-fold errors by group, for error analysis and fairness."""
    bands = pd.cut(X.age, [17, 35, 50, 65], labels=["18-35", "36-50", "51-65"])
    obese = np.where(X.bmi >= 30, "obese", "not obese")
    groups = {"sex": X.sex, "age": bands, "region": X.region, "smoker": X.smoker,
              "smoker x obese": X.smoker + " / " + obese,
              "chronic conditions": X.chronic_conditions.clip(upper=3).astype(str)}
    rows = []
    for group, values in groups.items():
        for level in sorted(pd.Series(values).astype(str).unique()):
            m = (pd.Series(values).astype(str) == level).to_numpy()
            flag, actual = prob_oof[m] >= threshold, hosp[m] == 1
            rows.append({"group": group, "level": level, "members": m.sum(),
                         "actual_claim": claim[m].mean(), "predicted_claim": claim_oof[m].mean(),
                         "MAE": np.abs(claim[m] - claim_oof[m]).mean(),
                         "hospitalised_rate": actual.mean(), "mean_risk": prob_oof[m].mean(),
                         "flagged_rate": flag.mean(), "recall": flag[actual].mean()})
    return pd.DataFrame(rows).set_index("group")


def importances(reg, clf, X, claim, hosp):
    """Permutation importance of the raw columns on a 25% holdout."""
    tr, va = train_test_split(np.arange(len(X)), test_size=0.25, stratify=hosp, random_state=SEED)
    out = {}
    for name, model, y, scoring in ((REG_TARGET, reg, claim, "r2"), (CLF_TARGET, clf, hosp, "roc_auc")):
        fitted = model.fit(X.iloc[tr], y.iloc[tr])
        result = permutation_importance(fitted, X.iloc[va], y.iloc[va], scoring=scoring,
                                        n_repeats=20, random_state=SEED, n_jobs=N_JOBS)
        out[name] = pd.Series(result.importances_mean, index=X.columns)
    return pd.DataFrame(out).sort_values(REG_TARGET, ascending=False).rename_axis("feature")


def family_details(reg_models, clf_models, X, claim, hosp):
    """Fit each family on all rows for OOB scores, stopping points and figures."""
    reg = {n: reg_models[n].fit(X, claim).named_steps["model"].regressor_
           for n in ("Elastic Net (log)", "Decision tree", "Bagging", "Random forest", "XGBoost", "ANN (MLP)")}
    clf = {n: clf_models[n].fit(X, hosp).named_steps["model"]
           for n in ("Logistic regression", "Decision tree", "Bagging", "Random forest", "XGBoost", "ANN (MLP)")}
    names = reg_models["XGBoost"].named_steps["prep"].named_steps["columns"].get_feature_names_out()

    oob = pd.DataFrame({n: {
        "claim_target": "log" if reg_models[n].named_steps["model"].log else "raw",
        "claim_oob_r2": reg[n].oob_score_,
        "hospitalised_oob_auc": roc_auc_score(hosp, clf[n].oob_decision_function_[:, 1]),
    } for n in ("Bagging", "Random forest")}).T.rename_axis("Model")
    oob.to_csv(RESULTS / "oob_scores.csv")
    stops = pd.DataFrame({"claim": {"XGBoost trees": reg["XGBoost"].best_rounds_,
                                    "ANN epochs": reg["ANN (MLP)"].best_epoch_},
                          "hospitalised": {"XGBoost trees": clf["XGBoost"].best_rounds_,
                                           "ANN epochs": clf["ANN (MLP)"].best_epoch_}})
    stops.rename_axis("stopped_at").to_csv(RESULTS / "early_stopping.csv")
    pd.DataFrame({"log_claim_coefficient": pd.Series(reg["Elastic Net (log)"].coef_, names),
                  "hospitalised_odds_ratio": pd.Series(np.exp(clf["Logistic regression"].coef_[0]), names),
                  }).round(4).rename_axis("feature").to_csv(RESULTS / "coefficients.csv")

    plots.save(plots.tree(reg["Decision tree"], names, "Claim tree, top splits (numeric inputs are standardised)"), "tree_claim")
    plots.save(plots.tree(clf["Decision tree"], names, "Hospitalisation tree, top splits (numeric inputs are standardised)",
                          ["no", "yes"]), "tree_hospitalised")
    plots.save(plots.learning_curves([
        ("XGBoost: claim", reg["XGBoost"], reg["XGBoost"].best_rounds_, "RMSE (model target)"),
        ("XGBoost: hospitalised", clf["XGBoost"], clf["XGBoost"].best_rounds_, "Log loss")], "Trees"), "xgboost_early_stopping")
    plots.save(plots.learning_curves([
        ("ANN: claim", reg["ANN (MLP)"], reg["ANN (MLP)"].best_epoch_, "MSE (log claim)"),
        ("ANN: hospitalised", clf["ANN (MLP)"], clf["ANN (MLP)"].best_epoch_, "Log loss")], "Epoch"), "ann_learning_curves")
    for label, models in (("claim", reg), ("hospitalised", clf)):
        top = pd.Series(models["Random forest"].feature_importances_, names).nlargest(12)
        plots.save(plots.bars(top, f"Random forest importance: {label}", "Impurity importance"), f"rf_importance_{label}")
    return oob, stops


def markdown(table, metrics, digits):
    lines = ["| Model | " + " | ".join(m.replace("ROC_AUC", "ROC-AUC").replace("R2", "R²") for m in metrics) + " |",
             "|---" * (len(metrics) + 1) + "|"]
    for name, row in table.iterrows():
        cells = [f"{row[m]:.{digits[m]}f} ± {row[m + '_std']:.{digits[m]}f}" for m in metrics]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(blocks):
    path = ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    for key, block in blocks.items():
        start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
        if start in text:
            head, rest = text.split(start, 1)
            text = head + start + "\n" + block + "\n" + end + rest.split(end, 1)[1]
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    ev.quiet()
    for folder in (RESULTS, MODELS):
        folder.mkdir(exist_ok=True)
    X, claim, hosp = load_train()
    eda_summary(X, claim, hosp).round(4).to_csv(RESULTS / "eda_summary.csv")
    plots.save(plots.target_skew(claim), "target_skew")
    plots.save(plots.smoker_bmi(X, claim), "smoker_bmi")

    print("Tuning and cross-validating")
    reg_table, reg_oof, reg_models, reg_params = run_target(
        "claim", regressors(), X, claim, hosp, False, "r2")
    clf_table, clf_oof, clf_models, clf_params = run_target(
        "hospitalised", classifiers(), X, hosp, hosp, True, "roc_auc")

    best_reg, best_clf = reg_table.index[0], clf_table.index[0]
    reg, clf = reg_models[best_reg], clf_models[best_clf]
    claim_oof, prob_oof = reg_oof[best_reg], clf_oof[best_clf]
    threshold, grid, f2 = ev.choose_threshold(hosp, prob_oof)
    at_cut = ev.classification_metrics(hosp, prob_oof, threshold)
    score = ev.leaderboard_score(reg_table.R2.iloc[0], clf_table.ROC_AUC.iloc[0])

    reg_table.round(4).to_csv(RESULTS / "model_comparison_claim.csv")
    clf_table.round(4).to_csv(RESULTS / "model_comparison_hospitalised.csv")
    (RESULTS / "best_params.json").write_text(
        json.dumps({"claim": reg_params, "hospitalised": clf_params}, indent=2, default=float))
    groups = group_report(X, claim, hosp, claim_oof, prob_oof, threshold)
    groups.round(3).to_csv(RESULTS / "group_errors.csv")

    plots.save(plots.residuals(claim, claim_oof), "residuals")
    plots.save(plots.roc([(m, clf_oof[m], clf_table.ROC_AUC[m]) for m in clf_table.index], hosp), "roc")
    plots.save(plots.confusion(hosp, prob_oof, threshold), "confusion_matrix")
    plots.save(plots.threshold_curve(grid, f2, threshold), "threshold")

    print("Explaining and fitting the final models")
    imp = importances(reg, clf, X, claim, hosp)
    imp.round(4).to_csv(RESULTS / "permutation_importance.csv")
    plots.save(plots.bars(imp[REG_TARGET], "Claim model: loss in R² when a column is shuffled",
                          "Drop in R²"), "importance_claim")
    plots.save(plots.bars(imp[CLF_TARGET], "Hospitalisation model: loss in AUC when shuffled",
                          "Drop in ROC-AUC"), "importance_hospitalised")

    oob, stops = family_details(reg_models, clf_models, X, claim, hosp)
    reg.fit(X, claim)
    clf.fit(X, hosp)
    joblib.dump(reg, MODELS / "claim_model.joblib", compress=3)
    joblib.dump(clf, MODELS / "hospitalised_model.joblib", compress=3)

    ids, X_test = load_test()
    submission = pd.DataFrame({ID: ids, REG_TARGET: reg.predict(X_test).round(3),
                               CLF_TARGET: clf.predict_proba(X_test)[:, 1].round(6)})
    assert len(submission) == 1500 and submission.notna().all().all()
    submission.to_csv(RESULTS / "submission.csv", index=False)

    demo = assess(DEMO_MEMBER, reg, clf)
    demo.round(3).to_csv(RESULTS / "demo_member.csv")
    final = {"claim_model": best_reg, "hospitalised_model": best_clf, "threshold": threshold,
             "cv_r2": reg_table.R2.iloc[0], "cv_auc": clf_table.ROC_AUC.iloc[0],
             "cv_leaderboard_score": score, **{f"oof_{k.lower()}": v for k, v in at_cut.items()},
             "flagged_share": float((prob_oof >= threshold).mean())}
    (MODELS / "final.json").write_text(json.dumps(final, indent=2, default=float))

    update_readme({
        "oob": "\n".join(["| Model | Claim OOB R² (target used) | Hospitalised OOB ROC-AUC |", "|---|---|---|"]
                         + [f"| {n} | {r.claim_oob_r2:.3f} ({r.claim_target}) | {r.hospitalised_oob_auc:.3f} |"
                            for n, r in oob.iterrows()]),
        "stops": "\n".join(["| Stopped at | Claim | Hospitalised |", "|---|---|---|"]
                           + [f"| {n} | {r.claim} | {r.hospitalised} |" for n, r in stops.iterrows()]),
        "claim-table": markdown(reg_table, ["RMSE", "MAE", "R2"], {"RMSE": 1, "MAE": 1, "R2": 3}),
        "hosp-table": markdown(clf_table, ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"],
                               dict.fromkeys(["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"], 3)),
        "final": (f"- Claim model: **{best_reg}**, CV R² {final['cv_r2']:.3f}\n"
                  f"- Hospitalisation model: **{best_clf}**, CV ROC-AUC {final['cv_auc']:.3f}\n"
                  f"- Leaderboard formula on CV results: **{score:.1f}** (baseline 50.0, target 57.8)\n"
                  f"- Threshold {threshold:.3f}: recall {at_cut['Recall']:.3f}, precision "
                  f"{at_cut['Precision']:.3f}, {final['flagged_share']:.0%} of members flagged"),
    })
    print(json.dumps(final, indent=2, default=float))
    print(demo.round(3).to_string())


if __name__ == "__main__":
    with joblib.parallel_config("loky", idle_worker_timeout=3600):  # keep workers alive
        main()
