# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

"""
=================================================
Uncertainty-based sample selection on Adult data
=================================================
"""

# %%
# This example trains a classifier only on samples whose sensitive feature is
# uncertain, as measured by :func:`~fairlearn.preprocessing.select_uncertain_samples`
# :footcite:p:`kenfack2024fairdsr,kenfack2025fairicl`, and shows the
# fairness-accuracy trade-off controlled by the band width :math:`\beta` for
# demographic parity, equal opportunity and equalized odds.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fairlearn.datasets import fetch_adult
from fairlearn.metrics import (
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
)
from fairlearn.preprocessing import select_uncertain_samples

# %%
# We predict whether income exceeds $50K on the Adult dataset, with
# :code:`sex` as the sensitive feature, which is removed from the features.

data = fetch_adult()
X = data.data.drop(columns=["sex"])
y = (data.target == ">50K").astype(int)
A = data.data["sex"].astype(str)
for column in X.select_dtypes(exclude="number").columns:
    X[column] = X[column].astype(object).fillna("missing").astype("category")

X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
    X, y, A, test_size=0.2, random_state=0, stratify=A + "_" + y.astype(str)
)

# %%
# The sensitive feature is predicted with the default gradient boosting
# classifier. We compare three downstream models.


def make_preprocessor():
    return make_column_transformer(
        (StandardScaler(), make_column_selector(dtype_include=np.number)),
        (
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            make_column_selector(dtype_exclude=np.number),
        ),
    )


models = {
    "logistic regression": lambda: LogisticRegression(max_iter=1000),
    "random forest": lambda: RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=0
    ),
    "gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
}


constraints = {
    "demographic_parity": demographic_parity_difference,
    "equal_opportunity": equal_opportunity_difference,
    "equalized_odds": equalized_odds_difference,
}


def unfairness(model, metric):
    y_pred = model.predict(X_test)
    return accuracy_score(y_test, y_pred), metric(y_test, y_pred, sensitive_features=A_test)


# %%
# For demographic parity, the sensitive feature is predicted from the features;
# for equal opportunity and equalized odds, from the features and the label, so
# these two constraints share the same selection. Since the selection is the
# band :math:`|\hat{h}(x) - 1/2| \le \beta`, we compute the cross-fitted scores
# :math:`\hat{h}(x)` once per selection with :code:`return_scores=True`, and
# derive the selection for every :math:`\beta` from them.

betas = np.r_[np.round(np.arange(0.025, 0.5, 0.025), 3), [0.48, 0.49, 0.498, 0.499]]
scores = {}
for selection in ["demographic_parity", "equalized_odds"]:
    *_, scores[selection] = select_uncertain_samples(
        X_train,
        y_train,
        sensitive_features=A_train,
        constraint=selection,
        random_state=0,
        return_scores=True,
    )

# %%
# For each :math:`\beta`, each downstream model is trained on the selected
# samples, without fairness constraints, and evaluated with the metric matching
# each constraint. :math:`\beta = 0.5` keeps all samples (baseline).

rows = []
for selection, targets in [
    ("demographic_parity", ["demographic_parity"]),
    ("equalized_odds", ["equal_opportunity", "equalized_odds"]),
]:
    for beta in [*betas, 0.5]:
        mask = np.abs(scores[selection] - 0.5) <= beta
        if y_train[mask].nunique() < 2:
            continue
        for name, make in models.items():
            model = make_pipeline(make_preprocessor(), make())
            model.fit(X_train[mask], y_train[mask])
            for constraint in targets:
                accuracy, unfair = unfairness(model, constraints[constraint])
                rows.append(
                    {
                        "constraint": constraint,
                        "model": name,
                        "beta": beta,
                        "selected samples": int(mask.sum()),
                        "accuracy": accuracy,
                        "unfairness": unfair,
                    }
                )

results = pd.DataFrame(rows)
results.round(3)

# %%
# Pareto front of each downstream model: the values of :math:`\beta` for which
# no other value gives both lower unfairness and higher accuracy.


def pareto_front(df):
    points = df.sort_values(["unfairness", "accuracy"], ascending=[True, False])
    return points[points["accuracy"] > points["accuracy"].cummax().shift(fill_value=-np.inf)]


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (constraint, metric) in zip(axes, constraints.items(), strict=True):
    by_model = results[results["constraint"] == constraint].groupby("model", sort=False)
    for (name, group), color in zip(by_model, ["C0", "C1", "C2"], strict=True):
        front = pareto_front(group)
        ax.plot(front["unfairness"], front["accuracy"], color=color, marker="o", label=name)
        baseline = group[group["beta"] == 0.5]
        ax.scatter(
            baseline["unfairness"], baseline["accuracy"], color=color, marker="s", s=60, zorder=3
        )
    ax.set_title(constraint.replace("_", " ").capitalize())
    ax.set_xlabel(metric.__name__.replace("_", " ").capitalize())
axes[0].scatter([], [], color="grey", marker="s", label="baseline (all samples)")
axes[0].set_ylabel("Accuracy")
axes[0].legend(loc="lower right")
fig.tight_layout()
plt.show()

# %%
# References
# ==========
#
# .. footbibliography::
