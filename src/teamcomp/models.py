"""The two models of the plan and the cumulative feature sets. ANALYSIS_PLAN.md, section 6."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from teamcomp.features import FEATURE_SETS

PENALTIES = [0.01, 0.1, 1, 10]


def logit():
    """Primary model. The penalty is searched inside the training data of each fold.

    Imputation, scaling and the logistic regression are refitted on the training part of every
    inner fold, so an inner validation fold never shapes the scale it is scored on (E50, T24).
    The search keeps the earlier selection rule: the same ordered grid, mean negative log loss over
    the same five inner folds (the old search used the sum, which picks the same penalty), the
    first penalty on a tie, and a refit on the whole training set. Inner folds are not grouped,
    because no founder belongs to two teams under any founder rule (checked on 2026-11-26).
    """
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    pipeline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)
    )
    return GridSearchCV(
        pipeline, {"logisticregression__C": PENALTIES}, cv=inner, scoring="neg_log_loss"
    )


def logit_fixed(penalty: float = 1.0):
    """The same model with a given penalty, for the many refits of the permutation test."""
    model = LogisticRegression(C=penalty, max_iter=2000)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def boosted(seed: int = 0):
    """Check model, with settings fixed in advance.

    The minimum child weight is XGBoost's default of 1. At 5 the trees almost never split on team
    size, a binary column with few teams of three or more in a training fold, because the
    hessian of a leaf with few teams stays under the threshold (review of 2026-11-23, E42).
    """
    return XGBClassifier(
        max_depth=2,
        n_estimators=200,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        eval_metric="logloss",
        n_jobs=1,
        random_state=seed,
    )


def columns_up_to(step: str, without: tuple[str, ...] = ()) -> list[str]:
    """All columns of the sets up to and including step, for example M3 = M0 + M1 + M2 + M3."""
    names = list(FEATURE_SETS)
    wanted = names[: names.index(step) + 1]
    return [c for name in wanted for c in FEATURE_SETS[name] if c not in without]
