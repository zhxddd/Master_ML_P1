from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, recall_score
from src.config import (
    N_INNER, N_OUTER, SEED
)

def get_outer_cv(n_splits = N_OUTER, random_state=SEED):
    return StratifiedKFold(n_splits = n_splits, shuffle=True, random_state = random_state)


def get_inner_cv(n_splits = N_INNER, random_state=SEED):
    return StratifiedKFold(n_splits = n_splits, shuffle=True, random_state = random_state)

def run_experiment():
    pass

SCORING = {"f1_macro": "f1_macro",
            "balanced_accuracy": "balanced_accuracy",
            "recall_alto": make_scorer(recall_score, labels=[2], average="macro")}

REFIT = "f1_macro"