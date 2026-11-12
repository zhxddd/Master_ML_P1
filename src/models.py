from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from src.config import (SEED)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
#El valor tiene que ser una tupla (estimador, param_grid)
#el logreg estaba de ejemplo, cambia los params y el grid
BASE_MODELS = {
    "logreg": (LogisticRegression(solver="saga", max_iter=2000, random_state=SEED), #saga es el unico solver que permite l1 y elasticnet
        [
            {
                "clf__penalty": ["l1", "l2"],
                "clf__C": np.logspace(-2, 1, 10),
            },
            {
                "clf__penalty": ["elasticnet"],
                "clf__C": np.logspace(-2, 1, 10),
                "clf__l1_ratio": [0.5],  # 0 equivale a l2 y 1 equivale a l1
            },
        ],
    ),
    "decision_tree": (DecisionTreeClassifier(random_state=SEED), {"clf__max_depth": [10,20, None],
                                                                    "clf__min_samples_leaf": [1, 5,10],
                                                                    "clf__splitter": ["best"],
                                                                    "clf__criterion": ["gini", "entropy"],
                                                                    "clf__max_leaf_nodes": [None,10, 20],
                                                                    "clf__ccp_alpha": [0.0, 0.1, 0.2],
                                                                    }),
    "SVC": (SVC(random_state=SEED), {"clf__C": np.logspace(-2, 1, 10),
                                "clf__kernel": ["linear", "poly", "rbf", "sigmoid"],
                                "clf__gamma": ["scale", "auto"],
                                "clf__max_iter": [1000, 2000, 3000],}),
}

ENSEMBLE_MODELS = {
    "random_forest" : (RandomForestClassifier(n_estimators = 300, random_state=SEED), {"clf__max_depth": [10, None],
                                                                                    "clf__min_samples_leaf": [1, 5],
                                                                                    "clf__max_features": ["sqrt", 0.5, 0.75, None],})
}