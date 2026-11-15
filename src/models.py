from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
import numpy as np
from src.config import SEED


#El valor tiene que ser una tupla (estimador, param_grid)
#el logreg estaba de ejemplo, cambia los params y el grid
BASE_MODELS = {
    "logreg": (LogisticRegression(solver="saga", max_iter=2000, random_state=SEED), #saga es el unico solver que permite l1 y elasticnet
        [
            {
                "clf__C": np.logspace(-2, 1, 10),
                "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],  # 0 equivale a l2 y 1 equivale a l1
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
                                "clf__gamma": ["scale", "auto"],}),
}

# Hiperparámetros ganadores de cada componente en la receta "base" (results/base_models.csv y results/ensambles.csv)
STACKING_MODELS = [
    ("logreg", LogisticRegression(solver="saga", C=0.046, l1_ratio=0.0, max_iter=2000, random_state=SEED)),
    ("rf", RandomForestClassifier(n_estimators=300, max_depth=None, max_features=0.75, min_samples_leaf=3, random_state=SEED)),
    ("ada", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2, random_state=SEED),
                               n_estimators=1000, learning_rate=0.2, random_state=SEED)),
    ("lgbm", LGBMClassifier(n_estimators=600, learning_rate=0.1, num_leaves=2, min_child_samples=30,
                            colsample_bytree=1.0, random_state=SEED, verbose=-1, n_jobs=1)),
    ("svm", SVC(C=0.046, kernel="linear", gamma="scale", random_state=SEED)),
]

ENSEMBLE_MODELS = {
    "random_forest" : (RandomForestClassifier(n_estimators = 300, random_state=SEED), {"clf__max_depth": [6, 10, 14, None],
                                                                                        "clf__min_samples_leaf": [1, 3, 5, 10],
                                                                                        "clf__max_features": ["sqrt", 0.5, 0.75, None]}),
    "extra_trees": (ExtraTreesClassifier(n_estimators=300, random_state=SEED), {"clf__max_depth": [6, 10, 14, None],
                                                                                "clf__min_samples_leaf": [1, 3, 5, 10],
                                                                                "clf__max_features": ["sqrt", 0.5, 0.75, None]}),
    "adaboost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED), {"clf__n_estimators": [200, 500, 1000],
                                                                                                                "clf__learning_rate": [0.1, 0.2, 0.5, 1.0],
                                                                                                                "clf__estimator__max_depth": [1, 2, 3, 4]}),
    "lightgbm": (LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1), {"clf__n_estimators": [100, 300, 600, 1000],
                                                                            "clf__learning_rate": [0.01, 0.03, 0.1],
                                                                            "clf__num_leaves": [2, 4, 8],
                                                                            "clf__min_child_samples": [10, 30, 60],
                                                                            "clf__colsample_bytree": [0.5, 1.0]}),
    "stacking": (StackingClassifier(STACKING_MODELS, final_estimator=LogisticRegression(max_iter=3000, random_state=SEED), cv=5), 
                                    {"clf__final_estimator__C": [0.1, 1, 10]})
}