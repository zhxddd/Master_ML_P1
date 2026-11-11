from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from src.config import (SEED)


#El valor tiene que ser una tupla (estimador, param_grid)
#el logreg estaba de ejemplo, cambia los params y el grid
BASE_MODELS = {
    "logreg": (LogisticRegression(max_iter=2000, random_state=SEED),{"clf__C": np.logspace(-2, 1, 4)})
}

ENSEMBLE_MODELS = {
    "random_forest" : (RandomForestClassifier(n_estimators = 300, random_state=SEED), {"clf__max_depth": [10, None],
                                                                                    "clf__min_samples_leaf": [1, 5],
                                                                                    "clf__max_features": ["sqrt", 0.5, 0.75, None],})
}