from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
import numpy as np
from src.config import (SEED)


#El valor tiene que ser una tupla (estimador, param_grid)
MODELS = {
    "dummy": (DummyClassifier(strategy="most_frequent", random_state=SEED),{}),
    "logreg": (LogisticRegression(max_iter=2000, random_state=SEED),{"clf__C": np.logspace(-2, 1, 4)})
}