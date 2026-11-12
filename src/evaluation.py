import json
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, recall_score
from sklearn.ensemble import StackingClassifier


from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from src.models import BASE_MODELS, STACKING_MODELS, ENSEMBLE_MODELS

from src.config import (
    N_FOLDS, SEED
)
from src.preprocessing import PREPROCESSINGS


SCORING = {"f1_macro": "f1_macro",
            "balanced_accuracy": "balanced_accuracy",
            "recall_alto": make_scorer(recall_score, labels=[2], average="macro")}

REFIT = "f1_macro"


def get_cv(n_splits = N_FOLDS, random_state=SEED):
    return StratifiedKFold(n_splits = n_splits, shuffle=True, random_state = random_state)


def build_pipeline(receta, estimador):
    """
    Monta el Pipeline plano pre -> impute -> balance -> post -> clean -> clf, sin ajustar.

    receta: una entrada de PREPROCESSINGS, {"pre": ColumnTransformer, "balance": None | "class_weight" | sampler}
    estimador: el modelo sin ajustar
    """
    # copias para no modificar los objetos de PREPROCESSINGS ni de MODELS
    pre = clone(receta['pre'])
    clf = clone(estimador)

    # Imputación con todas las columnas, después de "pre"
    impute = receta.get("impute")
    paso_impute = clone(impute)

    # Paso de balanceo según la receta
    balance = receta["balance"]

    if balance is None:
        paso_balance = "passthrough"

    elif balance == "class_weight":
        params = clf.get_params()

        if "class_weight" in params:
            clf.set_params(class_weight="balanced")

        elif isinstance(clf, StackingClassifier):
            anidados = [p for p in params if p.endswith("__class_weight") and p.count("__") == 1]
            clf.set_params(**{p: "balanced" for p in anidados})

        else:
            raise ValueError(f"{type(clf).__name__} no admite class_weight")
        paso_balance = "passthrough"

    else:
        # Cualquier otra cosa se trata como un sampler de imblearn, como SMOTENC
        paso_balance = clone(balance)

    # Paso posterior al balanceo (solo lo usan recetas como SMOTE-NC)
    post = receta.get("post")
    paso_post = "passthrough" if post is None else clone(post)

    # Limpieza tras el balanceo (por ejemplo NCR)
    clean = receta.get("clean")
    paso_clean = "passthrough" if clean is None else clone(clean)

    # Pipeline plano de imblearn
    return ImbPipeline([
        ("pre", pre),
        ("impute", paso_impute),
        ("balance", paso_balance),
        ("post", paso_post),
        ("clean", paso_clean),
        ("clf", clf),
    ])


def run_pair(nombre_modelo, nombre_receta, X, y, ensemble = False):
    """
    Ajusta una pareja (modelo, receta) con GridSearchCV y devuelve
    un DataFrame con una fila por fold de la mejor configuración.
    """

    if not ensemble:
        estimador, grid = BASE_MODELS[nombre_modelo]
    else:
        estimador, grid = ENSEMBLE_MODELS[nombre_modelo]

    receta = PREPROCESSINGS[nombre_receta]
    pipe = build_pipeline(receta, estimador)

    search = GridSearchCV(pipe, grid, scoring=SCORING, refit=REFIT, cv=get_cv(), n_jobs=-1)
    search.fit(X, y)

    mejor = search.best_index_
    res = search.cv_results_

    filas = []
    for k in range(search.n_splits_):
        fila = {
            "modelo": nombre_modelo,
            "receta": nombre_receta,
            "fold": k,
            "best_params": json.dumps(search.best_params_, default=str),
            "fit_time": res["mean_fit_time"][mejor],
        }
        for metrica in SCORING:
            fila[metrica] = res[f"split{k}_test_{metrica}"][mejor]
        filas.append(fila)

    return pd.DataFrame(filas)


def run_experiment(modelos, recetas, X, y, ruta, ensemble = False):
    """
    Ejecuta todas las parejas (modelo, receta) y guarda los resultados en formato largo.
    Si el CSV ya existe, se salta las parejas que ya están calculadas.
    """
    ruta = Path(ruta)
    if ruta.exists():
        resultados = pd.read_csv(ruta)
    else:
        resultados = pd.DataFrame()

    for nombre_modelo in modelos:
        for nombre_receta in recetas:
            # está hecha esta pareja?
            if not resultados.empty:
                hecha = ((resultados['modelo'] == nombre_modelo) & (resultados['receta'] == nombre_receta)).any()
                if hecha:
                    continue

            # ejecutarla, y si no es aplicable, avisar y seguir
            try:
                df = run_pair(nombre_modelo, nombre_receta, X, y, ensemble=ensemble)
            except ValueError as e:
                print(f"Saltada {nombre_modelo} x {nombre_receta}: {e}")
                continue

            resultados = pd.concat([resultados, df], ignore_index=True)

        # Guardar al terminar cada modelo
        ruta.parent.mkdir(parents=True, exist_ok=True)
        resultados.to_csv(ruta, index=False)

    return resultados


## PENDIENTE: EVALUACION SOBRE TEST