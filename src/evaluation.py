import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, recall_score, f1_score, balanced_accuracy_score
from sklearn.ensemble import StackingClassifier


from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_predict
from src.models import BASE_MODELS, STACKING_MODELS, ENSEMBLE_MODELS

from src.config import (
    N_FOLDS, SEED, RESULTS_DIR
)
from src.preprocessing import PREPROCESSINGS


SCORING = {"f1_macro": "f1_macro",
            "balanced_accuracy": "balanced_accuracy",
            "recall_alto": make_scorer(recall_score, labels=[2], average="macro")}

REFIT = "f1_macro"

# Un solo diccionario para buscar cualquier modelo por nombre
MODELS = {**BASE_MODELS, **ENSEMBLE_MODELS}


def get_cv(n_splits = N_FOLDS, random_state=SEED):
    return StratifiedKFold(n_splits = n_splits, shuffle=True, random_state = random_state)


def build_pipeline(receta, estimador):
    """
    Monta el Pipeline plano pre -> impute -> balance -> post -> clean -> clf, sin ajustar.

    receta: una entrada de PREPROCESSINGS:
        {"pre": ColumnTransformer, "impute": imputador, "balance": None | "class_weight" | sampler,
         "post": ColumnTransformer (opcional), "clean": sampler de limpieza (opcional)}
    estimador: el modelo sin ajustar

    Lanza ValueError si la receta pide class_weight y el modelo no lo admite.
    """
    # copias para no modificar los objetos de PREPROCESSINGS ni de MODELS
    pre = clone(receta['pre'])
    clf = clone(estimador)

    # Imputación con todas las columnas, después de "pre"
    impute = receta.get("impute")
    paso_impute = "passthrough" if impute is None else clone(impute)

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



def calcular_metricas(y_true, y_pred):
    """Las tres métricas de SCORING calculadas a partir de unas predicciones."""
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "recall_alto": recall_score(y_true, y_pred, labels=[2], average="macro"),
    }


def get_best_params(nombre_modelo, nombre_receta, ruta):
    """
    Devuelve el diccionario de hiperparámetros de la mejor configuración
    de una pareja (modelo, receta), leído del CSV de resultados.

    ruta: CSV en formato largo generado por run_experiment
    """
    resultados = pd.read_csv(ruta)

    filas = resultados[(resultados["modelo"] == nombre_modelo) & (resultados["receta"] == nombre_receta)]
    if filas.empty:
        raise KeyError(f"La pareja {nombre_modelo} x {nombre_receta} no está en {ruta}")

    # best_params es igual en todos los folds de la pareja
    return json.loads(filas["best_params"].iloc[0])


def build_best_pipeline(nombre_modelo, nombre_receta, ruta):
    """Pipeline sin ajustar de una pareja, con la mejor configuración guardada en el CSV."""
    estimador, _ = MODELS[nombre_modelo]
    pipe = build_pipeline(PREPROCESSINGS[nombre_receta], estimador)
    pipe.set_params(**get_best_params(nombre_modelo, nombre_receta, ruta))
    return pipe


def oof_predictions(nombre_modelo, nombre_receta, X, y, ruta, proba=False):
    """
    Predicciones fuera de fold de la mejor configuración de una pareja.
    Usa los mismos folds que run_pair, así que las métricas coinciden con las del CSV.

    proba: si es True, devuelve también las probabilidades de cada clase
           (no disponible en modelos sin predict_proba, como la SVC)

    Devuelve un DataFrame con el índice de X y las columnas y_true, y_pred
    (y p_0, p_1, p_2 si proba=True).
    """
    pipe = build_best_pipeline(nombre_modelo, nombre_receta, ruta)

    if proba:
        probs = cross_val_predict(pipe, X, y, cv=get_cv(), method="predict_proba", n_jobs=-1)
        clases = np.unique(y)  # cross_val_predict ordena las columnas así
        y_pred = clases[probs.argmax(axis=1)]
    else:
        y_pred = cross_val_predict(pipe, X, y, cv=get_cv(), n_jobs=-1)

    salida = pd.DataFrame({"y_true": np.asarray(y), "y_pred": y_pred}, index=X.index)
    if proba:
        for j, clase in enumerate(clases):
            salida[f"p_{clase}"] = probs[:, j]
    return salida


def fit_final(nombre_modelo, nombre_receta, X_train, y_train, X_test, y_test,
              ruta_resultados, ruta_salida=RESULTS_DIR / "test_predicciones.csv"):
    """
    Ajusta la pareja elegida sobre todo train y la evalúa en test.

    ruta_resultados: CSV de run_experiment del que se leen los hiperparámetros
    ruta_salida: donde se guardan las predicciones de test

    El test solo se usa con una pareja: si ruta_salida ya existe y es de otra
    pareja distinta, se lanza un error. Repetir la misma pareja está permitido
    (da el mismo resultado, porque la semilla está fijada).

    Devuelve (pipe, predicciones, metricas):
      pipe: Pipeline ajustado sobre todo train
      predicciones: DataFrame con y_true, y_pred e índice de X_test
      metricas: dict con f1_macro, balanced_accuracy y recall_alto
    """
    ruta_salida = Path(ruta_salida)

    if ruta_salida.exists():
        previas = pd.read_csv(ruta_salida)
        pareja_previa = (previas["modelo"].iloc[0], previas["receta"].iloc[0])
        if pareja_previa != (nombre_modelo, nombre_receta):
            raise RuntimeError(
                f"El test ya se evaluó con {pareja_previa[0]} x {pareja_previa[1]} ({ruta_salida}). "
            )

    # El sampler de la receta, si lo hay, solo actúa en el fit
    pipe = build_best_pipeline(nombre_modelo, nombre_receta, ruta_resultados)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    metricas = calcular_metricas(y_test, y_pred)

    predicciones = pd.DataFrame({"y_true": np.asarray(y_test), "y_pred": y_pred}, index=X_test.index)
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    predicciones.assign(modelo=nombre_modelo, receta=nombre_receta).to_csv(ruta_salida)

    return pipe, predicciones, metricas
