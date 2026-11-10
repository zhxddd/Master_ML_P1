import json
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, recall_score

from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from src.models import MODELS

from src.config import (
    N_FOLDS, SEED, NUMERIC_COLS, NOMINAL_COLS, ORDINAL_COLS, BINARY_COLS
)

#########################################
#Preprocesamiento provisional!!!
##########################################
def build_preprocessing_provisional():
    """
    Receta mínima para probar run_experiment. Devuelve un ColumnTransformer sin ajustar
    """

    numericas = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    return ColumnTransformer([
        ("num", numericas, NUMERIC_COLS),
        ("nom", OneHotEncoder(handle_unknown="ignore"), NOMINAL_COLS),
        ("ord", OrdinalEncoder(categories=list(ORDINAL_COLS.values())), list(ORDINAL_COLS)),
        ("bin", "passthrough", BINARY_COLS),
    ])

PREPROCESSINGS = {
    "base": {"pre": build_preprocessing_provisional(), "balance": None},
    "test" : {"pre": build_preprocessing_provisional(), "balance": "class_weight"}
}
###########################################################
#############################################################


SCORING = {"f1_macro": "f1_macro",
            "balanced_accuracy": "balanced_accuracy",
            "recall_alto": make_scorer(recall_score, labels=[2], average="macro")}

REFIT = "f1_macro"


def get_cv(n_splits = N_FOLDS, random_state=SEED):
    return StratifiedKFold(n_splits = n_splits, shuffle=True, random_state = random_state)


def build_pipeline(receta, estimador):
    """
    Monta el Pipeline plano pre -> balance -> post -> clf, sin ajustar.

    receta: una entrada de PREPROCESSINGS, {"pre": ColumnTransformer, "balance": None | "class_weight" | sampler}
    estimador: el modelo sin ajustar
    """
    # copias para no modificar los objetos de PREPROCESSINGS ni de MODELS
    pre = clone(receta['pre'])
    clf = clone(estimador)

    # 2. Paso de balanceo según la receta
    balance = receta["balance"]

    if balance is None:
        paso_balance = "passthrough"

    elif balance == "class_weight":
        # El modelo tiene que admitir class_weight; si no, la pareja no es aplicable
        if "class_weight" not in clf.get_params():
            raise ValueError(f"Revisa {(type(clf).__name__)} puede no tener class_weight")
        clf.set_params(class_weight = 'balanced')
        paso_balance = "passthrough"

    else:
        # Cualquier otra cosa se trata como un sampler de imblearn, como SMOTENC
        paso_balance = clone(balance)

    # Paso posterior al balanceo (solo lo usan recetas como SMOTE-NC)
    post = receta.get("post")
    paso_post = "passthrough" if post is None else clone(post)

    # Pipeline plano de imblearn
    return ImbPipeline([
        ("pre", pre),
        ("balance", paso_balance),
        ("post", paso_post),
        ("clf", clf),
    ])


def run_pair(nombre_modelo, nombre_receta, X, y):
    """
    Ajusta una pareja (modelo, receta) con GridSearchCV y devuelve
    un DataFrame con una fila por fold de la mejor configuración.
    """
    estimador, grid = MODELS[nombre_modelo]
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


def run_experiment(modelos, recetas, X, y, ruta):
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
                df = run_pair(nombre_modelo, nombre_receta, X, y)
            except ValueError as e:
                print(f"Saltada {nombre_modelo} x {nombre_receta}: {e}")
                continue

            resultados = pd.concat([resultados, df], ignore_index=True)

        # Guardar al terminar cada modelo
        ruta.parent.mkdir(parents=True, exist_ok=True)
        resultados.to_csv(ruta, index=False)

    return resultados


## PENDIENTE: EVALUACION SOBRE TEST