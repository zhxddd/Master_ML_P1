"""Medidas de error y backtesting comunes a todos los notebooks de modelado"""
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from skforecast.direct import ForecasterDirectMultiVariate
from skforecast.model_selection import backtesting_forecaster, backtesting_forecaster_multiseries

from src.config import TARGET


def escala_mase(y_train, m=7):
    """
    Denominador del MASE: MAE del naïve estacional de periodo m en entrenamiento
    """
    y = np.asarray(y_train, dtype=float)
    return np.mean(np.abs(y[m:] - y[:-m]))


def medidas_error(y_true, y_pred, y_train, m=7):
    """
    ME (sesgo), MAE, RMSE, MAPE y MASE con denominador estacional de periodo m,
    con e = real - predicción (ME > 0: el modelo subpredice)
    """
    y_true = np.asarray(y_true, dtype=float)
    e = y_true - np.asarray(y_pred, dtype=float)
    return {
        "ME": e.mean(),
        "MAE": np.abs(e).mean(),
        "RMSE": np.sqrt((e ** 2).mean()),
        "MAPE": 100 * np.mean(np.abs(e) / np.abs(y_true)),
        "MASE": np.abs(e).mean() / escala_mase(y_train, m),
    }


def medidas_backtesting(predicciones, y, y_train, excluir=None, m=7):
    """
    Medidas de error de las predicciones de un backtesting, sin los días de
    `excluir` (por ejemplo, los días con demanda_real imputada)
    """
    p = predicciones
    if excluir is not None:
        p = p[~p.index.isin(excluir)]
    return medidas_error(y.loc[p.index], p["pred"], y_train, m)

def evaluar(nombre, forecaster, modelos, resultados, cv, y_train, imputados, exog_train ):
    """Backtesting en validación, medidas de error y registro del modelo."""
    pred = backtesting_modelo(forecaster, y_train, cv, exog=exog_train)
    resultados[nombre] = medidas_backtesting(pred, y_train, y_train, excluir=imputados)
    modelos[nombre] = forecaster
    return pd.Series(resultados[nombre], name=nombre)


def errores_por_paso(predicciones, y, excluir=None, metrica=mean_absolute_error):
    """
    Error de cada paso del horizonte a partir de las predicciones del
    backtesting (la posición dentro de cada fold es el paso)
    """
    df = predicciones.copy()
    df["paso"] = df.groupby("fold").cumcount() + 1
    if excluir is not None:
        df = df[~df.index.isin(excluir)]
    df["real"] = y.loc[df.index].values
    errores = pd.Series({paso: metrica(g["real"], g["pred"]) for paso, g in df.groupby("paso")})
    errores.index.name = "Paso del horizonte"
    return errores


def backtesting_modelo(forecaster, datos, cv, exog=None, **kwargs):
    """
    Backtesting de un predictor univariante (sobre datos[TARGET]) o
    multivariante (sobre todas las columnas de `datos`). Ajusta la
    diferenciación de `cv` a la del predictor, para usar las mismas
    particiones con todos los modelos. Devuelve solo las predicciones.
    """
    cv = deepcopy(cv)
    cv.set_params({"differentiation": getattr(forecaster, "differentiation_max", None)})
    comunes = dict(cv=cv, exog=exog, metric="mean_absolute_error", n_jobs="auto",
                   verbose=False, show_progress=False, **kwargs)

    if isinstance(forecaster, ForecasterDirectMultiVariate):
        _, pred = backtesting_forecaster_multiseries(forecaster=forecaster, series=datos, **comunes)
        return pred.drop(columns="level")

    y = datos[TARGET] if isinstance(datos, pd.DataFrame) else datos
    _, pred = backtesting_forecaster(forecaster=forecaster, y=y, **comunes)
    return pred
