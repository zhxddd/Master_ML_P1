"""Variables de calendario: se conocen de antemano, así que pueden usarse como exógenas"""
import numpy as np
import pandas as pd

from src.config import FESTIVOS, FESTIVOS_REGIONALES


def calendar_features(index, festivos=FESTIVOS, festivos_regionales=FESTIVOS_REGIONALES):
    """
    Variables de calendario para cada día de `index` (DatetimeIndex diario):

    - dia_semana (0 = lunes, ..., 6 = domingo) y mes
    - dia_anyo_sin, dia_anyo_cos: posición en el año codificada de forma cíclica,
      para que el 31 de diciembre quede junto al 1 de enero
    - dia_festivo: festivo nacional o festivo regional compartido por muchas comunidades
    - no_laborable: sábado, domingo o día festivo
    """
    index = pd.DatetimeIndex(index)
    cal = pd.DataFrame(index=index)
    cal["dia_semana"] = index.dayofweek
    cal["mes"] = index.month
    angulo = 2 * np.pi * (index.dayofyear - 1) / 365.25
    cal["dia_anyo_sin"] = np.sin(angulo)
    cal["dia_anyo_cos"] = np.cos(angulo)

    festivo = index.isin(pd.to_datetime(list(festivos) + list(festivos_regionales)))
    cal["dia_festivo"] = festivo.astype(int)
    cal["no_laborable"] = ((index.dayofweek >= 5) | festivo).astype(int)
    return cal
