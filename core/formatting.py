"""Спільна утиліта форматування чисел для українського інтерфейсу ChemBench.

Модуль не залежить від Streamlit і гарантує відображення степенів 10⁻ⁿ
через справжні Unicode-надрядкові символи (без сирого символу ``^``).
"""

from __future__ import annotations

import math

SUPERSCRIPT_MAP = str.maketrans(
    {
        "-": "⁻",
        "0": "⁰",
        "1": "¹",
        "2": "²",
        "3": "³",
        "4": "⁴",
        "5": "⁵",
        "6": "⁶",
        "7": "⁷",
        "8": "⁸",
        "9": "⁹",
    }
)


def to_superscript_int(exp: int) -> str:
    """Перетворює цілий показник степеня у Unicode-надрядкові символи."""
    return str(int(exp)).translate(SUPERSCRIPT_MAP)


def format_scientific_ua(value: float, sig_figs: int = 3) -> str:
    """Форматує число у вигляді ``7,16 × 10⁻⁴`` із десятковою комою.

    Числа у звичному діапазоні ``0,001 ≤ |value| < 10 000`` виводяться у
    звичайній десятковій формі з комою; дуже малі й дуже великі числа —
    у науковій нотації з Unicode-надрядковим показником степеня (без ``^``).
    """
    if sig_figs < 1:
        raise ValueError("Кількість значущих цифр sig_figs має бути не меншою за 1.")

    v = float(value)
    if math.isnan(v):
        return "—"
    if math.isinf(v):
        return "-∞" if v < 0 else "∞"
    if v == 0.0:
        return "0"

    mant_str, exp_str = f"{v:.{sig_figs - 1}e}".split("e")
    exp_int = int(exp_str)

    if -3 <= exp_int <= 3:
        decimals = max(0, sig_figs - 1 - exp_int)
        return f"{v:.{decimals}f}".replace(".", ",")

    mant_ua = mant_str.replace(".", ",")
    return f"{mant_ua} × 10{to_superscript_int(exp_int)}"
