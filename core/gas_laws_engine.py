"""Фізико-хімічне ядро модуля «Газові закони» для ChemBench.

Модель базується на точному рівнянні стану ідеального газу (рівнянні Менделєєва–Клапейрона):
    P · V = n · R · T

Відповідно до чинної української навчальної традиції (МОН України):
- Ізотермічний процес (T = const) — закон Бойля–Маріотта: P₁V₁ = P₂V₂
- Ізобарний процес (P = const) — закон Гей-Люссака: V₁ / T₁ = V₂ / T₂
- Ізохорний процес (V = const) — закон Шарля: P₁ / T₁ = P₂ / T₂

Усі константи задокументовано з посиланням на SI / CODATA 2018 / IUPAC Green Book.
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Універсальна газова стала R, кПа·л/(моль·К) (еквівалентно Дж/(моль·К)).
# Джерело: точне визначення SI (2019), CODATA 2018 / IUPAC Green Book.
R_KPA_L: float = 8.314462618

# Точний зсув між шкалою Цельсія (°C) і абсолютною шкалою Кельвіна (К).
# Джерело: SI / BIPM (2019), IUPAC Green Book.
KELVIN_OFFSET: float = 273.15

# Опорна стандартна температура 25,00 °C (298,15 К) для нормування відносної
# середньої швидкості молекул: v_відн = sqrt(T / T_ref).
# Джерело: IUPAC Green Book.
T_REF_K: float = 298.15

# Нормальний атмосферний тиск, кПа (точне значення SI / IUPAC).
P_ATM_KPA: float = 101.325

ProcessType = Literal["isothermal", "isobaric", "isochoric"]


@dataclass(frozen=True)
class ProcessInfo:
    """Метадані ізопроцесу згідно з програмою МОН України."""

    id: ProcessType
    title_uk: str
    short_title_uk: str
    law_name_uk: str
    constant_param_uk: str
    formula_unicode: str
    formula_latex: str
    chart_type: Literal["PV", "VT", "PT"]
    x_label_uk: str
    y_label_uk: str
    x_unit_uk: str
    y_unit_uk: str
    description_uk: str


@dataclass(frozen=True)
class GasState:
    """Стан певної кількості ідеального газу."""

    n_mol: float
    pressure_kpa: float
    volume_l: float
    temp_k: float
    temp_c: float
    rel_molecular_speed: float


@dataclass(frozen=True)
class GasProcessResult:
    """Розрахована траєкторія ізопроцесу та поточний стан для Canvas і CSV."""

    process: ProcessInfo
    current_state: GasState
    x_values: np.ndarray
    y_values: np.ndarray
    pressures_kpa: np.ndarray
    volumes_l: np.ndarray
    temps_k: np.ndarray
    temps_c: np.ndarray
    rel_speeds: np.ndarray
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    current_x: float
    current_y: float


PROCESS_CATALOG: dict[ProcessType, ProcessInfo] = {
    "isothermal": ProcessInfo(
        id="isothermal",
        title_uk="Ізотермічний процес (T = const)",
        short_title_uk="Ізотермічний",
        law_name_uk="Закон Бойля–Маріотта",
        constant_param_uk="T = const",
        formula_unicode="P₁ · V₁ = P₂ · V₂",
        formula_latex=r"P_1 \cdot V_1 = P_2 \cdot V_2",
        chart_type="PV",
        x_label_uk="Об'єм V, л",
        y_label_uk="Тиск P, кПа",
        x_unit_uk="л",
        y_unit_uk="кПа",
        description_uk=(
            "За сталої температури тиск ідеального газу обернено пропорційний "
            "його об'єму. Графік у координатах P–V — ізотерма (гіпербола)."
        ),
    ),
    "isobaric": ProcessInfo(
        id="isobaric",
        title_uk="Ізобарний процес (P = const)",
        short_title_uk="Ізобарний",
        law_name_uk="Закон Гей-Люссака",
        constant_param_uk="P = const",
        formula_unicode="V₁ / T₁ = V₂ / T₂",
        formula_latex=r"\frac{V_1}{T_1} = \frac{V_2}{T_2}",
        chart_type="VT",
        x_label_uk="Температура T, К",
        y_label_uk="Об'єм V, л",
        x_unit_uk="К",
        y_unit_uk="л",
        description_uk=(
            "За сталого тиску об'єм ідеального газу прямо пропорційний його "
            "абсолютній температурі (в Кельвінах). Графік V–T — ізобара (пряма, що "
            "прямує до початку координат при T → 0 К)."
        ),
    ),
    "isochoric": ProcessInfo(
        id="isochoric",
        title_uk="Ізохорний процес (V = const)",
        short_title_uk="Ізохорний",
        law_name_uk="Закон Шарля",
        constant_param_uk="V = const",
        formula_unicode="P₁ / T₁ = P₂ / T₂",
        formula_latex=r"\frac{P_1}{T_1} = \frac{P_2}{T_2}",
        chart_type="PT",
        x_label_uk="Температура T, К",
        y_label_uk="Тиск P, кПа",
        x_unit_uk="К",
        y_unit_uk="кПа",
        description_uk=(
            "За сталого об'єму тиск ідеального газу прямо пропорційний його "
            "абсолютній температурі (в Кельвінах). Графік P–T — ізохора (пряма, що "
            "прямує до початку координат при T → 0 К)."
        ),
    ),
}

PROCESS_ORDER: tuple[ProcessType, ...] = ("isothermal", "isobaric", "isochoric")


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для українського інтерфейсу."""
    return f"{value:.{digits}f}".replace(".", ",")


def celsius_to_kelvin(temp_c: float) -> float:
    """Переводить температуру зі шкали Цельсія у шкалу Кельвіна."""
    temp_k = float(temp_c) + KELVIN_OFFSET
    if temp_k <= 0.0:
        raise ValueError(
            "Температура не може бути нижчою за абсолютний нуль (−273,15 °C)."
        )
    return temp_k


def kelvin_to_celsius(temp_k: float) -> float:
    """Переводить абсолютну температуру з Кельвінів у градуси Цельсія."""
    t_k = float(temp_k)
    if t_k <= 0.0:
        raise ValueError("Абсолютна температура T має бути більшою за 0 К.")
    return t_k - KELVIN_OFFSET


def relative_molecular_speed(temp_k: float) -> float:
    """Повертає середню відносну швидкість молекул ∝ √T (нормовано до 25 °C)."""
    t_k = float(temp_k)
    if t_k <= 0.0:
        raise ValueError("Абсолютна температура T має бути більшою за 0 К.")
    return math.sqrt(t_k / T_REF_K)


def _validate_positive(name: str, value: float, unit: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} має бути додатним скінченним числом ({unit}).")
    return v


def ideal_gas_pressure(n_mol: float, volume_l: float, temp_k: float) -> float:
    """Обчислює тиск ідеального газу P = nRT / V, кПа."""
    n = _validate_positive("Кількість речовини n", n_mol, "моль")
    v = _validate_positive("Об'єм V", volume_l, "л")
    t = _validate_positive("Абсолютна температура T", temp_k, "К")
    return (n * R_KPA_L * t) / v


def ideal_gas_volume(n_mol: float, pressure_kpa: float, temp_k: float) -> float:
    """Обчислює об'єм ідеального газу V = nRT / P, л."""
    n = _validate_positive("Кількість речовини n", n_mol, "моль")
    p = _validate_positive("Тиск P", pressure_kpa, "кПа")
    t = _validate_positive("Абсолютна температура T", temp_k, "К")
    return (n * R_KPA_L * t) / p


def ideal_gas_temperature(n_mol: float, pressure_kpa: float, volume_l: float) -> float:
    """Обчислює абсолютну температуру ідеального газу T = PV / (nR), К."""
    n = _validate_positive("Кількість речовини n", n_mol, "моль")
    p = _validate_positive("Тиск P", pressure_kpa, "кПа")
    v = _validate_positive("Об'єм V", volume_l, "л")
    return (p * v) / (n * R_KPA_L)


def make_gas_state(
    n_mol: float,
    *,
    pressure_kpa: float | None = None,
    volume_l: float | None = None,
    temp_k: float | None = None,
    temp_c: float | None = None,
) -> GasState:
    """Будує узгоджений стан GasState за будь-якими двома незалежними параметрами."""
    n = _validate_positive("Кількість речовини n", n_mol, "моль")
    if temp_k is not None and temp_c is not None:
        raise ValueError("Передайте лише одне значення температури: temp_k або temp_c.")

    resolved_t: float | None = None
    if temp_k is not None:
        resolved_t = _validate_positive("Абсолютна температура T", temp_k, "К")
    elif temp_c is not None:
        resolved_t = celsius_to_kelvin(temp_c)

    provided = sum(x is not None for x in (pressure_kpa, volume_l, resolved_t))
    if provided != 2:
        raise ValueError(
            "Для однозначного задання стану газу потрібно вказати рівно два параметри з (P, V, T)."
        )

    if pressure_kpa is None:
        assert volume_l is not None and resolved_t is not None
        v = _validate_positive("Об'єм V", volume_l, "л")
        p = ideal_gas_pressure(n, v, resolved_t)
        t = resolved_t
    elif volume_l is None:
        assert resolved_t is not None
        p = _validate_positive("Тиск P", pressure_kpa, "кПа")
        v = ideal_gas_volume(n, p, resolved_t)
        t = resolved_t
    else:
        p = _validate_positive("Тиск P", pressure_kpa, "кПа")
        v = _validate_positive("Об'єм V", volume_l, "л")
        t = ideal_gas_temperature(n, p, v)

    return GasState(
        n_mol=n,
        pressure_kpa=p,
        volume_l=v,
        temp_k=t,
        temp_c=kelvin_to_celsius(t),
        rel_molecular_speed=relative_molecular_speed(t),
    )


def solve_isothermal(
    p1_kpa: float,
    v1_l: float,
    *,
    p2_kpa: float | None = None,
    v2_l: float | None = None,
) -> float:
    """Розв'язок закону Бойля–Маріотта: P₁V₁ = P₂V₂ (T = const)."""
    p1 = _validate_positive("Тиск P₁", p1_kpa, "кПа")
    v1 = _validate_positive("Об'єм V₁", v1_l, "л")
    if (p2_kpa is None) == (v2_l is None):
        raise ValueError("Вкажіть рівно один відомий параметр другого стану: p2_kpa або v2_l.")
    if v2_l is not None:
        v2 = _validate_positive("Об'єм V₂", v2_l, "л")
        return (p1 * v1) / v2
    assert p2_kpa is not None
    p2 = _validate_positive("Тиск P₂", p2_kpa, "кПа")
    return (p1 * v1) / p2


def solve_isobaric(
    v1_l: float,
    t1_k: float,
    *,
    v2_l: float | None = None,
    t2_k: float | None = None,
) -> float:
    """Розв'язок закону Гей-Люссака: V₁ / T₁ = V₂ / T₂ (P = const)."""
    v1 = _validate_positive("Об'єм V₁", v1_l, "л")
    t1 = _validate_positive("Абсолютна температура T₁", t1_k, "К")
    if (v2_l is None) == (t2_k is None):
        raise ValueError("Вкажіть рівно один відомий параметр другого стану: v2_l або t2_k.")
    if t2_k is not None:
        t2 = _validate_positive("Абсолютна температура T₂", t2_k, "К")
        return v1 * (t2 / t1)
    assert v2_l is not None
    v2 = _validate_positive("Об'єм V₂", v2_l, "л")
    return t1 * (v2 / v1)


def solve_isochoric(
    p1_kpa: float,
    t1_k: float,
    *,
    p2_kpa: float | None = None,
    t2_k: float | None = None,
) -> float:
    """Розв'язок закону Шарля: P₁ / T₁ = P₂ / T₂ (V = const)."""
    p1 = _validate_positive("Тиск P₁", p1_kpa, "кПа")
    t1 = _validate_positive("Абсолютна температура T₁", t1_k, "К")
    if (p2_kpa is None) == (t2_k is None):
        raise ValueError("Вкажіть рівно один відомий параметр другого стану: p2_kpa або t2_k.")
    if t2_k is not None:
        t2 = _validate_positive("Абсолютна температура T₂", t2_k, "К")
        return p1 * (t2 / t1)
    assert p2_kpa is not None
    p2 = _validate_positive("Тиск P₂", p2_kpa, "кПа")
    return t1 * (p2 / p1)


def simulate_gas_process(
    process_type: ProcessType,
    n_mol: float,
    *,
    pressure_kpa: float | None = None,
    volume_l: float | None = None,
    temp_c: float | None = None,
    temp_k: float | None = None,
    n_points: int = 120,
    x_range: tuple[float, float] | None = None,
) -> GasProcessResult:
    """Розраховує повну ізолінію процесу та поточний стан ідеального газу."""
    if process_type not in PROCESS_CATALOG:
        raise ValueError(f"Невідомий тип процесу: {process_type!r}")
    if n_points < 2:
        raise ValueError("Кількість точок траєкторії має бути не меншою за 2.")

    info = PROCESS_CATALOG[process_type]
    current = make_gas_state(
        n_mol,
        pressure_kpa=pressure_kpa,
        volume_l=volume_l,
        temp_k=temp_k,
        temp_c=temp_c,
    )

    if process_type == "isothermal":
        if x_range is not None:
            x_min, x_max = float(x_range[0]), float(x_range[1])
            if x_min <= 0.0 or x_max <= x_min:
                raise ValueError("Некоректний діапазон об'єму для ізотермічного процесу.")
        else:
            x_min = max(2.0, min(4.0, current.volume_l * 0.45))
            x_max = max(50.0, current.volume_l * 1.25)
        volumes = np.linspace(x_min, x_max, n_points, dtype=float)
        temps_k = np.full(n_points, current.temp_k, dtype=float)
        pressures = (current.n_mol * R_KPA_L * current.temp_k) / volumes
        temps_c = temps_k - KELVIN_OFFSET
        rel_speeds = np.sqrt(temps_k / T_REF_K)
        x_vals, y_vals = volumes, pressures
        cur_x, cur_y = current.volume_l, current.pressure_kpa
        y_min = 0.0
        y_max = max(float(np.max(pressures)) * 1.08, current.pressure_kpa * 1.15, 250.0)
    elif process_type == "isobaric":
        if x_range is not None:
            x_min, x_max = float(x_range[0]), float(x_range[1])
            if x_min <= 0.0 or x_max <= x_min:
                raise ValueError("Некоректний діапазон температур для ізобарного процесу.")
        else:
            x_min = max(120.0, min(180.0, current.temp_k * 0.75))
            x_max = max(620.0, current.temp_k * 1.18)
        temps_k = np.linspace(x_min, x_max, n_points, dtype=float)
        pressures = np.full(n_points, current.pressure_kpa, dtype=float)
        volumes = (current.n_mol * R_KPA_L * temps_k) / current.pressure_kpa
        temps_c = temps_k - KELVIN_OFFSET
        rel_speeds = np.sqrt(temps_k / T_REF_K)
        x_vals, y_vals = temps_k, volumes
        cur_x, cur_y = current.temp_k, current.volume_l
        y_min = 0.0
        y_max = max(float(np.max(volumes)) * 1.10, current.volume_l * 1.18, 50.0)
    else:  # isochoric
        if x_range is not None:
            x_min, x_max = float(x_range[0]), float(x_range[1])
            if x_min <= 0.0 or x_max <= x_min:
                raise ValueError("Некоректний діапазон температур для ізохорного процесу.")
        else:
            x_min = max(120.0, min(180.0, current.temp_k * 0.75))
            x_max = max(620.0, current.temp_k * 1.18)
        temps_k = np.linspace(x_min, x_max, n_points, dtype=float)
        volumes = np.full(n_points, current.volume_l, dtype=float)
        pressures = (current.n_mol * R_KPA_L * temps_k) / current.volume_l
        temps_c = temps_k - KELVIN_OFFSET
        rel_speeds = np.sqrt(temps_k / T_REF_K)
        x_vals, y_vals = temps_k, pressures
        cur_x, cur_y = current.temp_k, current.pressure_kpa
        y_min = 0.0
        y_max = max(float(np.max(pressures)) * 1.10, current.pressure_kpa * 1.18, 250.0)

    return GasProcessResult(
        process=info,
        current_state=current,
        x_values=x_vals,
        y_values=y_vals,
        pressures_kpa=pressures,
        volumes_l=volumes,
        temps_k=temps_k,
        temps_c=temps_c,
        rel_speeds=rel_speeds,
        x_min=float(x_min),
        x_max=float(x_max),
        y_min=float(y_min),
        y_max=float(y_max),
        current_x=float(cur_x),
        current_y=float(cur_y),
    )
