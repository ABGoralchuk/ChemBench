"""Точний розрахунковий рушій кислотно-основного титрування для ChemBench.

Модель базується на чисельному розв'язанні точного рівняння електронейтральності
(балансу зарядів) методом Брента (scipy.optimize.brentq) з урахуванням
розбавлення розчину та автопротолізу води при 25 °C (K_w = 1,0e-14):

    [H⁺] + Z_base([H⁺]) - [OH⁻] - Z_acid([H⁺]) = 0

Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from core.reagents import (
    INDICATORS,
    KW_25C,
    Indicator,
    Reagent,
    get_indicator,
    get_reagent,
)

# Діапазон пошуку кореня pH для методу Брента.
PH_BRACKET_MIN: float = -1.0
PH_BRACKET_MAX: float = 15.0
BRENT_TOL: float = 1.0e-12


@dataclass(frozen=True)
class RgbaColor:
    """Фізично змодельований RGBA-колір розчину індикатора."""

    r: int
    g: int
    b: int
    a: float

    def to_css(self) -> str:
        """Повертає рядок формату rgba(r, g, b, a) для CSS/HTML5 Canvas."""
        return f"rgba({self.r}, {self.g}, {self.b}, {self.a:.3f})"

    def to_tuple(self) -> tuple[int, int, int, float]:
        """Повертає кортеж (r, g, b, a)."""
        return (self.r, self.g, self.b, self.a)


@dataclass(frozen=True)
class EquivalencePoint:
    """Координати та опис точки еквівалентності."""

    volume_ml: float
    ph: float
    step: int
    label_uk: str
    in_range: bool


@dataclass(frozen=True)
class IndicatorAssessment:
    """Оцінка доцільності обраного індикатора для конкретної пари реагентів."""

    status: Literal["optimal", "acceptable", "unsuitable"]
    message_uk: str
    jump_ph_min: float | None
    jump_ph_max: float | None


@dataclass(frozen=True)
class TitrationResult:
    """Повний результат розрахунку кривої титрування."""

    analyte: Reagent
    titrant: Reagent
    indicator: Indicator
    analyte_volume_ml: float
    analyte_conc_mol_l: float
    titrant_conc_mol_l: float
    volumes_ml: np.ndarray
    ph_values: np.ndarray
    colors: list[RgbaColor]
    equivalence_points: list[EquivalencePoint]
    initial_ph: float
    indicator_assessment: IndicatorAssessment

    @property
    def v_eq(self) -> float | None:
        """Об'єм повної нейтралізації (останньої точки еквівалентності), мл."""
        return self.equivalence_points[-1].volume_ml if self.equivalence_points else None

    @property
    def ph_eq(self) -> float | None:
        """Значення pH у точці повної нейтралізації."""
        return self.equivalence_points[-1].ph if self.equivalence_points else None


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для відображення в українському UI."""
    return f"{value:.{digits}f}".replace(".", ",")


def _weak_average_charge(
    species_conc: float,
    pk_values: tuple[float, ...],
) -> float:
    """Обчислює середній заряд ступінчастої кислоти або основи.

    Для кислот передається species_conc = [H⁺] і кортеж pKa.
    Для основ передається species_conc = [OH⁻] і кортеж pKb.
    Для уникнення чисельного переповнення при крайніх значеннях pH
    усі члени суми нормуються на максимальний доданок у логарифмічній шкалі.
    """
    m = len(pk_values)
    if m == 0:
        return 0.0

    log_x = math.log(species_conc)
    log_terms: list[float] = [m * log_x]
    cum_log_k = 0.0
    for k, pk in enumerate(pk_values, start=1):
        cum_log_k += -pk * math.log(10.0)
        log_terms.append((m - k) * log_x + cum_log_k)

    max_log_term = max(log_terms)
    weights = [math.exp(lt - max_log_term) for lt in log_terms]
    denominator = sum(weights)
    numerator = sum(k * w for k, w in enumerate(weights))
    return numerator / denominator


def diprotic_species_fractions(
    h_conc: float,
    pka1: float,
    pka2: float,
) -> tuple[float, float, float]:
    """Обчислює точні частки форм (α₀, α₁, α₂) для системи H₂A / HA⁻ / A²⁻.

    Розрахунок ведеться в логарифмічній шкалі для чисельної стійкості
    при будь-якому значенні pH.
    """
    ln10 = math.log(10.0)
    log_h = math.log(h_conc)
    log_t0 = 2.0 * log_h
    log_t1 = log_h - pka1 * ln10
    log_t2 = -(pka1 + pka2) * ln10

    max_log = max(log_t0, log_t1, log_t2)
    w0 = math.exp(log_t0 - max_log)
    w1 = math.exp(log_t1 - max_log)
    w2 = math.exp(log_t2 - max_log)
    denom = w0 + w1 + w2
    return (w0 / denom, w1 / denom, w2 / denom)


def acid_charge_concentration(
    reagent: Reagent,
    c_acid: float,
    h_conc: float,
) -> float:
    """Повертає внесок кислоти у негативний заряд Z_acid([H⁺]), моль/л."""
    if reagent.category != "acid":
        raise ValueError(f"Реагент {reagent.id!r} не є кислотою.")
    if c_acid <= 0.0:
        return 0.0

    # Для двохосновних слабких кислот (зокрема H₂C₂O₄): Z_acid = C · (α₁ + 2·α₂).
    if reagent.strong_equivalents == 0 and len(reagent.weak_pk_values) == 2:
        pka1, pka2 = reagent.weak_pk_values
        _, alpha1, alpha2 = diprotic_species_fractions(h_conc, pka1, pka2)
        return c_acid * (alpha1 + 2.0 * alpha2)

    avg_charge = reagent.strong_equivalents + _weak_average_charge(
        h_conc, reagent.weak_pk_values
    )
    return c_acid * avg_charge


def base_charge_concentration(
    reagent: Reagent,
    c_base: float,
    h_conc: float,
    kw: float = KW_25C,
) -> float:
    """Повертає внесок основи у позитивний заряд Z_base([H⁺]), моль/л."""
    if reagent.category != "base":
        raise ValueError(f"Реагент {reagent.id!r} не є основою.")
    if c_base <= 0.0:
        return 0.0

    # Точний внесок карбонатних / гідролізних двохосновних систем через α₀, α₁, α₂:
    # - Na₂CO₃ ([Na⁺] = 2C): Z_base = C · (2·α₀ + α₁);
    # - NaHCO₃ ([Na⁺] = C):  Z_base = C · (α₀ − α₂).
    if len(reagent.species_pka_values) == 2:
        pka1, pka2 = reagent.species_pka_values
        alpha0, alpha1, alpha2 = diprotic_species_fractions(h_conc, pka1, pka2)
        if reagent.counter_cation_equivalents == 2:
            return c_base * (2.0 * alpha0 + alpha1)
        if reagent.counter_cation_equivalents == 1:
            return c_base * (alpha0 - alpha2)
        return c_base * (reagent.counter_cation_equivalents - alpha1 - 2.0 * alpha2)

    oh_conc = kw / h_conc
    avg_charge = reagent.strong_equivalents + _weak_average_charge(
        oh_conc, reagent.weak_pk_values
    )
    return c_base * avg_charge


def charge_balance_residual(
    ph: float,
    acid: Reagent,
    c_acid: float,
    base: Reagent,
    c_base: float,
    kw: float = KW_25C,
) -> float:
    """Нев'язка точного рівняння електронейтральності для заданого pH.

    f(pH) = [H⁺] + Z_base([H⁺]) - [OH⁻] - Z_acid([H⁺])
    """
    h_conc = 10.0 ** (-ph)
    oh_conc = kw / h_conc
    z_base = base_charge_concentration(base, c_base, h_conc, kw=kw)
    z_acid = acid_charge_concentration(acid, c_acid, h_conc)
    return h_conc + z_base - oh_conc - z_acid


def solve_ph(
    acid: Reagent,
    c_acid: float,
    base: Reagent,
    c_base: float,
    kw: float = KW_25C,
) -> float:
    """Знаходить точний корінь рівняння електронейтральності методом Брента."""
    if acid.category != "acid":
        raise ValueError(f"Перший реагент має бути кислотою, отримано {acid.id!r}.")
    if base.category != "base":
        raise ValueError(f"Другий реагент має бути основою, отримано {base.id!r}.")
    if c_acid < 0.0 or c_base < 0.0:
        raise ValueError("Концентрації реагентів не можуть бути від'ємними.")
    if kw <= 0.0:
        raise ValueError("Іонний добуток води Kw має бути додатним.")

    def residual(ph: float) -> float:
        return charge_balance_residual(ph, acid, c_acid, base, c_base, kw=kw)

    f_low = residual(PH_BRACKET_MIN)
    f_high = residual(PH_BRACKET_MAX)

    if f_low == 0.0:
        return PH_BRACKET_MIN
    if f_high == 0.0:
        return PH_BRACKET_MAX
    if f_low * f_high > 0.0:
        raise ValueError(
            "Не вдалося обмежити корінь pH на діапазоні [-1; 15] для заданих концентрацій "
            f"(c_acid={c_acid:.4g} моль/л, c_base={c_base:.4g} моль/л)."
        )

    return float(
        brentq(
            residual,
            PH_BRACKET_MIN,
            PH_BRACKET_MAX,
            xtol=BRENT_TOL,
            rtol=BRENT_TOL,
            maxiter=200,
        )
    )


def _split_acid_base(
    analyte: Reagent,
    titrant: Reagent,
    c_analyte: float,
    c_titrant: float,
) -> tuple[Reagent, float, Reagent, float]:
    """Повертає впорядковану пару (acid, c_acid, base, c_base)."""
    if analyte.category == titrant.category:
        raise ValueError(
            "Аналіт і титрант повинні мати протилежний хімічний характер "
            "(кислота + основа або основа + кислота)."
        )
    if analyte.category == "acid":
        return analyte, c_analyte, titrant, c_titrant
    return titrant, c_titrant, analyte, c_analyte


def _validate_inputs(
    analyte: Reagent,
    analyte_volume_ml: float,
    analyte_conc_mol_l: float,
    titrant: Reagent,
    titrant_conc_mol_l: float,
) -> None:
    """Перевіряє фізичну коректність параметрів титрування."""
    if analyte.category == titrant.category:
        raise ValueError(
            "Аналіт і титрант повинні мати протилежний хімічний характер "
            "(кислота + основа або основа + кислота)."
        )
    if analyte_volume_ml <= 0.0:
        raise ValueError("Об'єм аналіту в колбі має бути більшим за 0 мл.")
    if analyte_conc_mol_l <= 0.0:
        raise ValueError("Концентрація аналіту має бути більшою за 0 моль/л.")
    if titrant_conc_mol_l <= 0.0:
        raise ValueError("Концентрація титранту має бути більшою за 0 моль/л.")


def ph_at_volume(
    analyte: Reagent,
    analyte_volume_ml: float,
    analyte_conc_mol_l: float,
    titrant: Reagent,
    titrant_conc_mol_l: float,
    titrant_volume_ml: float,
    kw: float = KW_25C,
) -> float:
    """Обчислює точний pH розчину при заданому об'ємі доданого титранту."""
    _validate_inputs(
        analyte, analyte_volume_ml, analyte_conc_mol_l, titrant, titrant_conc_mol_l
    )
    if titrant_volume_ml < 0.0:
        raise ValueError("Об'єм доданого титранту не може бути від'ємним.")

    v_total = analyte_volume_ml + titrant_volume_ml
    c_analyte = analyte_conc_mol_l * (analyte_volume_ml / v_total)
    c_titrant = titrant_conc_mol_l * (titrant_volume_ml / v_total)

    acid, c_acid, base, c_base = _split_acid_base(
        analyte, titrant, c_analyte, c_titrant
    )
    return solve_ph(acid, c_acid, base, c_base, kw=kw)


def calculate_indicator_color(ph: float, indicator: Indicator) -> RgbaColor:
    """Розраховує RGBA-колір розчину за рівнянням Гендерсона–Гассельбальха.

    Частка основної (депротонованої) форми індикатора:
        f = 1 / (1 + 10^(pK_In - pH))
    """
    exponent = max(-50.0, min(50.0, indicator.pk_in - ph))
    f_base = 1.0 / (1.0 + 10.0**exponent)

    r_acid, g_acid, b_acid, a_acid = indicator.acid_rgba
    r_base, g_base, b_base, a_base = indicator.base_rgba

    if indicator.colorless_acid_form:
        # Для безбарвної кислої форми (фенолфталеїн) застосовується оптичне
        # накладання за законом Бугера–Ламберта–Бера поверх прозорого водного шару.
        a_dye = a_base * (1.0 - math.exp(-2.8 * f_base))
        a_out = a_dye + a_acid * (1.0 - a_dye)
        if a_out <= 1.0e-9:
            return RgbaColor(r=r_acid, g=g_acid, b=b_acid, a=0.0)
        r_out = (r_base * a_dye + r_acid * a_acid * (1.0 - a_dye)) / a_out
        g_out = (g_base * a_dye + g_acid * a_acid * (1.0 - a_dye)) / a_out
        b_out = (b_base * a_dye + b_acid * a_acid * (1.0 - a_dye)) / a_out
        return RgbaColor(
            r=int(round(r_out)),
            g=int(round(g_out)),
            b=int(round(b_out)),
            a=float(round(a_out, 4)),
        )

    # Триточкова інтерполяція (бромтимоловий синій: жовтий → зелений → синій;
    # метиловий червоний: червоний → оранжевий → жовтий).
    if indicator.mid_rgba is not None:
        r_mid, g_mid, b_mid, a_mid = indicator.mid_rgba
        if f_base <= 0.5:
            t = f_base * 2.0
            r_out = r_acid * (1.0 - t) + r_mid * t
            g_out = g_acid * (1.0 - t) + g_mid * t
            b_out = b_acid * (1.0 - t) + b_mid * t
            a_out = a_acid * (1.0 - t) + a_mid * t
        else:
            t = (f_base - 0.5) * 2.0
            r_out = r_mid * (1.0 - t) + r_base * t
            g_out = g_mid * (1.0 - t) + g_base * t
            b_out = b_mid * (1.0 - t) + b_base * t
            a_out = a_mid * (1.0 - t) + a_base * t
        return RgbaColor(
            r=int(round(r_out)),
            g=int(round(g_out)),
            b=int(round(b_out)),
            a=float(round(a_out, 4)),
        )

    # Для індикатора з двома забарвленими формами (метиловий оранжевий) —
    # лінійне змішування кислої (червоної) та основної (жовтої) форм через оранжевий.
    r_out = r_acid * (1.0 - f_base) + r_base * f_base
    g_out = g_acid * (1.0 - f_base) + g_base * f_base
    b_out = b_acid * (1.0 - f_base) + b_base * f_base
    a_out = a_acid * (1.0 - f_base) + a_base * f_base
    return RgbaColor(
        r=int(round(r_out)),
        g=int(round(g_out)),
        b=int(round(b_out)),
        a=float(round(a_out, 4)),
    )


def _compute_jump_bounds(
    analyte: Reagent,
    analyte_volume_ml: float,
    analyte_conc_mol_l: float,
    titrant: Reagent,
    titrant_conc_mol_l: float,
    v_eq: float,
    kw: float = KW_25C,
) -> tuple[float, float]:
    """Оцінює межі стрибка титрування в інтервалі ±0,1% від точки еквівалентності."""
    v_before = max(0.0, 0.999 * v_eq)
    v_after = 1.001 * v_eq
    ph_before = ph_at_volume(
        analyte, analyte_volume_ml, analyte_conc_mol_l, titrant, titrant_conc_mol_l, v_before, kw=kw
    )
    ph_after = ph_at_volume(
        analyte, analyte_volume_ml, analyte_conc_mol_l, titrant, titrant_conc_mol_l, v_after, kw=kw
    )
    return min(ph_before, ph_after), max(ph_before, ph_after)


def _indicator_matches_jump(
    indicator: Indicator,
    jump_low: float,
    jump_high: float,
    eq_ph: float | None = None,
) -> Literal["optimal", "acceptable", "unsuitable"]:
    """Класифікує відповідність інтервалу переходу індикатора стрибку pH."""
    # Для кислих точок еквівалентності (слабкі основи на кшталт NH₃·H₂O, pH екв. < 6,0)
    # нейтральні й лужні індикатори (pK_In ≥ 6,5) завершують зміну кольору задовго до Т.Е.
    if eq_ph is not None and eq_ph < 6.0 and indicator.pk_in >= 6.5:
        return "unsuitable"

    overlap_low = max(indicator.ph_min, jump_low)
    overlap_high = min(indicator.ph_max, jump_high)
    has_overlap = overlap_high >= overlap_low

    fully_inside = indicator.ph_min >= jump_low - 0.35 and indicator.ph_max <= jump_high + 0.35
    pk_in_jump = jump_low <= indicator.pk_in <= jump_high

    if fully_inside or pk_in_jump:
        return "optimal"
    if has_overlap:
        return "acceptable"
    return "unsuitable"


def assess_indicator(
    analyte: Reagent,
    titrant: Reagent,
    indicator: Indicator,
    eq_point: EquivalencePoint,
    jump_low: float,
    jump_high: float,
    equivalence_points: list[EquivalencePoint] | None = None,
) -> IndicatorAssessment:
    """Формує методичний коментар українською про доцільність вибору індикатора."""
    acid, _, base, _ = _split_acid_base(analyte, titrant, 0.0, 0.0)
    delta_ph = jump_high - jump_low
    range_note = (
        ""
        if eq_point.in_range
        else (
            f" Увага: точка еквівалентності ({fmt_ua(eq_point.volume_ml)} мл) "
            "виходить за межі бюретки (50,00 мл)."
        )
    )
    ind_range = f"pH {fmt_ua(indicator.ph_min, 1)}–{fmt_ua(indicator.ph_max, 1)}"
    jump_range = f"pH {fmt_ua(jump_low)}–{fmt_ua(jump_high)}"

    # Спеціальна методична оцінка для карбонатних систем (Na₂CO₃ та NaHCO₃ + сильна кислота):
    # поблизу повної нейтралізації через карбонатну систему стрибок у ±0,1% помірний,
    # однак стандартний візуальний індикатор — метиловий оранжевий.
    if base.id == "Na2CO3" and acid.strength == "strong":
        eq1_note = ""
        if equivalence_points and len(equivalence_points) == 2:
            eq1 = equivalence_points[0]
            eq1_note = f" (pH екв. 1 = {fmt_ua(eq1.ph)}, pH екв. 2 = {fmt_ua(eq_point.ph)})"
        if indicator.id == "methyl_orange":
            return IndicatorAssessment(
                status="optimal",
                message_uk=(
                    f"Оптимальний вибір для повного титрування Na₂CO₃: «Метиловий оранжевий» "
                    f"({ind_range}) фіксує 2-гу точку еквівалентності (повне перетворення на H₂CO₃ / CO₂↑, "
                    f"pH екв. 2 ≈ 3,9){eq1_note}. Для фіксації 1-ї точки еквівалентності "
                    f"(утворення NaHCO₃, pH ≈ 8,3) використовують «Фенолфталеїн».{range_note}"
                ),
                jump_ph_min=jump_low,
                jump_ph_max=jump_high,
            )
        if indicator.id == "phenolphthalein":
            return IndicatorAssessment(
                status="acceptable",
                message_uk=(
                    f"Фіксує 1-шу точку еквівалентності: «Фенолфталеїн» ({ind_range}) знебарвлюється "
                    f"при утворенні NaHCO₃ (pH екв. 1 ≈ 8,3){eq1_note}. Для повного титрування "
                    f"до 2-ї точки еквівалентності (CO₂↑, pH екв. 2 ≈ 3,9) потрібен "
                    f"«Метиловий оранжевий».{range_note}"
                ),
                jump_ph_min=jump_low,
                jump_ph_max=jump_high,
            )
        return IndicatorAssessment(
            status="unsuitable",
            message_uk=(
                f"Невідповідний індикатор для Na₂CO₃: «{indicator.name_uk}» ({ind_range}) "
                f"змінює колір у буферній області між 1-ю та 2-ю точками еквівалентності{eq1_note}. "
                f"«Фенолфталеїн» фіксує 1-шу точку (утворення NaHCO₃, pH ≈ 8,3), "
                f"а «Метиловий оранжевий» — 2-гу точку (повне титрування, pH ≈ 3,9).{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    if base.id == "NaHCO3" and acid.strength == "strong":
        if indicator.id == "methyl_orange":
            return IndicatorAssessment(
                status="optimal",
                message_uk=(
                    f"Оптимальний вибір для NaHCO₃: інтервал переходу «Метиловий оранжевий» "
                    f"({ind_range}) добре відповідає точці еквівалентності утворення CO₂↑ "
                    f"(pH екв. = {fmt_ua(eq_point.ph)}).{range_note}"
                ),
                jump_ph_min=jump_low,
                jump_ph_max=jump_high,
            )
        if indicator.id == "methyl_red":
            return IndicatorAssessment(
                status="acceptable",
                message_uk=(
                    f"Придатний вибір для NaHCO₃: «Метиловий червоний» ({ind_range}) "
                    f"змінює забарвлення дещо вище за точку еквівалентності "
                    f"(pH екв. = {fmt_ua(eq_point.ph)}), тому можлива невелика індикаторна похибка. "
                    f"Оптимальний індикатор — «Метиловий оранжевий».{range_note}"
                ),
                jump_ph_min=jump_low,
                jump_ph_max=jump_high,
            )
        return IndicatorAssessment(
            status="unsuitable",
            message_uk=(
                f"Невідповідний індикатор для NaHCO₃: інтервал переходу «{indicator.name_uk}» "
                f"({ind_range}) лежить значно вище за точку еквівалентності "
                f"(pH екв. = {fmt_ua(eq_point.ph)}). Рекомендована альтернатива: "
                f"«Метиловий оранжевий».{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    if acid.strength == "weak" and base.strength == "weak":
        return IndicatorAssessment(
            status="unsuitable",
            message_uk=(
                f"Не рекомендовано для візуального титрування: у парі слабкої кислоти "
                f"({acid.formula_unicode}) і слабкої основи ({base.formula_unicode}) "
                f"стрибок pH дуже малий ({jump_range}, ΔpH = {fmt_ua(delta_ph)}). "
                f"Жоден індикатор не дає чіткого переходу поблизу pH екв. = {fmt_ua(eq_point.ph)} "
                f"— використовуйте потенціометричне або кондуктометричне титрування.{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    if delta_ph < 0.8:
        return IndicatorAssessment(
            status="unsuitable",
            message_uk=(
                f"Не рекомендовано: за обраних концентрацій стрибок pH надто слабкий "
                f"({jump_range}, ΔpH = {fmt_ua(delta_ph)}), "
                f"тому зміна забарвлення індикатора «{indicator.name_uk}» буде розмитою "
                f"та дасть помітну похибку.{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    fit = _indicator_matches_jump(indicator, jump_low, jump_high, eq_ph=eq_point.ph)

    if fit == "optimal":
        extra_note = ""
        if acid.strength == "strong" and base.strength == "strong" and indicator.id == "bromothymol_blue":
            extra_note = (
                " Бромтимоловий синій забезпечує особливо високу точність для сильних "
                "кислот та основ, оскільки його перехід лежить прямо біля нейтральної "
                "точки pH = 7,00 (яскраво-зелений колір)."
            )
        elif (
            acid.strength == "strong"
            and base.strength == "weak"
            and indicator.id == "methyl_red"
            and 4.5 <= eq_point.ph <= 6.0
        ):
            extra_note = (
                " Метиловий червоний є особливо доцільним для титрування слабкої основи "
                "сильною кислотою (pH екв. ≈ 5,0–5,5)."
            )
        return IndicatorAssessment(
            status="optimal",
            message_uk=(
                f"Оптимальний вибір: інтервал переходу індикатора «{indicator.name_uk}» "
                f"({ind_range}) добре узгоджується зі стрибком титрування "
                f"({jump_range}, pH екв. = {fmt_ua(eq_point.ph)}). "
                f"Очікується чіткий перехід забарвлення з мінімальною індикаторною похибкою."
                f"{extra_note}{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    if fit == "acceptable":
        return IndicatorAssessment(
            status="acceptable",
            message_uk=(
                f"Придатний вибір: інтервал переходу індикатора «{indicator.name_uk}» "
                f"({ind_range}) частково перекриває стрибок титрування "
                f"({jump_range}, pH екв. = {fmt_ua(eq_point.ph)}). "
                f"Зміна забарвлення фіксується поблизу точки еквівалентності, можлива незначна "
                f"індикаторна похибка.{range_note}"
            ),
            jump_ph_min=jump_low,
            jump_ph_max=jump_high,
        )

    # Пошук кращої альтернативи серед індикаторів у базі.
    alternative_names = [
        alt.name_uk
        for alt in INDICATORS.values()
        if alt.id != indicator.id
        and _indicator_matches_jump(alt, jump_low, jump_high, eq_ph=eq_point.ph) in ("optimal", "acceptable")
    ]
    suggestion = (
        f" Рекомендована альтернатива: «{alternative_names[0]}»."
        if alternative_names
        else ""
    )
    position_uk = "нижче" if indicator.ph_max < jump_low else "вище"

    return IndicatorAssessment(
        status="unsuitable",
        message_uk=(
            f"Невідповідний індикатор: інтервал переходу індикатора «{indicator.name_uk}» "
            f"({ind_range}) лежить {position_uk} стрибка титрування "
            f"({jump_range}, pH екв. = {fmt_ua(eq_point.ph)}). "
            f"Забарвлення зміниться задовго до точки еквівалентності або після неї, "
            f"що спричинить значну похибку.{suggestion}{range_note}"
        ),
        jump_ph_min=jump_low,
        jump_ph_max=jump_high,
    )


def _resolve_reagent(value: str | Reagent) -> Reagent:
    return value if isinstance(value, Reagent) else get_reagent(value)


def _resolve_indicator(value: str | Indicator) -> Indicator:
    return value if isinstance(value, Indicator) else get_indicator(value)


def simulate_titration(
    analyte_id: str | Reagent,
    analyte_volume_ml: float,
    analyte_conc_mol_l: float,
    titrant_id: str | Reagent,
    titrant_conc_mol_l: float,
    indicator_id: str | Indicator,
    max_volume_ml: float = 50.0,
    step_ml: float = 0.05,
    kw: float = KW_25C,
) -> TitrationResult:
    """Розраховує повну криву титрування, точки еквівалентності та кольори розчину."""
    analyte = _resolve_reagent(analyte_id)
    titrant = _resolve_reagent(titrant_id)
    indicator = _resolve_indicator(indicator_id)

    _validate_inputs(
        analyte, analyte_volume_ml, analyte_conc_mol_l, titrant, titrant_conc_mol_l
    )
    if max_volume_ml <= 0.0:
        raise ValueError("Максимальний об'єм бюретки має бути більшим за 0 мл.")
    if step_ml <= 0.0 or step_ml > max_volume_ml:
        raise ValueError("Крок розрахунку має бути додатним і не перевищувати об'єм бюретки.")

    n_steps = round(max_volume_ml / step_ml)
    volumes_ml = np.round(np.arange(n_steps + 1, dtype=float) * step_ml, 4)

    ph_list = [
        ph_at_volume(
            analyte,
            analyte_volume_ml,
            analyte_conc_mol_l,
            titrant,
            titrant_conc_mol_l,
            float(vol),
            kw=kw,
        )
        for vol in volumes_ml
    ]
    ph_values = np.asarray(ph_list, dtype=float)
    colors = [calculate_indicator_color(float(ph), indicator) for ph in ph_values]

    v_eq_full = (
        analyte.total_equivalents * analyte_conc_mol_l * analyte_volume_ml
    ) / (titrant.total_equivalents * titrant_conc_mol_l)

    if analyte.id in ("H2C2O4", "Na2CO3") and titrant.strength == "strong":
        v_eq_1 = 0.5 * v_eq_full
        ph_eq_1 = ph_at_volume(
            analyte,
            analyte_volume_ml,
            analyte_conc_mol_l,
            titrant,
            titrant_conc_mol_l,
            v_eq_1,
            kw=kw,
        )
        ph_eq_2 = ph_at_volume(
            analyte,
            analyte_volume_ml,
            analyte_conc_mol_l,
            titrant,
            titrant_conc_mol_l,
            v_eq_full,
            kw=kw,
        )
        eq_points = [
            EquivalencePoint(
                volume_ml=float(v_eq_1),
                ph=float(ph_eq_1),
                step=1,
                label_uk="1-ша точка еквівалентності",
                in_range=0.0 <= v_eq_1 <= max_volume_ml,
            ),
            EquivalencePoint(
                volume_ml=float(v_eq_full),
                ph=float(ph_eq_2),
                step=2,
                label_uk="2-га точка еквівалентності",
                in_range=0.0 <= v_eq_full <= max_volume_ml,
            ),
        ]
        eq_main = eq_points[-1]
    else:
        ph_eq = ph_at_volume(
            analyte,
            analyte_volume_ml,
            analyte_conc_mol_l,
            titrant,
            titrant_conc_mol_l,
            v_eq_full,
            kw=kw,
        )
        eq_main = EquivalencePoint(
            volume_ml=float(v_eq_full),
            ph=float(ph_eq),
            step=1,
            label_uk="Точка еквівалентності",
            in_range=0.0 <= v_eq_full <= max_volume_ml,
        )
        eq_points = [eq_main]

    jump_low, jump_high = _compute_jump_bounds(
        analyte,
        analyte_volume_ml,
        analyte_conc_mol_l,
        titrant,
        titrant_conc_mol_l,
        eq_main.volume_ml,
        kw=kw,
    )
    assessment = assess_indicator(
        analyte,
        titrant,
        indicator,
        eq_main,
        jump_low,
        jump_high,
        equivalence_points=eq_points,
    )

    return TitrationResult(
        analyte=analyte,
        titrant=titrant,
        indicator=indicator,
        analyte_volume_ml=float(analyte_volume_ml),
        analyte_conc_mol_l=float(analyte_conc_mol_l),
        titrant_conc_mol_l=float(titrant_conc_mol_l),
        volumes_ml=volumes_ml,
        ph_values=ph_values,
        colors=colors,
        equivalence_points=eq_points,
        initial_ph=float(ph_values[0]),
        indicator_assessment=assessment,
    )
