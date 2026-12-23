"""Банк задач і логіка оцінювання режиму «Задача» для кислотно-основного титрування.

Усі фізико-хімічні розрахунки спираються на чисті модулі `core.reagents` та
`core.titration_engine` для стандартної температури 25 °C (298,15 K).
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from core.reagents import (
    KW_25C,
    REAGENTS,
    Indicator,
    Reagent,
    get_indicator,
    get_reagent,
)
from core.titration_engine import (
    BRENT_TOL,
    PH_BRACKET_MAX,
    PH_BRACKET_MIN,
    IndicatorAssessment,
    TitrationResult,
    acid_charge_concentration,
    base_charge_concentration,
    calculate_indicator_color,
    fmt_ua,
    simulate_titration,
)

CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]

# Стандартна концентрація титранту для підбору V_eq у діапазоні 12–38 мл.
STANDARD_TITRANT_CONC_MOL_L: float = 0.10

# Пул аналітів для генерації випадкових зразків (усі навчальні типи, включно з новими).
RANDOM_ANALYTE_IDS: tuple[str, ...] = (
    "HCl",
    "HNO3",
    "H2SO4",
    "CH3COOH",
    "HCOOH",
    "H2C2O4",
    "NaOH",
    "KOH",
    "NH3_H2O",
    "NaHCO3",
    "Na2CO3",
)
RANDOM_ANALYTE_VOLUMES_ML: tuple[float, ...] = (15.0, 20.0, 25.0)


@dataclass(frozen=True)
class TitrationTask:
    """Опис однієї лабораторної задачі на визначення невідомої концентрації."""

    id: str
    variant_number: int | None
    title_uk: str
    analyte_id: str
    analyte_label_uk: str
    analyte_volume_ml: float
    true_conc_mol_l: float
    recommended_titrant_id: str
    recommended_indicator_id: str
    instruction_uk: str = ""


@dataclass(frozen=True)
class CriterionResult:
    """Результат перевірки одного з чотирьох критеріїв оцінювання."""

    key: Literal["titrant", "indicator", "titration", "calculation"]
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class TaskEvaluation:
    """Повний результат перевірки відповіді студента у режимі «Задача»."""

    task: TitrationTask
    analyte: Reagent
    titrant: Reagent
    indicator: Indicator
    titrant_conc_mol_l: float
    student_volume_ml: float
    student_conc_mol_l: float
    nu_analyte: int
    nu_titrant: int
    true_v_eq_ml: float | None
    true_ph_eq: float | None
    conc_from_student_volume_mol_l: float | None
    volume_rel_error_pct: float | None
    calc_rel_error_pct: float | None
    conc_true_rel_error_pct: float | None
    titrant_criterion: CriterionResult
    indicator_criterion: CriterionResult
    titration_criterion: CriterionResult
    calculation_criterion: CriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str

    @property
    def criteria(self) -> tuple[CriterionResult, ...]:
        """Повертає всі 4 критерії оцінювання у фіксованому порядку."""
        return (
            self.titrant_criterion,
            self.indicator_criterion,
            self.titration_criterion,
            self.calculation_criterion,
        )


def _recommended_titrant_for(analyte: Reagent) -> str:
    """Повертає рекомендований сильний титрант для заданого аналіту."""
    return "NaOH" if analyte.category == "acid" else "HCl"


def _recommended_indicator_for(analyte_id: str) -> str:
    """Повертає рекомендований індикатор при титруванні сильним титрантом (25 °C)."""
    # Для водного розчину амоніаку (pH екв. ≈ 5,28) оптимальний метиловий червоний;
    # для карбонатів (NaHCO₃, Na₂CO₃, повне титрування до CO₂, pH екв. ≈ 3,8–3,9) —
    # метиловий оранжевий; для сильних кислот/основ, H₂SO₄, CH₃COOH, HCOOH і H₂C₂O₄ — фенолфталеїн.
    if analyte_id == "NH3_H2O":
        return "methyl_red"
    if analyte_id in ("NaHCO3", "Na2CO3"):
        return "methyl_orange"
    return "phenolphthalein"


def _task_instruction_for(analyte_id: str) -> str:
    """Повертає методичну вказівку для двохосновних слабких реагентів."""
    if analyte_id == "H2C2O4":
        return "Проведіть повне титрування до другої точки еквівалентності."
    if analyte_id == "Na2CO3":
        return "Проведіть повне титрування до другої точки еквівалентності (до CO₂)."
    return ""


def _make_variant(
    number: int,
    analyte_id: str,
    analyte_volume_ml: float,
    true_conc_mol_l: float,
    instruction_uk: str = "",
) -> TitrationTask:
    analyte = get_reagent(analyte_id)
    return TitrationTask(
        id=f"V{number:02d}",
        variant_number=number,
        title_uk=f"Варіант № {number}",
        analyte_id=analyte_id,
        analyte_label_uk=f"Невідомий розчин {analyte.formula_unicode}",
        analyte_volume_ml=float(analyte_volume_ml),
        true_conc_mol_l=float(true_conc_mol_l),
        recommended_titrant_id=_recommended_titrant_for(analyte),
        recommended_indicator_id=_recommended_indicator_for(analyte_id),
        instruction_uk=instruction_uk or _task_instruction_for(analyte_id),
    )


# Банк із 15 фіксованих варіантів для аудиторної та самостійної роботи.
# Усі значення c_true підібрано так, щоб при стандартному титранті 0,10 М
# істинний об'єм повної нейтралізації V_eq лежав у межах 12–38 мл бюретки (16,80–34,50 мл).
TASK_VARIANTS: tuple[TitrationTask, ...] = (
    _make_variant(1, "HCl", 20.0, 0.085),       # V_eq = 17,00 мл (NaOH 0,10 М)
    _make_variant(2, "HNO3", 25.0, 0.124),      # V_eq = 31,00 мл (NaOH 0,10 М)
    _make_variant(3, "H2SO4", 20.0, 0.065),     # V_eq = 26,00 мл (NaOH 0,10 М, 1 : 2)
    _make_variant(4, "CH3COOH", 25.0, 0.092),   # V_eq = 23,00 мл (NaOH 0,10 М)
    _make_variant(5, "HCOOH", 20.0, 0.145),     # V_eq = 29,00 мл (NaOH 0,10 М)
    _make_variant(6, "NaOH", 25.0, 0.076),      # V_eq = 19,00 мл (HCl 0,10 М)
    _make_variant(7, "KOH", 20.0, 0.165),       # V_eq = 33,00 мл (HCl 0,10 М)
    _make_variant(8, "NH3_H2O", 25.0, 0.088),   # V_eq = 22,00 мл (HCl 0,10 М)
    _make_variant(9, "NH3_H2O", 15.0, 0.180),   # V_eq = 27,00 мл (HCl 0,10 М)
    _make_variant(10, "CH3COOH", 15.0, 0.112),  # V_eq = 16,80 мл (NaOH 0,10 М)
    _make_variant(11, "H2SO4", 15.0, 0.115),    # V_eq = 34,50 мл (NaOH 0,10 М, 1 : 2)
    _make_variant(12, "NaOH", 20.0, 0.132),     # V_eq = 26,40 мл (HCl 0,10 М)
    _make_variant(13, "H2C2O4", 20.0, 0.070),   # V_eq1 = 14,00; V_eq2 = 28,00 мл (NaOH 0,10 М, 1 : 2)
    _make_variant(14, "NaHCO3", 25.0, 0.096),   # V_eq = 24,00 мл (HCl 0,10 М, 1 : 1)
    _make_variant(15, "Na2CO3", 20.0, 0.075),   # V_eq1 = 15,00; V_eq2 = 30,00 мл (HCl 0,10 М, 1 : 2)
)


def get_task_by_id(task_id: str) -> TitrationTask:
    """Повертає фіксований варіант задачі за ідентифікатором або піднімає KeyError."""
    for task in TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> TitrationTask:
    """Генерує випадковий зразок з V_eq у зручному діапазоні 12–38 мл (0,10 М титрант)."""
    gen = rng if rng is not None else random.Random()
    analyte_id = gen.choice(RANDOM_ANALYTE_IDS)
    analyte = get_reagent(analyte_id)
    v_x = gen.choice(RANDOM_ANALYTE_VOLUMES_ML)

    # Обираємо цільовий V_eq у [14,0; 36,0] мл і округлюємо c_true до 0,001 М.
    c_true = 0.0
    for _ in range(16):
        v_eq_target = gen.uniform(14.0, 36.0)
        candidate = round(
            (v_eq_target * STANDARD_TITRANT_CONC_MOL_L)
            / (analyte.total_equivalents * v_x),
            3,
        )
        v_eq_check = (
            analyte.total_equivalents * candidate * v_x
        ) / STANDARD_TITRANT_CONC_MOL_L
        if 12.0 <= v_eq_check <= 38.0 and candidate >= 0.01:
            c_true = candidate
            break
    else:
        # Гарантований безпечний варіант у середині діапазону.
        c_true = round(
            (24.0 * STANDARD_TITRANT_CONC_MOL_L) / (analyte.total_equivalents * v_x),
            3,
        )

    return TitrationTask(
        id=f"RND-{gen.randrange(16**6):06X}",
        variant_number=None,
        title_uk="Випадковий зразок",
        analyte_id=analyte_id,
        analyte_label_uk=f"Невідомий розчин {analyte.formula_unicode}",
        analyte_volume_ml=float(v_x),
        true_conc_mol_l=float(c_true),
        recommended_titrant_id=_recommended_titrant_for(analyte),
        recommended_indicator_id=_recommended_indicator_for(analyte_id),
        instruction_uk=_task_instruction_for(analyte_id),
    )


def stoichiometric_coefficients(analyte: Reagent, titrant: Reagent) -> tuple[int, int]:
    """Повертає скорочені стехіометричні коефіцієнти (ν_x, ν_титр).

    Наприклад:
    - для H₂SO₄ + NaOH: (1, 2);
    - для NaOH + H₂SO₄: (2, 1);
    - для HCl + NaOH: (1, 1).
    """
    if analyte.category == titrant.category:
        return (1, 1)
    g = math.gcd(analyte.total_equivalents, titrant.total_equivalents)
    return (titrant.total_equivalents // g, analyte.total_equivalents // g)


def calculate_analyte_concentration(
    titrant_conc_mol_l: float,
    titrant_volume_ml: float,
    analyte_volume_ml: float,
    nu_analyte: int = 1,
    nu_titrant: int = 1,
) -> float:
    """Обчислює концентрацію аналіту за точною стехіометричною формулою:

        c_x = (c_титр · V_титр / V_x) · (ν_x / ν_титр)
    """
    if analyte_volume_ml <= 0.0:
        raise ValueError("Об'єм аналіту V_x має бути більшим за 0 мл.")
    if nu_analyte <= 0 or nu_titrant <= 0:
        raise ValueError("Стехіометричні коефіцієнти мають бути натуральними числами.")
    if titrant_conc_mol_l < 0.0 or titrant_volume_ml < 0.0:
        raise ValueError("Концентрація та об'єм титранту не можуть бути від'ємними.")
    return (
        (titrant_conc_mol_l * titrant_volume_ml) / analyte_volume_ml
    ) * (nu_analyte / nu_titrant)


def _solve_same_category_ph(
    analyte: Reagent,
    c_analyte: float,
    titrant: Reagent,
    c_titrant: float,
    kw: float = KW_25C,
) -> float:
    """Точний розв'язок електронейтральності для суміші двох кислот або двох основ."""
    if analyte.category == "acid":
        def residual(ph: float) -> float:
            h_conc = 10.0 ** (-ph)
            oh_conc = kw / h_conc
            z1 = acid_charge_concentration(analyte, c_analyte, h_conc)
            z2 = acid_charge_concentration(titrant, c_titrant, h_conc)
            return h_conc - oh_conc - z1 - z2
    else:
        def residual(ph: float) -> float:
            h_conc = 10.0 ** (-ph)
            oh_conc = kw / h_conc
            z1 = base_charge_concentration(analyte, c_analyte, h_conc, kw=kw)
            z2 = base_charge_concentration(titrant, c_titrant, h_conc, kw=kw)
            return h_conc + z1 + z2 - oh_conc

    f_low = residual(PH_BRACKET_MIN)
    f_high = residual(PH_BRACKET_MAX)
    if f_low == 0.0:
        return PH_BRACKET_MIN
    if f_high == 0.0:
        return PH_BRACKET_MAX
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


def simulate_task_titration(
    task: TitrationTask,
    titrant_id: str | Reagent,
    titrant_conc_mol_l: float,
    indicator_id: str | Indicator,
    max_volume_ml: float = 50.0,
    step_ml: float = 0.05,
    kw: float = KW_25C,
) -> TitrationResult:
    """Симулює дослід у режимі «Задача», не блокуючи помилковий вибір титранту.

    Якщо обрано титрант протилежного характеру — делегує у `simulate_titration()`.
    Якщо обрано кислоту до кислоти або основу до основи — обчислює точний pH
    суміші без точки еквівалентності.
    """
    analyte = get_reagent(task.analyte_id)
    titrant = titrant_id if isinstance(titrant_id, Reagent) else get_reagent(titrant_id)
    indicator = (
        indicator_id if isinstance(indicator_id, Indicator) else get_indicator(indicator_id)
    )

    if analyte.category != titrant.category:
        return simulate_titration(
            analyte_id=analyte,
            analyte_volume_ml=task.analyte_volume_ml,
            analyte_conc_mol_l=task.true_conc_mol_l,
            titrant_id=titrant,
            titrant_conc_mol_l=titrant_conc_mol_l,
            indicator_id=indicator,
            max_volume_ml=max_volume_ml,
            step_ml=step_ml,
            kw=kw,
        )

    if titrant_conc_mol_l <= 0.0:
        raise ValueError("Концентрація титранту має бути більшою за 0 моль/л.")
    if max_volume_ml <= 0.0:
        raise ValueError("Максимальний об'єм бюретки має бути більшим за 0 мл.")
    if step_ml <= 0.0 or step_ml > max_volume_ml:
        raise ValueError("Крок розрахунку має бути додатним і не перевищувати об'єм бюретки.")

    n_steps = round(max_volume_ml / step_ml)
    volumes_ml = np.round(np.arange(n_steps + 1, dtype=float) * step_ml, 4)

    ph_list: list[float] = []
    for vol in volumes_ml:
        v_t = float(vol)
        v_total = task.analyte_volume_ml + v_t
        c_an = task.true_conc_mol_l * (task.analyte_volume_ml / v_total)
        c_ti = titrant_conc_mol_l * (v_t / v_total)
        ph_list.append(_solve_same_category_ph(analyte, c_an, titrant, c_ti, kw=kw))

    ph_values = np.asarray(ph_list, dtype=float)
    colors = [calculate_indicator_color(float(ph), indicator) for ph in ph_values]

    char_uk = "кислоти" if analyte.category == "acid" else "основи"
    need_uk = "основу" if analyte.category == "acid" else "кислоту"
    assessment = IndicatorAssessment(
        status="unsuitable",
        message_uk=(
            f"Реакція нейтралізації не відбувається: у колбі й у бюретці містяться "
            f"{char_uk} ({analyte.formula_unicode} та {titrant.formula_unicode}). "
            f"Для визначення концентрації оберіть як титрант {need_uk}."
        ),
        jump_ph_min=None,
        jump_ph_max=None,
    )

    return TitrationResult(
        analyte=analyte,
        titrant=titrant,
        indicator=indicator,
        analyte_volume_ml=float(task.analyte_volume_ml),
        analyte_conc_mol_l=float(task.true_conc_mol_l),
        titrant_conc_mol_l=float(titrant_conc_mol_l),
        volumes_ml=volumes_ml,
        ph_values=ph_values,
        colors=colors,
        equivalence_points=[],
        initial_ph=float(ph_values[0]),
        indicator_assessment=assessment,
    )


def _fmt_conc(value: float) -> str:
    """Форматує молярну концентрацію (3 знаки після коми) з десятковою комою."""
    return fmt_ua(value, 3)


def evaluate_task_submission(
    task: TitrationTask,
    titrant_id: str | Reagent,
    titrant_conc_mol_l: float,
    indicator_id: str | Indicator,
    student_volume_ml: float,
    student_conc_mol_l: float,
    max_volume_ml: float = 50.0,
) -> TaskEvaluation:
    """Оцінює відповідь студента окремо за 4 критеріями з детальним розбором українською."""
    analyte = get_reagent(task.analyte_id)
    titrant = titrant_id if isinstance(titrant_id, Reagent) else get_reagent(titrant_id)
    indicator = (
        indicator_id if isinstance(indicator_id, Indicator) else get_indicator(indicator_id)
    )
    nu_x, nu_t = stoichiometric_coefficients(analyte, titrant)
    same_category = analyte.category == titrant.category

    if same_category:
        kind_uk = "кислота" if analyte.category == "acid" else "основа"
        need_uk = "основу (наприклад, NaOH)" if analyte.category == "acid" else "кислоту (наприклад, HCl)"
        titrant_crit = CriterionResult(
            key="titrant",
            title_uk="1. Вибір титранту",
            status="error",
            summary_uk="Невірно",
            detail_uk=(
                f"Реакція нейтралізації не відбувається: аналіт ({analyte.formula_unicode}) "
                f"і обраний титрант ({titrant.formula_unicode}) — обидва {kind_uk}. "
                f"Оберіть як титрант сильну {need_uk}."
            ),
        )
        indicator_crit = CriterionResult(
            key="indicator",
            title_uk="2. Вибір індикатора",
            status="error",
            summary_uk="Не застосовно",
            detail_uk=(
                f"Оцінити придатність індикатора «{indicator.name_uk}» неможливо, "
                "оскільки без реакції нейтралізації стрибок pH відсутній."
            ),
        )
        titration_crit = CriterionResult(
            key="titration",
            title_uk="3. Точність титрування",
            status="error",
            summary_uk="Неможливо оцінити",
            detail_uk=(
                "Істинна точка еквівалентності відсутня через невідповідний тип титранту. "
                "Змініть титрант і повторіть дослід."
            ),
        )
        calculation_crit = CriterionResult(
            key="calculation",
            title_uk="4. Точність обчислення концентрації",
            status="error",
            summary_uk="Неможливо оцінити",
            detail_uk=(
                "Спочатку оберіть титрант протилежного хімічного характеру та проведіть титрування. "
                f"Істинна концентрація аналіту: c = {_fmt_conc(task.true_conc_mol_l)} моль/л."
            ),
        )
        return TaskEvaluation(
            task=task,
            analyte=analyte,
            titrant=titrant,
            indicator=indicator,
            titrant_conc_mol_l=float(titrant_conc_mol_l),
            student_volume_ml=float(student_volume_ml),
            student_conc_mol_l=float(student_conc_mol_l),
            nu_analyte=nu_x,
            nu_titrant=nu_t,
            true_v_eq_ml=None,
            true_ph_eq=None,
            conc_from_student_volume_mol_l=None,
            volume_rel_error_pct=None,
            calc_rel_error_pct=None,
            conc_true_rel_error_pct=None,
            titrant_criterion=titrant_crit,
            indicator_criterion=indicator_crit,
            titration_criterion=titration_crit,
            calculation_criterion=calculation_crit,
            overall_passed=False,
            overall_status="failed",
            overall_summary_uk=(
                "Задача не зарахована: обрано титрант того самого характеру, що й аналіт."
            ),
        )

    # Коректна кислотно-основна пара: виконуємо точний розрахунок.
    result = simulate_titration(
        analyte_id=analyte,
        analyte_volume_ml=task.analyte_volume_ml,
        analyte_conc_mol_l=task.true_conc_mol_l,
        titrant_id=titrant,
        titrant_conc_mol_l=titrant_conc_mol_l,
        indicator_id=indicator,
        max_volume_ml=max_volume_ml,
        step_ml=0.05,
    )
    eq = result.equivalence_points[-1]
    assessment = result.indicator_assessment
    true_v_eq = float(eq.volume_ml)
    true_ph_eq = float(eq.ph)

    # --- Критерій 1: Вибір титранту ---
    rec_titrant = get_reagent(task.recommended_titrant_id)
    if titrant.strength == "weak":
        pair_note = (
            "У парі слабкого аналіту та слабкого титранту стрибок pH практично відсутній, "
            "тому візуальне титрування непридатне."
            if analyte.strength == "weak"
            else "Слабкий титрант звужує стрибок pH і знижує точність визначення кінцевої точки."
        )
        titrant_crit = CriterionResult(
            key="titrant",
            title_uk="1. Вибір титранту",
            status="warning",
            summary_uk="Зауваження",
            detail_uk=(
                f"Обрано слабкий титрант {titrant.formula_unicode} ({titrant.name_uk}). "
                f"{pair_note} Рекомендовано сильний титрант — {rec_titrant.formula_unicode}."
            ),
        )
    elif not eq.in_range:
        titrant_crit = CriterionResult(
            key="titrant",
            title_uk="1. Вибір титранту",
            status="warning",
            summary_uk="Зауваження",
            detail_uk=(
                f"Тип титранту {titrant.formula_unicode} обрано правильно, але за концентрації "
                f"{fmt_ua(titrant_conc_mol_l, 2)} М істинний об'єм еквівалентності становить "
                f"{fmt_ua(true_v_eq, 2)} мл і виходить за межі бюретки ({fmt_ua(max_volume_ml, 1)} мл). "
                "Збільште концентрацію титранту."
            ),
        )
    else:
        titrant_crit = CriterionResult(
            key="titrant",
            title_uk="1. Вибір титранту",
            status="excellent",
            summary_uk="Правильно",
            detail_uk=(
                f"Обрано сильний титрант {titrant.formula_unicode} ({titrant.name_uk}, "
                f"{fmt_ua(titrant_conc_mol_l, 2)} М), який забезпечує чіткий стрибок pH "
                f"і зручний об'єм титрування (V екв. = {fmt_ua(true_v_eq, 2)} мл)."
            ),
        )

    # --- Критерій 2: Вибір індикатора ---
    ind_range = f"pH {fmt_ua(indicator.ph_min, 1)}–{fmt_ua(indicator.ph_max, 1)}"
    # Для задачі з Na₂CO₃ потрібно дотитрувати до 2-ї точки еквівалентності (CO₂, pH ≈ 3,9),
    # тому фенолфталеїн (фіксує лише 1-шу точку, pH ≈ 8,3) вважається невідповідним.
    if analyte.id == "Na2CO3" and indicator.id == "phenolphthalein":
        indicator_crit = CriterionResult(
            key="indicator",
            title_uk="2. Вибір індикатора",
            status="error",
            summary_uk="Не підходить",
            detail_uk=(
                "У цій задачі потрібно провести повне титрування Na₂CO₃ до 2-ї точки "
                "еквівалентності (утворення CO₂↑, pH екв. 2 ≈ 3,9). «Фенолфталеїн» "
                "знебарвлюється вже в 1-й точці еквівалентності (утворення NaHCO₃, pH ≈ 8,3), "
                "що дає вдвічі занижений об'єм титранту. Оберіть «Метиловий оранжевий»."
            ),
        )
    elif assessment.status in ("optimal", "acceptable"):
        jump_str = (
            f"pH {fmt_ua(assessment.jump_ph_min, 2)}–{fmt_ua(assessment.jump_ph_max, 2)}"
            if assessment.jump_ph_min is not None and assessment.jump_ph_max is not None
            else "—"
        )
        quality_note = (
            "оптимально відповідає" if assessment.status == "optimal" else "задовільно перекриває"
        )
        indicator_crit = CriterionResult(
            key="indicator",
            title_uk="2. Вибір індикатора",
            status="excellent",
            summary_uk="Підходить",
            detail_uk=(
                f"Індикатор «{indicator.name_uk}» ({ind_range}) {quality_note} стрибок титрування "
                f"({jump_str}, pH екв. = {fmt_ua(true_ph_eq, 2)})."
            ),
        )
    else:
        indicator_crit = CriterionResult(
            key="indicator",
            title_uk="2. Вибір індикатора",
            status="error",
            summary_uk="Не підходить",
            detail_uk=assessment.message_uk,
        )

    # --- Критерій 3: Точність титрування ---
    if student_volume_ml <= 0.0:
        vol_rel_err: float | None = None
        titration_crit = CriterionResult(
            key="titration",
            title_uk="3. Точність титрування",
            status="error",
            summary_uk="Не введено об'єм",
            detail_uk=(
                "Введіть витрачений об'єм титранту V титр. з бюретки (більший за 0,00 мл). "
                f"Істинний об'єм еквівалентності: {fmt_ua(true_v_eq, 2)} мл."
            ),
        )
    else:
        vol_diff = student_volume_ml - true_v_eq
        vol_rel_err = abs(vol_diff) / true_v_eq * 100.0
        if vol_rel_err <= 2.0:
            titration_crit = CriterionResult(
                key="titration",
                title_uk="3. Точність титрування",
                status="excellent",
                summary_uk="Відмінно",
                detail_uk=(
                    f"Введений об'єм V студ. = {fmt_ua(student_volume_ml, 2)} мл майже збігається "
                    f"з істинним V екв. = {fmt_ua(true_v_eq, 2)} мл "
                    f"(похибка {fmt_ua(vol_rel_err, 2)}%, допуск ≤ 2%)."
                ),
            )
        elif vol_rel_err <= 5.0:
            direction_uk = "перетитровано" if vol_diff > 0 else "недотитровано"
            titration_crit = CriterionResult(
                key="titration",
                title_uk="3. Точність титрування",
                status="passed",
                summary_uk="Зараховано",
                detail_uk=(
                    f"Введений об'єм V студ. = {fmt_ua(student_volume_ml, 2)} мл при "
                    f"V екв. = {fmt_ua(true_v_eq, 2)} мл (відхилення {fmt_ua(vol_diff, 2)} мл, "
                    f"похибка {fmt_ua(vol_rel_err, 2)}% — у межах 2–5%, дещо {direction_uk})."
                ),
            )
        else:
            summary_uk = "Перетитровано" if vol_diff > 0 else "Недотитровано"
            ind_hint = (
                " Зверніть увагу: невідповідний індикатор призвів до передчасної або запізнілої "
                "зміни кольору."
                if assessment.status == "unsuitable"
                else " Зупиняйте подачу титранту одразу при появі стійкої зміни забарвлення, "
                "використовуючи додавання по одній краплі (+0,05 мл)."
            )
            titration_crit = CriterionResult(
                key="titration",
                title_uk="3. Точність титрування",
                status="error",
                summary_uk=summary_uk,
                detail_uk=(
                    f"Введений об'єм V студ. = {fmt_ua(student_volume_ml, 2)} мл суттєво "
                    f"відрізняється від V екв. = {fmt_ua(true_v_eq, 2)} мл "
                    f"(відхилення {fmt_ua(vol_diff, 2)} мл, похибка {fmt_ua(vol_rel_err, 2)}% > 5%)."
                    f"{ind_hint}"
                ),
            )

    # --- Критерій 4: Точність обчислення концентрації ---
    conc_from_vol: float | None = None
    calc_rel_err: float | None = None
    conc_true_rel_err: float | None = None

    if student_volume_ml > 0.0:
        conc_from_vol = calculate_analyte_concentration(
            titrant_conc_mol_l=titrant_conc_mol_l,
            titrant_volume_ml=student_volume_ml,
            analyte_volume_ml=task.analyte_volume_ml,
            nu_analyte=nu_x,
            nu_titrant=nu_t,
        )

    if student_conc_mol_l <= 0.0:
        calculation_crit = CriterionResult(
            key="calculation",
            title_uk="4. Точність обчислення концентрації",
            status="error",
            summary_uk="Не введено концентрацію",
            detail_uk=(
                "Введіть обчислене значення концентрації cₓ (більше за 0,000 моль/л). "
                f"Істинна концентрація зразка: {_fmt_conc(task.true_conc_mol_l)} моль/л."
            ),
        )
    elif conc_from_vol is None:
        conc_true_rel_err = abs(student_conc_mol_l - task.true_conc_mol_l) / task.true_conc_mol_l * 100.0
        calculation_crit = CriterionResult(
            key="calculation",
            title_uk="4. Точність обчислення концентрації",
            status="error",
            summary_uk="Немає об'єму для звірки",
            detail_uk=(
                f"Неможливо перевірити розрахунок без введеного об'єму V титр. "
                f"Істинна концентрація зразка: {_fmt_conc(task.true_conc_mol_l)} моль/л."
            ),
        )
    else:
        calc_rel_err = abs(student_conc_mol_l - conc_from_vol) / conc_from_vol * 100.0
        conc_true_rel_err = (
            abs(student_conc_mol_l - task.true_conc_mol_l) / task.true_conc_mol_l * 100.0
        )
        # Допуск на округлення до 0,001 моль/л.
        calc_ok = calc_rel_err <= 1.5 or abs(student_conc_mol_l - conc_from_vol) <= 0.0015

        # Діагностика типової помилки: пропущений стехіометричний множник (ν_x / ν_титр).
        no_stoich = (titrant_conc_mol_l * student_volume_ml) / task.analyte_volume_ml
        missed_stoich = (
            nu_x != nu_t
            and abs(student_conc_mol_l - no_stoich) / no_stoich <= 0.025
        )

        if calc_ok and conc_true_rel_err <= 2.0:
            calculation_crit = CriterionResult(
                key="calculation",
                title_uk="4. Точність обчислення концентрації",
                status="excellent",
                summary_uk="Відмінно",
                detail_uk=(
                    f"Ваша відповідь cₓ = {_fmt_conc(student_conc_mol_l)} моль/л точно відповідає "
                    f"розрахунку за формулою ({_fmt_conc(conc_from_vol)} моль/л) та істинній "
                    f"концентрації ({_fmt_conc(task.true_conc_mol_l)} моль/л, похибка "
                    f"{fmt_ua(conc_true_rel_err, 2)}%)."
                ),
            )
        elif calc_ok and conc_true_rel_err <= 5.0:
            calculation_crit = CriterionResult(
                key="calculation",
                title_uk="4. Точність обчислення концентрації",
                status="passed",
                summary_uk="Зараховано",
                detail_uk=(
                    f"Розрахунок за вашим об'ємом виконано правильно ({_fmt_conc(conc_from_vol)} моль/л). "
                    f"Відхилення від істинної концентрації ({_fmt_conc(task.true_conc_mol_l)} моль/л) "
                    f"становить {fmt_ua(conc_true_rel_err, 2)}% (у межах допуску ≤ 5%)."
                ),
            )
        elif calc_ok:
            calculation_crit = CriterionResult(
                key="calculation",
                title_uk="4. Точність обчислення концентрації",
                status="warning",
                summary_uk="Формула правильна, похибка титрування",
                detail_uk=(
                    f"Арифметику за вашим об'ємом V студ. = {fmt_ua(student_volume_ml, 2)} мл виконано "
                    f"правильно (очікувано {_fmt_conc(conc_from_vol)} моль/л). "
                    f"Похибка відносно істинної концентрації ({_fmt_conc(task.true_conc_mol_l)} моль/л, "
                    f"{fmt_ua(conc_true_rel_err, 2)}%) зумовлена виключно неточним титруванням."
                ),
            )
        elif missed_stoich:
            calculation_crit = CriterionResult(
                key="calculation",
                title_uk="4. Точність обчислення концентрації",
                status="error",
                summary_uk="Помилка стехіометрії",
                detail_uk=(
                    f"Ймовірно, пропущено стехіометричний множник νₓ / ν титр. = {nu_x} / {nu_t}! "
                    f"Без нього виходить {_fmt_conc(no_stoich)} моль/л, тоді як правильний "
                    f"розрахунок за вашим об'ємом дає {_fmt_conc(conc_from_vol)} моль/л "
                    f"(істинне значення: {_fmt_conc(task.true_conc_mol_l)} моль/л)."
                ),
            )
        else:
            calculation_crit = CriterionResult(
                key="calculation",
                title_uk="4. Точність обчислення концентрації",
                status="error",
                summary_uk="Арифметична помилка",
                detail_uk=(
                    f"Введена відповідь cₓ = {_fmt_conc(student_conc_mol_l)} моль/л не збігається "
                    f"з розрахунком за вашим об'ємом ({_fmt_conc(conc_from_vol)} моль/л, "
                    f"розбіжність {fmt_ua(calc_rel_err, 2)}%). Перевірте підстановку та множник "
                    f"νₓ / ν титр. = {nu_x} / {nu_t}. Істинне значення: "
                    f"{_fmt_conc(task.true_conc_mol_l)} моль/л."
                ),
            )

    has_error = any(
        c.status == "error"
        for c in (titrant_crit, indicator_crit, titration_crit, calculation_crit)
    )
    has_warning = any(
        c.status == "warning"
        for c in (titrant_crit, indicator_crit, titration_crit, calculation_crit)
    )
    overall_passed = (
        not has_error
        and titration_crit.status in ("excellent", "passed")
        and calculation_crit.status in ("excellent", "passed")
    )

    if (
        overall_passed
        and titration_crit.status == "excellent"
        and calculation_crit.status == "excellent"
        and not has_warning
    ):
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = (
            "Відмінно! Титрант та індикатор підібрано правильно, титрування й обчислення виконано точно."
        )
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = (
            "Зараховано! Незначні відхилення або зауваження наведено у розборі нижче."
        )
    else:
        overall_status = "failed"
        overall_summary_uk = (
            "Потрібно доопрацювати: зверніть увагу на пункти з помилками у розборі нижче."
        )

    return TaskEvaluation(
        task=task,
        analyte=analyte,
        titrant=titrant,
        indicator=indicator,
        titrant_conc_mol_l=float(titrant_conc_mol_l),
        student_volume_ml=float(student_volume_ml),
        student_conc_mol_l=float(student_conc_mol_l),
        nu_analyte=nu_x,
        nu_titrant=nu_t,
        true_v_eq_ml=true_v_eq,
        true_ph_eq=true_ph_eq,
        conc_from_student_volume_mol_l=conc_from_vol,
        volume_rel_error_pct=vol_rel_err,
        calc_rel_error_pct=calc_rel_err,
        conc_true_rel_error_pct=conc_true_rel_err,
        titrant_criterion=titrant_crit,
        indicator_criterion=indicator_crit,
        titration_criterion=titration_crit,
        calculation_criterion=calculation_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
