"""Банк задач і логіка оцінювання для модуля «⚡ Кінетика» у ChemBench.

Містить 12 фіксованих варіантів (Типи А, Б, В) та генератор випадкових зразків:
- Тип А (№ 1–4): визначення k або часу напівперетворення t₁/₂ (0-й, 1-й, 2-й порядки);
- Тип Б (№ 5–8): визначення енергії активації Ea (кДж/моль) за рівнянням Арреніуса;
- Тип В (№ 9–12): розрахунок прискорення реакції від каталізатора чи нагрівання.

Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from core.formatting import format_scientific_ua
from core.kinetics_engine import (
    KELVIN_OFFSET,
    R_J_MOL_K,
    REACTIONS,
    ReactionOrder,
    arrhenius_ea_from_two_points,
    catalytic_rate_factor,
    fmt_ua,
    half_life,
    temperature_rate_factor,
)

TaskCategory = Literal["order_rate", "arrhenius_ea", "speedup_factor"]
CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]

CATEGORY_LABELS_UK: dict[TaskCategory, str] = {
    "order_rate": "Тип А: Кінетичні рівняння та час напівперетворення (0 / 1 / 2 порядок)",
    "arrhenius_ea": "Тип Б: Енергія активації Ea за двома температурами (рівняння Арреніуса)",
    "speedup_factor": "Тип В: Прискорення реакції (каталізатор або зміна температури)",
}


@dataclass(frozen=True)
class KineticsTask:
    """Опис однієї розрахункової задачі з хімічної кінетики."""

    id: str
    variant_number: int | None
    title_uk: str
    category: TaskCategory
    reaction_id: str
    order: ReactionOrder
    c0_mol_l: float
    temp_c: float
    use_catalyst: bool
    prompt_uk: str
    formula_latex: str
    substitution_latex: str
    target_symbol_uk: str
    target_unit_uk: str
    expected_answer: float
    kj_j_trap_answer: float | None = None
    celsius_trap_answer: float | None = None


@dataclass(frozen=True)
class KineticsCriterionResult:
    """Результат перевірки одного з 3 критеріїв оцінювання."""

    key: Literal["method", "units", "accuracy"]
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class KineticsTaskEvaluation:
    """Повний результат перевірки відповіді студента у режимі «Задача»."""

    task: KineticsTask
    selected_category: TaskCategory
    student_answer: float
    expected_answer: float
    rel_error_pct: float
    detected_unit_error: bool
    detected_celsius_error: bool
    method_criterion: KineticsCriterionResult
    units_criterion: KineticsCriterionResult
    accuracy_criterion: KineticsCriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str

    @property
    def criteria(self) -> tuple[KineticsCriterionResult, ...]:
        return (self.method_criterion, self.units_criterion, self.accuracy_criterion)


def _ltx_ua(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def _make_type_a_half_life(
    task_id: str,
    number: int | None,
    title_uk: str,
    reaction_id: str,
    c0: float,
    k_val: float,
    temp_c: float,
) -> KineticsTask:
    spec = REACTIONS[reaction_id]
    ans = half_life(spec.order, k_val, c0)
    k_str = format_scientific_ua(k_val)
    if spec.order == 0:
        f_ltx = r"t_{1/2} = \frac{c_0}{2 \cdot k}"
        s_ltx = rf"t_{{1/2}} = \frac{{{_ltx_ua(c0, 2)}}}{{2 \cdot {_ltx_ua(k_val, 3)}}} = \; ?"
        extra = f"початкова концентрація c₀ = {fmt_ua(c0, 2)} моль/л, "
    elif spec.order == 1:
        f_ltx = r"t_{1/2} = \frac{\ln 2}{k}"
        s_ltx = rf"t_{{1/2}} = \frac{{0{{,}}6931}}{{{_ltx_ua(k_val, 4)}}} = \; ?"
        extra = ""
    else:
        f_ltx = r"t_{1/2} = \frac{1}{k \cdot c_0}"
        s_ltx = rf"t_{{1/2}} = \frac{{1}}{{{_ltx_ua(k_val, 3)} \cdot {_ltx_ua(c0, 2)}}} = \; ?"
        extra = f"початкова концентрація c₀ = {fmt_ua(c0, 2)} моль/л, "

    prompt = (
        f"Для реакції {spec.equation_unicode} ({spec.order}-й порядок) {extra}"
        f"константа швидкості k = {k_str} {spec.k_unit_uk}. "
        "Обчисліть час напівперетворення t₁/₂ (с)."
    )
    return KineticsTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="order_rate",
        reaction_id=reaction_id,
        order=spec.order,
        c0_mol_l=c0,
        temp_c=temp_c,
        use_catalyst=False,
        prompt_uk=prompt,
        formula_latex=f_ltx,
        substitution_latex=s_ltx,
        target_symbol_uk="t₁/₂",
        target_unit_uk="с",
        expected_answer=ans,
    )


def _make_type_a_find_k_first(
    task_id: str,
    number: int | None,
    title_uk: str,
    reaction_id: str,
    c0: float,
    ct: float,
    t_s: float,
    temp_c: float,
) -> KineticsTask:
    spec = REACTIONS[reaction_id]
    ans = math.log(c0 / ct) / t_s
    prompt = (
        f"У кінетичному досліді розкладу {spec.equation_unicode} (1-й порядок) "
        f"концентрація реагенту зменшилася з c₀ = {fmt_ua(c0, 2)} моль/л до "
        f"c(t) = {fmt_ua(ct, 2)} моль/л за t = {fmt_ua(t_s, 1)} с. "
        "Знайдіть константу швидкості k (с⁻¹)."
    )
    return KineticsTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="order_rate",
        reaction_id=reaction_id,
        order=1,
        c0_mol_l=c0,
        temp_c=temp_c,
        use_catalyst=False,
        prompt_uk=prompt,
        formula_latex=r"k = \frac{\ln(c_0 / c(t))}{t}",
        substitution_latex=rf"k = \frac{{\ln({_ltx_ua(c0, 2)} / {_ltx_ua(ct, 2)})}}{{{_ltx_ua(t_s, 1)}}} = \; ?",
        target_symbol_uk="k",
        target_unit_uk="с⁻¹",
        expected_answer=ans,
    )


def _make_type_b_ea(
    task_id: str,
    number: int | None,
    title_uk: str,
    reaction_id: str,
    k1: float,
    k2: float,
    t1_c_or_k: float,
    t2_c_or_k: float,
    in_celsius: bool,
) -> KineticsTask:
    spec = REACTIONS[reaction_id]
    t1_k = t1_c_or_k + KELVIN_OFFSET if in_celsius else t1_c_or_k
    t2_k = t2_c_or_k + KELVIN_OFFSET if in_celsius else t2_c_or_k
    ans_kj = arrhenius_ea_from_two_points(k1, t1_k, k2, t2_k)
    kj_trap = ans_kj * 1000.0  # Якщо забули поділити на 1000 (відповідь у Дж/моль замість кДж/моль).
    c_trap = None
    if in_celsius and abs(t1_c_or_k) > 1e-6 and abs(t2_c_or_k) > 1e-6:
        inv_c = (1.0 / t1_c_or_k) - (1.0 / t2_c_or_k)
        if abs(inv_c) > 1e-9:
            c_trap = (R_J_MOL_K * math.log(k2 / k1)) / inv_c / 1000.0

    t1_txt = f"t₁ = {fmt_ua(t1_c_or_k, 1)} °C" if in_celsius else f"T₁ = {fmt_ua(t1_k, 1)} К"
    t2_txt = f"t₂ = {fmt_ua(t2_c_or_k, 1)} °C" if in_celsius else f"T₂ = {fmt_ua(t2_k, 1)} К"
    prompt = (
        f"Для реакції {spec.equation_unicode} виміряно константи швидкості: "
        f"k₁ = {format_scientific_ua(k1)} {spec.k_unit_uk} при {t1_txt} та "
        f"k₂ = {format_scientific_ua(k2)} {spec.k_unit_uk} при {t2_txt}. "
        "За рівнянням Арреніуса визначте енергію активації Ea (кДж/моль)."
    )
    f_ltx = r"E_a = \frac{R \cdot \ln(k_2 / k_1)}{\frac{1}{T_1} - \frac{1}{T_2}} \cdot 10^{-3}"
    k1_ltx = f"{k1:.2e}".replace(".", "{,}").replace("e-0", r" \cdot 10^{-").replace("e-", r" \cdot 10^{-").replace("e+0", r" \cdot 10^{").replace("e+", r" \cdot 10^{") + "}"
    k2_ltx = f"{k2:.2e}".replace(".", "{,}").replace("e-0", r" \cdot 10^{-").replace("e-", r" \cdot 10^{-").replace("e+0", r" \cdot 10^{").replace("e+", r" \cdot 10^{") + "}"
    s_ltx = (
        rf"E_a = \frac{{8{{,}}31446 \cdot \ln\left(\frac{{{k2_ltx}}}{{{k1_ltx}}}\right)}}"
        rf"{{\frac{{1}}{{{_ltx_ua(t1_k, 2)}}} - \frac{{1}}{{{_ltx_ua(t2_k, 2)}}}}} \cdot 10^{{-3}} = \; ?"
    )
    return KineticsTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="arrhenius_ea",
        reaction_id=reaction_id,
        order=spec.order,
        c0_mol_l=1.0,
        temp_c=t1_k - KELVIN_OFFSET,
        use_catalyst=False,
        prompt_uk=prompt,
        formula_latex=f_ltx,
        substitution_latex=s_ltx,
        target_symbol_uk="Ea",
        target_unit_uk="кДж/моль",
        expected_answer=ans_kj,
        kj_j_trap_answer=kj_trap,
        celsius_trap_answer=c_trap,
    )


def _make_type_c_catalyst(
    task_id: str,
    number: int | None,
    title_uk: str,
    reaction_id: str,
    delta_ea_kj: float,
    t_c_or_k: float,
    in_celsius: bool,
) -> KineticsTask:
    spec = REACTIONS[reaction_id]
    t_k = t_c_or_k + KELVIN_OFFSET if in_celsius else t_c_or_k
    ans = catalytic_rate_factor(delta_ea_kj, t_k)
    kj_trap = math.exp(delta_ea_kj / (R_J_MOL_K * t_k))  # Забули ×1000 (≈ 1,00).
    c_trap = None
    if in_celsius and abs(t_c_or_k) > 1e-6:
        exp_c = (delta_ea_kj * 1000.0) / (R_J_MOL_K * t_c_or_k)
        c_trap = math.exp(max(-50.0, min(50.0, exp_c)))

    t_txt = f"t = {fmt_ua(t_c_or_k, 1)} °C" if in_celsius else f"T = {fmt_ua(t_k, 1)} К"
    prompt = (
        f"При додаванні каталізатора до реакції {spec.equation_unicode} "
        f"енергія активації знизилася на ΔEa = {fmt_ua(delta_ea_kj, 1)} кДж/моль "
        f"за температури {t_txt} (передекспонента A незмінна). "
        "У скільки разів зросте швидкість реакції (k(кат) / k)?"
    )
    return KineticsTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="speedup_factor",
        reaction_id=reaction_id,
        order=spec.order,
        c0_mol_l=1.0,
        temp_c=t_k - KELVIN_OFFSET,
        use_catalyst=True,
        prompt_uk=prompt,
        formula_latex=r"\frac{k_{\text{кат}}}{k} = \exp\left(\frac{\Delta E_a \cdot 10^3}{R \cdot T}\right)",
        substitution_latex=(
            rf"\frac{{k_{{\text{{кат}}}}}}{{k}} = \exp\left("
            rf"\frac{{{_ltx_ua(delta_ea_kj, 1)} \cdot 10^3}}{{8{{,}}31446 \cdot {_ltx_ua(t_k, 2)}}}\right) = \; ?"
        ),
        target_symbol_uk="k(кат) / k",
        target_unit_uk="разів",
        expected_answer=ans,
        kj_j_trap_answer=kj_trap,
        celsius_trap_answer=c_trap,
    )


def _make_type_c_temp(
    task_id: str,
    number: int | None,
    title_uk: str,
    reaction_id: str,
    ea_kj: float,
    t1_c_or_k: float,
    t2_c_or_k: float,
    in_celsius: bool,
) -> KineticsTask:
    spec = REACTIONS[reaction_id]
    t1_k = t1_c_or_k + KELVIN_OFFSET if in_celsius else t1_c_or_k
    t2_k = t2_c_or_k + KELVIN_OFFSET if in_celsius else t2_c_or_k
    ans = temperature_rate_factor(ea_kj, t1_k, t2_k)
    kj_trap = math.exp((ea_kj / R_J_MOL_K) * ((1.0 / t1_k) - (1.0 / t2_k)))
    c_trap = None
    if in_celsius and abs(t1_c_or_k) > 1e-6 and abs(t2_c_or_k) > 1e-6:
        exp_c = (ea_kj * 1000.0 / R_J_MOL_K) * ((1.0 / t1_c_or_k) - (1.0 / t2_c_or_k))
        c_trap = math.exp(max(-50.0, min(50.0, exp_c)))

    t1_txt = f"t₁ = {fmt_ua(t1_c_or_k, 1)} °C" if in_celsius else f"T₁ = {fmt_ua(t1_k, 1)} К"
    t2_txt = f"t₂ = {fmt_ua(t2_c_or_k, 1)} °C" if in_celsius else f"T₂ = {fmt_ua(t2_k, 1)} К"
    prompt = (
        f"Для реакції {spec.equation_unicode} енергія активації становить "
        f"Ea = {fmt_ua(ea_kj, 1)} кДж/моль. Температуру підвищили від {t1_txt} до {t2_txt}. "
        "У скільки разів зросте константа швидкості (k₂ / k₁)?"
    )
    return KineticsTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="speedup_factor",
        reaction_id=reaction_id,
        order=spec.order,
        c0_mol_l=1.0,
        temp_c=t2_k - KELVIN_OFFSET,
        use_catalyst=False,
        prompt_uk=prompt,
        formula_latex=r"\frac{k_2}{k_1} = \exp\left(\frac{E_a \cdot 10^3}{R} \cdot \left(\frac{1}{T_1} - \frac{1}{T_2}\right)\right)",
        substitution_latex=(
            rf"\frac{{k_2}}{{k_1}} = \exp\left(\frac{{{_ltx_ua(ea_kj, 1)} \cdot 10^3}}{{8{{,}}31446}} \cdot "
            rf"\left(\frac{{1}}{{{_ltx_ua(t1_k, 2)}}} - \frac{{1}}{{{_ltx_ua(t2_k, 2)}}}\right)\right) = \; ?"
        ),
        target_symbol_uk="k₂ / k₁",
        target_unit_uk="разів",
        expected_answer=ans,
        kj_j_trap_answer=kj_trap,
        celsius_trap_answer=c_trap,
    )


# 12 фіксованих варіантів (по 4 кожного типу: А, Б, В).
KINETICS_TASK_VARIANTS: tuple[KineticsTask, ...] = (
    # --- Тип А: порядок реакції / k / t₁/₂ ---
    _make_type_a_half_life("K01", 1, "Варіант № 1", "h2o2_decomp", 1.00, 0.0231, 25.0),
    _make_type_a_find_k_first("K02", 2, "Варіант № 2", "n2o5_decomp", 0.80, 0.20, 40.0, 45.0),
    _make_type_a_half_life("K03", 3, "Варіант № 3", "no2_decomp", 0.50, 0.10, 300.0),
    _make_type_a_half_life("K04", 4, "Варіант № 4", "nh3_decomp_w", 1.20, 0.030, 750.0),
    # --- Тип Б: визначення Ea за двома точками ---
    _make_type_b_ea("K05", 5, "Варіант № 5", "h2o2_decomp", 1.00e-3, 1.55e-2, 27.0, 57.0, True),
    _make_type_b_ea("K06", 6, "Варіант № 6", "n2o5_decomp", 2.00e-4, 2.60e-3, 300.0, 320.0, False),
    _make_type_b_ea("K07", 7, "Варіант № 7", "no2_decomp", 0.040, 3.45, 227.0, 327.0, True),
    _make_type_b_ea("K08", 8, "Варіант № 8", "h2o2_decomp", 5.00e-3, 1.80e-2, 20.0, 40.0, True),
    # --- Тип В: прискорення реакції ---
    _make_type_c_catalyst("K09", 9, "Варіант № 9", "h2o2_decomp", 12.0, 27.0, True),
    _make_type_c_catalyst("K10", 10, "Варіант № 10", "n2o5_decomp", 15.0, 400.0, False),
    _make_type_c_temp("K11", 11, "Варіант № 11", "h2o2_decomp", 60.0, 27.0, 57.0, True),
    _make_type_c_temp("K12", 12, "Варіант № 12", "n2o5_decomp", 80.0, 300.0, 340.0, False),
)


def get_kinetics_task_by_id(task_id: str) -> KineticsTask:
    """Повертає фіксований варіант задачі або піднімає KeyError."""
    for task in KINETICS_TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі з кінетики: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> KineticsTask:
    """Генерує випадковий зразок одного з 3 типів (А, Б, В)."""
    gen = rng if rng is not None else random.Random()
    task_id = f"KRND-{gen.randrange(16**6):06X}"
    category: TaskCategory = gen.choice(("order_rate", "arrhenius_ea", "speedup_factor"))

    if category == "order_rate":
        rxn_id = gen.choice(("h2o2_decomp", "n2o5_decomp", "no2_decomp", "nh3_decomp_w"))
        if rxn_id == "h2o2_decomp":
            k_val = gen.choice((0.015, 0.020, 0.025, 0.035, 0.046))
            return _make_type_a_half_life(task_id, None, "Випадковий зразок", rxn_id, 1.0, k_val, 25.0)
        if rxn_id == "n2o5_decomp":
            c0 = gen.choice((0.60, 0.80, 1.00, 1.20))
            ct = round(c0 * gen.choice((0.25, 0.40, 0.50)), 2)
            t_s = float(gen.choice((20, 30, 40, 50)))
            return _make_type_a_find_k_first(task_id, None, "Випадковий зразок", rxn_id, c0, ct, t_s, 45.0)
        if rxn_id == "no2_decomp":
            c0 = gen.choice((0.40, 0.50, 0.80, 1.00))
            k_val = gen.choice((0.05, 0.08, 0.10, 0.125))
            return _make_type_a_half_life(task_id, None, "Випадковий зразок", rxn_id, c0, k_val, 300.0)
        c0 = gen.choice((0.80, 1.00, 1.20, 1.50))
        k_val = gen.choice((0.020, 0.025, 0.030, 0.040))
        return _make_type_a_half_life(task_id, None, "Випадковий зразок", rxn_id, c0, k_val, 750.0)

    if category == "arrhenius_ea":
        in_c = gen.choice((True, False))
        ea_true = float(gen.choice((55, 65, 75, 85, 95, 105)))
        t1 = float(gen.choice((20, 25, 27, 37))) if in_c else float(gen.choice((290, 300, 310, 320)))
        t2 = t1 + float(gen.choice((20, 30, 40)))
        t1_k = t1 + KELVIN_OFFSET if in_c else t1
        t2_k = t2 + KELVIN_OFFSET if in_c else t2
        k1 = gen.choice((1.0e-3, 2.0e-3, 5.0e-3))
        k2 = k1 * temperature_rate_factor(ea_true, t1_k, t2_k)
        return _make_type_b_ea(task_id, None, "Випадковий зразок", "h2o2_decomp", k1, k2, t1, t2, in_c)

    if gen.choice((True, False)):
        delta_ea = float(gen.choice((8, 10, 12, 14, 16)))
        in_c = gen.choice((True, False))
        t_val = float(gen.choice((25, 27, 47, 77))) if in_c else float(gen.choice((300, 350, 400)))
        return _make_type_c_catalyst(task_id, None, "Випадковий зразок", "h2o2_decomp", delta_ea, t_val, in_c)
    ea = float(gen.choice((50, 60, 70, 80)))
    in_c = gen.choice((True, False))
    t1 = float(gen.choice((20, 27, 37))) if in_c else float(gen.choice((290, 300, 320)))
    t2 = t1 + float(gen.choice((25, 30, 40)))
    return _make_type_c_temp(task_id, None, "Випадковий зразок", "n2o5_decomp", ea, t1, t2, in_c)


def _is_close(a: float, b: float, rel_tol: float = 0.08, abs_tol: float = 0.25) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def evaluate_kinetics_task(
    task: KineticsTask,
    selected_category: TaskCategory,
    student_answer: float,
) -> KineticsTaskEvaluation:
    """Оцінює відповідь студента за 3 критеріями з діагностикою кДж/Дж та °C/К."""
    ans = float(student_answer)
    expected = float(task.expected_answer)
    abs_err = abs(ans - expected)
    rel_err_pct = (abs_err / max(abs(expected), 1e-12)) * 100.0

    # --- 1. Вибір формули / методу ---
    if selected_category == task.category:
        method_crit = KineticsCriterionResult(
            key="method",
            title_uk="1. Вибір формули / методу",
            status="excellent",
            summary_uk="Правильно",
            detail_uk=f"Обрано правильний тип розрахунку: **{CATEGORY_LABELS_UK[task.category]}**.",
        )
    else:
        method_crit = KineticsCriterionResult(
            key="method",
            title_uk="1. Вибір формули / методу",
            status="error",
            summary_uk="Невірна формула",
            detail_uk=(
                f"Обрано «{CATEGORY_LABELS_UK[selected_category]}», але для цієї задачі "
                f"потрібен «{CATEGORY_LABELS_UK[task.category]}»."
            ),
        )

    # --- 2. Перевірка одиниць (кДж vs Дж та °C vs К) ---
    detected_unit_err = False
    detected_celsius_err = False
    if (
        task.kj_j_trap_answer is not None
        and rel_err_pct > 5.0
        and _is_close(ans, task.kj_j_trap_answer, rel_tol=0.08, abs_tol=0.2)
    ):
        detected_unit_err = True
        hint_uk = (
            "Виявлено типову помилку **Дж замість кДж**: поділіть результат на 1000, "
            f"щоб отримати {fmt_ua(expected, 2)} кДж/моль."
            if task.category == "arrhenius_ea"
            else "Виявлено типову помилку **кДж замість Дж**: у рівнянні Арреніуса "
            "потрібно помножити Ea (або ΔEa) на 1000, адже R = 8,31446 Дж/(моль·К)!"
        )
        units_crit = KineticsCriterionResult(
            key="units",
            title_uk="2. Одиниці (кДж/Дж і °C/К)",
            status="error",
            summary_uk="Помилка кДж ↔ Дж",
            detail_uk=hint_uk,
        )
    elif (
        task.celsius_trap_answer is not None
        and rel_err_pct > 5.0
        and _is_close(ans, task.celsius_trap_answer, rel_tol=0.10, abs_tol=0.5)
    ):
        detected_celsius_err = True
        units_crit = KineticsCriterionResult(
            key="units",
            title_uk="2. Одиниці (кДж/Дж і °C/К)",
            status="error",
            summary_uk="Помилка °C ↔ К",
            detail_uk=(
                "Виявлено типову помилку: у рівняння Арреніуса підставлено температуру "
                "в градусах Цельсія замість Кельвінів (T = t + 273,15)."
            ),
        )
    else:
        units_crit = KineticsCriterionResult(
            key="units",
            title_uk="2. Одиниці (кДж/Дж і °C/К)",
            status="excellent",
            summary_uk="Коректно",
            detail_uk="Узгодженість розмірностей (кДж/Дж та абсолютної шкали К) дотримано.",
        )

    # --- 3. Точність обчислення ---
    use_sci = abs(expected) < 0.05 or abs(expected) >= 10000.0
    exp_txt = format_scientific_ua(expected) if use_sci else fmt_ua(expected, 2)
    ans_txt = format_scientific_ua(ans) if use_sci else fmt_ua(ans, 2)
    if rel_err_pct <= 2.0:
        acc_crit = KineticsCriterionResult(
            key="accuracy",
            title_uk="3. Точність обчислення",
            status="excellent",
            summary_uk="Відмінно",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"(очікувано {exp_txt} {task.target_unit_uk}, похибка {fmt_ua(rel_err_pct, 2)}%, допуск ≤ 2%)."
            ),
        )
    elif rel_err_pct <= 5.0:
        acc_crit = KineticsCriterionResult(
            key="accuracy",
            title_uk="3. Точність обчислення",
            status="passed",
            summary_uk="Зараховано",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"при очікуваному значенні {exp_txt} {task.target_unit_uk} "
                f"(похибка {fmt_ua(rel_err_pct, 2)}% — у межах 2–5%)."
            ),
        )
    else:
        acc_crit = KineticsCriterionResult(
            key="accuracy",
            title_uk="3. Точність обчислення",
            status="error",
            summary_uk="Похибка > 5%",
            detail_uk=(
                f"Введено {ans_txt} {task.target_unit_uk}, очікувалося {exp_txt} {task.target_unit_uk} "
                f"(відносна похибка {fmt_ua(rel_err_pct, 2)}%). Перевірте підстановку та логарифм/експоненту."
            ),
        )

    overall_passed = (
        selected_category == task.category
        and not detected_unit_err
        and not detected_celsius_err
        and rel_err_pct <= 5.0
    )
    if overall_passed and rel_err_pct <= 2.0:
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = "Відмінно! Формулу обрано правильно, розрахунок виконано точно."
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = "Зараховано! Результат у межах допустимої похибки (≤ 5%)."
    else:
        overall_status = "failed"
        overall_summary_uk = "Потрібно доопрацювати: зверніть увагу на підказки нижче."

    return KineticsTaskEvaluation(
        task=task,
        selected_category=selected_category,
        student_answer=ans,
        expected_answer=expected,
        rel_error_pct=rel_err_pct,
        detected_unit_error=detected_unit_err,
        detected_celsius_error=detected_celsius_err,
        method_criterion=method_crit,
        units_criterion=units_crit,
        accuracy_criterion=acc_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
