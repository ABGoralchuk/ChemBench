"""Банк задач і логіка оцінювання для модуля «⚖️ Рівновага» у ChemBench.

Кожна задача є комбінованою:
- Частина 1 (принцип Ле Шательє): спрогнозувати напрям зміщення рівноваги
  («Управо — до продуктів», «Уліво — до реагентів», «Не зміщується»);
- Частина 2 (кількісний розрахунок): обчислити K_c, Q або рівноважну концентрацію.

Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from core.equilibrium_engine import (
    DISTURBANCE_LABELS_UK,
    EQUILIBRIUM_SYSTEMS,
    DisturbanceType,
    ShiftDirection,
    fmt_ua,
    simulate_disturbance,
)
from core.formatting import format_scientific_ua

CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]

SHIFT_LABELS_UK: dict[ShiftDirection, str] = {
    "right": "Управо — до продуктів",
    "left": "Уліво — до реагентів",
    "none": "Не зміщується",
}


@dataclass(frozen=True)
class EquilibriumTask:
    """Комбінована задача з хімічної рівноваги (Ле Шательє + K_c / Q / [X])."""

    id: str
    variant_number: int | None
    title_uk: str
    system_id: str
    disturbance: DisturbanceType
    base_temp_c: float
    base_volume_l: float
    prompt_uk: str
    expected_shift: ShiftDirection
    shift_explanation_uk: str
    quant_prompt_uk: str
    formula_latex: str
    substitution_latex: str
    target_symbol_uk: str
    target_unit_uk: str
    expected_value: float


@dataclass(frozen=True)
class EquilibriumCriterionResult:
    """Результат перевірки однієї частини задачі."""

    key: Literal["shift", "calculation"]
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class EquilibriumTaskEvaluation:
    """Повний результат перевірки відповіді студента у режимі «Задача»."""

    task: EquilibriumTask
    predicted_shift: ShiftDirection
    student_value: float
    expected_value: float
    rel_error_pct: float
    shift_criterion: EquilibriumCriterionResult
    calculation_criterion: EquilibriumCriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str

    @property
    def criteria(self) -> tuple[EquilibriumCriterionResult, ...]:
        return (self.shift_criterion, self.calculation_criterion)


def _ltx_ua(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def _build_kc_task(
    task_id: str,
    number: int | None,
    title_uk: str,
    system_id: str,
    disturbance: DisturbanceType,
    base_temp_c: float,
    base_volume_l: float,
    quant_kind: Literal["kc", "q", "product"],
) -> EquilibriumTask:
    sim = simulate_disturbance(system_id, base_temp_c, base_volume_l, disturbance)
    sys = sim.system
    pre = sim.pre_state
    post = sim.post_state

    prompt = (
        f"Система: **{sys.equation_unicode}** (ΔH° = {fmt_ua(sys.delta_h_kj_mol, 1)} кДж/моль, "
        f"Δn = {sys.delta_n:+d}, t = {fmt_ua(base_temp_c, 0)} °C, V = {fmt_ua(base_volume_l, 1)} л). "
        f"Зовнішній вплив: **{DISTURBANCE_LABELS_UK[disturbance]}**. "
        "Визначте напрям зміщення рівноваги за принципом Ле Шательє."
    )

    if sys.id == "n2o4_no2":
        c_n2o4 = post.concentrations["N2O4"]
        c_no2 = post.concentrations["NO2"]
        if quant_kind == "kc":
            quant_prompt = (
                f"У стані рівноваги після впливу [N₂O₄] = {fmt_ua(c_n2o4, 4)} моль/л і "
                f"[NO₂] = {fmt_ua(c_no2, 4)} моль/л. Обчисліть константу рівноваги K (моль/л)."
            )
            f_ltx = r"K_c = \frac{[\text{NO}_2]^2}{[\text{N}_2\text{O}_4]}"
            s_ltx = rf"K_c = \frac{{({_ltx_ua(c_no2, 4)})^2}}{{{_ltx_ua(c_n2o4, 4)}}} = \; ?"
            target_sym, target_unit, expected = "K", "моль/л", post.k_c
        elif quant_kind == "q":
            c_no2_m = round(c_no2 * 1.4, 4)
            c_n2o4_m = round(c_n2o4, 4)
            q_val = (c_no2_m**2) / c_n2o4_m
            quant_prompt = (
                f"У контрольний момент [N₂O₄] = {fmt_ua(c_n2o4_m, 4)} моль/л і "
                f"[NO₂] = {fmt_ua(c_no2_m, 4)} моль/л. Обчисліть коефіцієнт реакції Q (моль/л)."
            )
            f_ltx = r"Q = \frac{[\text{NO}_2]^2}{[\text{N}_2\text{O}_4]}"
            s_ltx = rf"Q = \frac{{({_ltx_ua(c_no2_m, 4)})^2}}{{{_ltx_ua(c_n2o4_m, 4)}}} = \; ?"
            target_sym, target_unit, expected = "Q", "моль/л", q_val
        else:
            expected = c_no2
            quant_prompt = (
                f"При K = {format_scientific_ua(post.k_c)} моль/л і рівноважній [N₂O₄] = {fmt_ua(c_n2o4, 4)} моль/л "
                "розрахуйте рівноважну концентрацію [NO₂] (моль/л)."
            )
            f_ltx = r"[\text{NO}_2] = \sqrt{K_c \cdot [\text{N}_2\text{O}_4]}"
            s_ltx = rf"[\text{{NO}}_2] = \sqrt{{{_ltx_ua(post.k_c, 4)} \cdot {_ltx_ua(c_n2o4, 4)}}} = \; ?"
            target_sym, target_unit = "[NO₂]", "моль/л"
    elif sys.id == "fe_scn":
        c_fe = post.concentrations["Fe3+"]
        c_scn = post.concentrations["SCN-"]
        c_comp = post.concentrations["FeSCN2+"]
        if quant_kind == "kc":
            quant_prompt = (
                f"У рівновазі [Fe³⁺] = {fmt_ua(c_fe, 4)}, [SCN⁻] = {fmt_ua(c_scn, 4)}, "
                f"[[Fe(SCN)]²⁺] = {fmt_ua(c_comp, 4)} моль/л. Обчисліть константу K (л/моль)."
            )
            f_ltx = r"K_c = \frac{[\text{Fe(SCN)}^{2+}]}{[\text{Fe}^{3+}] \cdot [\text{SCN}^-]}"
            s_ltx = rf"K_c = \frac{{{_ltx_ua(c_comp, 4)}}}{{{_ltx_ua(c_fe, 4)} \cdot {_ltx_ua(c_scn, 4)}}} = \; ?"
            target_sym, target_unit, expected = "K", "л/моль", post.k_c
        elif quant_kind == "q":
            c_fe_m = round(c_fe * 0.5, 4)
            c_scn_m = round(c_scn * 0.5, 4)
            c_comp_m = round(c_comp * 0.5, 4)
            q_val = c_comp_m / (c_fe_m * c_scn_m)
            quant_prompt = (
                f"Після розбавлення вдвічі [Fe³⁺] = {fmt_ua(c_fe_m, 4)}, [SCN⁻] = {fmt_ua(c_scn_m, 4)}, "
                f"[[Fe(SCN)]²⁺] = {fmt_ua(c_comp_m, 4)} моль/л. Обчисліть Q (л/моль)."
            )
            f_ltx = r"Q = \frac{[\text{Fe(SCN)}^{2+}]}{[\text{Fe}^{3+}] \cdot [\text{SCN}^-]}"
            s_ltx = rf"Q = \frac{{{_ltx_ua(c_comp_m, 4)}}}{{{_ltx_ua(c_fe_m, 4)} \cdot {_ltx_ua(c_scn_m, 4)}}} = \; ?"
            target_sym, target_unit, expected = "Q", "л/моль", q_val
        else:
            expected = c_comp
            quant_prompt = (
                f"При K = {format_scientific_ua(post.k_c)} л/моль, [Fe³⁺] = {fmt_ua(c_fe, 4)} і "
                f"[SCN⁻] = {fmt_ua(c_scn, 4)} моль/л знайдіть [[Fe(SCN)]²⁺] (моль/л)."
            )
            f_ltx = r"[\text{Fe(SCN)}^{2+}] = K_c \cdot [\text{Fe}^{3+}] \cdot [\text{SCN}^-]"
            s_ltx = rf"[\text{{Fe(SCN)}}^{{2+}}] = {_ltx_ua(post.k_c, 1)} \cdot {_ltx_ua(c_fe, 4)} \cdot {_ltx_ua(c_scn, 4)} = \; ?"
            target_sym, target_unit = "[[Fe(SCN)]²⁺]", "моль/л"
    else:  # haber_nh3
        c_n2 = post.concentrations["N2"]
        c_h2 = post.concentrations["H2"]
        c_nh3 = post.concentrations["NH3"]
        if quant_kind == "kc":
            quant_prompt = (
                f"У рівновазі [N₂] = {fmt_ua(c_n2, 3)}, [H₂] = {fmt_ua(c_h2, 3)}, "
                f"[NH₃] = {fmt_ua(c_nh3, 3)} моль/л. Обчисліть константу K ((л/моль)²)."
            )
            f_ltx = r"K_c = \frac{[\text{NH}_3]^2}{[\text{N}_2] \cdot [\text{H}_2]^3}"
            s_ltx = rf"K_c = \frac{{({_ltx_ua(c_nh3, 3)})^2}}{{{_ltx_ua(c_n2, 3)} \cdot ({_ltx_ua(c_h2, 3)})^3}} = \; ?"
            target_sym, target_unit, expected = "K", "(л/моль)²", post.k_c
        elif quant_kind == "q":
            c_n2_m, c_h2_m, c_nh3_m = round(c_n2, 3), round(c_h2, 3), round(c_nh3 * 1.5, 3)
            q_val = (c_nh3_m**2) / (c_n2_m * c_h2_m**3)
            quant_prompt = (
                f"У контрольний момент [N₂] = {fmt_ua(c_n2_m, 3)}, [H₂] = {fmt_ua(c_h2_m, 3)}, "
                f"[NH₃] = {fmt_ua(c_nh3_m, 3)} моль/л. Обчисліть коефіцієнт реакції Q ((л/моль)²)."
            )
            f_ltx = r"Q = \frac{[\text{NH}_3]^2}{[\text{N}_2] \cdot [\text{H}_2]^3}"
            s_ltx = rf"Q = \frac{{({_ltx_ua(c_nh3_m, 3)})^2}}{{{_ltx_ua(c_n2_m, 3)} \cdot ({_ltx_ua(c_h2_m, 3)})^3}} = \; ?"
            target_sym, target_unit, expected = "Q", "(л/моль)²", q_val
        else:
            expected = c_nh3
            quant_prompt = (
                f"При K = {format_scientific_ua(post.k_c)} (л/моль)², [N₂] = {fmt_ua(c_n2, 3)} і "
                f"[H₂] = {fmt_ua(c_h2, 3)} моль/л знайдіть [NH₃] (моль/л)."
            )
            f_ltx = r"[\text{NH}_3] = \sqrt{K_c \cdot [\text{N}_2] \cdot [\text{H}_2]^3}"
            s_ltx = rf"[\text{{NH}}_3] = \sqrt{{{_ltx_ua(post.k_c, 3)} \cdot {_ltx_ua(c_n2, 3)} \cdot ({_ltx_ua(c_h2, 3)})^3}} = \; ?"
            target_sym, target_unit = "[NH₃]", "моль/л"

    _ = pre
    return EquilibriumTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        system_id=system_id,
        disturbance=disturbance,
        base_temp_c=float(base_temp_c),
        base_volume_l=float(base_volume_l),
        prompt_uk=prompt,
        expected_shift=sim.shift_direction,
        shift_explanation_uk=sim.shift_explanation_uk,
        quant_prompt_uk=quant_prompt,
        formula_latex=f_ltx,
        substitution_latex=s_ltx,
        target_symbol_uk=target_sym,
        target_unit_uk=target_unit,
        expected_value=float(expected),
    )


# 12 фіксованих варіантів (по 4 на кожну класичну систему, включно з 2 каталізатор-пастками).
EQUILIBRIUM_TASK_VARIANTS: tuple[EquilibriumTask, ...] = (
    # N₂O₄ ⇌ 2NO₂
    _build_kc_task("E01", 1, "Варіант № 1", "n2o4_no2", "heat", 25.0, 1.0, "kc"),
    _build_kc_task("E02", 2, "Варіант № 2", "n2o4_no2", "compress", 40.0, 1.0, "q"),
    _build_kc_task("E03", 3, "Варіант № 3", "n2o4_no2", "cool", 60.0, 1.0, "product"),
    _build_kc_task("E04", 4, "Варіант № 4", "n2o4_no2", "catalyst", 45.0, 1.0, "kc"),
    # Fe³⁺ + SCN⁻ ⇌ [Fe(SCN)]²⁺
    _build_kc_task("E05", 5, "Варіант № 5", "fe_scn", "add_reactant", 25.0, 1.0, "kc"),
    _build_kc_task("E06", 6, "Варіант № 6", "fe_scn", "heat", 25.0, 1.0, "product"),
    _build_kc_task("E07", 7, "Варіант № 7", "fe_scn", "expand", 25.0, 1.0, "q"),
    _build_kc_task("E08", 8, "Варіант № 8", "fe_scn", "add_product", 25.0, 1.0, "kc"),
    # N₂ + 3H₂ ⇌ 2NH₃
    _build_kc_task("E09", 9, "Варіант № 9", "haber_nh3", "compress", 400.0, 1.0, "kc"),
    _build_kc_task("E10", 10, "Варіант № 10", "haber_nh3", "heat", 380.0, 1.0, "q"),
    _build_kc_task("E11", 11, "Варіант № 11", "haber_nh3", "catalyst", 420.0, 1.0, "product"),
    _build_kc_task("E12", 12, "Варіант № 12", "haber_nh3", "cool", 450.0, 1.0, "kc"),
)


def get_equilibrium_task_by_id(task_id: str) -> EquilibriumTask:
    for task in EQUILIBRIUM_TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі з рівноваги: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> EquilibriumTask:
    gen = rng if rng is not None else random.Random()
    system_id = gen.choice(tuple(EQUILIBRIUM_SYSTEMS.keys()))
    sys = EQUILIBRIUM_SYSTEMS[system_id]
    disturbance: DisturbanceType = gen.choice(
        ("add_reactant", "add_product", "compress", "expand", "heat", "cool", "catalyst")
    )
    quant_kind: Literal["kc", "q", "product"] = gen.choice(("kc", "q", "product"))
    t_base = float(round(gen.uniform(sys.temp_min_c + 20.0, sys.temp_max_c - 30.0), 0))
    if system_id == "fe_scn":
        t_base = float(gen.choice((20.0, 25.0, 30.0, 40.0)))
    return _build_kc_task(
        f"ERND-{gen.randrange(16**6):06X}",
        None,
        "Випадковий зразок",
        system_id,
        disturbance,
        t_base,
        1.0,
        quant_kind,
    )


def evaluate_equilibrium_task(
    task: EquilibriumTask,
    predicted_shift: ShiftDirection,
    student_value: float,
) -> EquilibriumTaskEvaluation:
    """Оцінює окремо якісний прогноз (Ле Шательє) та кількісний розрахунок."""
    if predicted_shift == task.expected_shift:
        shift_crit = EquilibriumCriterionResult(
            key="shift",
            title_uk="1. Прогноз за Ле Шательє",
            status="excellent",
            summary_uk="Правильно",
            detail_uk=task.shift_explanation_uk,
        )
    else:
        shift_crit = EquilibriumCriterionResult(
            key="shift",
            title_uk="1. Прогноз за Ле Шательє",
            status="error",
            summary_uk=f"Невірно (очікувалося: {SHIFT_LABELS_UK[task.expected_shift]})",
            detail_uk=task.shift_explanation_uk,
        )

    ans = float(student_value)
    expected = float(task.expected_value)
    rel_err = abs(ans - expected) / max(abs(expected), 1e-12) * 100.0
    use_sci = abs(expected) < 0.05 or abs(expected) >= 10000.0
    exp_txt = format_scientific_ua(expected) if use_sci else fmt_ua(expected, 3)
    ans_txt = format_scientific_ua(ans) if use_sci else fmt_ua(ans, 3)

    if rel_err <= 2.0:
        calc_crit = EquilibriumCriterionResult(
            key="calculation",
            title_uk="2. Кількісний розрахунок",
            status="excellent",
            summary_uk="Відмінно",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"(очікувано {exp_txt} {task.target_unit_uk}, похибка {fmt_ua(rel_err, 2)}%, допуск ≤ 2%)."
            ),
        )
    elif rel_err <= 5.0:
        calc_crit = EquilibriumCriterionResult(
            key="calculation",
            title_uk="2. Кількісний розрахунок",
            status="passed",
            summary_uk="Зараховано",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"при точному значенні {exp_txt} {task.target_unit_uk} "
                f"(похибка {fmt_ua(rel_err, 2)}% — у межах 2–5%)."
            ),
        )
    else:
        calc_crit = EquilibriumCriterionResult(
            key="calculation",
            title_uk="2. Кількісний розрахунок",
            status="error",
            summary_uk="Похибка > 5%",
            detail_uk=(
                f"Введено {ans_txt} {task.target_unit_uk}, тоді як очікувалося "
                f"{exp_txt} {task.target_unit_uk} (похибка {fmt_ua(rel_err, 2)}%). "
                "Перевірте степені та підстановку."
            ),
        )

    shift_ok = predicted_shift == task.expected_shift
    calc_ok = rel_err <= 5.0
    overall_passed = shift_ok and calc_ok
    if overall_passed and rel_err <= 2.0:
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = "Відмінно! Прогноз за Ле Шательє та розрахунок виконано точно."
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = "Зараховано! Прогноз вірний, розрахунок у межах допуску ≤ 5%."
    else:
        overall_status = "failed"
        overall_summary_uk = "Потрібно доопрацювати: зверніть увагу на розбір нижче."

    return EquilibriumTaskEvaluation(
        task=task,
        predicted_shift=predicted_shift,
        student_value=ans,
        expected_value=expected,
        rel_error_pct=rel_err,
        shift_criterion=shift_crit,
        calculation_criterion=calc_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
