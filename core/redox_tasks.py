"""Банк задач і логіка оцінювання для модуля «🔋 ОВР і елементи» у ChemBench.

Містить 12 фіксованих варіантів (R01–R12) та генератор випадкових зразків:
- R01–R06: стандартні умови (c₁ = c₂ = 1,00 М, t = 25,0 °C);
- R07–R12: нестандартні концентрації (рівняння Нернста та концентраційні елементи).

Усі видимі тексти не містять сирих символів «^» чи «_», а наукова нотація
формується виключно через `core.formatting.format_scientific_ua`.
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from core.formatting import format_scientific_ua
from core.redox_engine import (
    FARADAY_C_MOL,
    HALF_CELL_ORDER_LIST,
    HALF_CELLS,
    KELVIN_OFFSET,
    R_J_MOL_K,
    fmt_signed_v,
    fmt_ua,
    simulate_galvanic_cell,
)

TaskCategory = Literal["standard", "nernst"]
CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]

CATEGORY_LABELS_UK: dict[TaskCategory, str] = {
    "standard": "Стандартний гальванічний елемент (1,00 М, 25 °C)",
    "nernst": "Нестандартні концентрації (рівняння Нернста)",
}

ANODE_SIDE_LABELS_UK: dict[str, str] = {
    "left": "Лівий електрод",
    "right": "Правий електрод",
}


@dataclass(frozen=True)
class RedoxTask:
    """Опис однієї розрахункової задачі з гальванічних елементів."""

    id: str
    variant_number: int | None
    title_uk: str
    category: TaskCategory
    left_id: str
    left_conc_mol_l: float
    right_id: str
    right_conc_mol_l: float
    temp_c: float
    prompt_uk: str
    formula_latex: str
    substitution_latex: str
    expected_anode_side: Literal["left", "right"]
    expected_emf_v: float
    emf_std_v: float
    # Типові помилки для діагностики.
    missing_z_emf_v: float | None = None
    ln_lg_trap_emf_v: float | None = None


@dataclass(frozen=True)
class RedoxCriterionResult:
    """Результат перевірки окремого критерію задачі."""

    key: str
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class RedoxTaskEvaluation:
    """Повний розбір відповіді студента для задачі з ОВР і гальванічних елементів."""

    task: RedoxTask
    selected_anode_side: str
    student_emf_v: float
    expected_emf_v: float
    abs_error_v: float
    detected_sign_error: bool
    detected_standard_instead_of_nernst: bool
    detected_missing_z_error: bool
    detected_ln_lg_error: bool
    anode_criterion: RedoxCriterionResult
    emf_criterion: RedoxCriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str


def _ltx_num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def _ltx_conc(value: float) -> str:
    if abs(value - 1.0) < 1e-9:
        return "1{,}00"
    mant, exp = f"{value:.2e}".split("e")
    e_int = int(exp)
    if -2 <= e_int <= 2:
        dec = max(0, 2 - e_int)
        return f"{value:.{dec}f}".replace(".", "{,}")
    return rf"{mant.replace('.', '{,}')} \cdot 10^{{{e_int}}}"


def _make_task(
    task_id: str,
    number: int | None,
    title_uk: str,
    left_id: str,
    left_conc: float,
    right_id: str,
    right_conc: float,
    temp_c: float = 25.0,
) -> RedoxTask:
    sim = simulate_galvanic_cell(left_id, left_conc, right_id, right_conc, temp_c=temp_c)
    assert not sim.is_equilibrium, "У задачах очікується ненульова ЕРС (ℰ > 0)."
    assert sim.anode_side in ("left", "right")

    is_std = abs(left_conc - 1.0) < 1e-9 and abs(right_conc - 1.0) < 1e-9 and abs(temp_c - 25.0) < 1e-9
    category: TaskCategory = "standard" if is_std else "nernst"

    l_spec = sim.left_cell
    r_spec = sim.right_cell
    lc_txt = format_scientific_ua(left_conc)
    rc_txt = format_scientific_ua(right_conc)

    if is_std:
        prompt = (
            f"Зібрано гальванічний елемент за стандартних умов (t = 25,0 °C, концентрації йонів 1,00 М): "
            f"ліворуч — напівелемент **{l_spec.couple_unicode}** ({l_spec.name_uk}), "
            f"праворуч — **{r_spec.couple_unicode}** ({r_spec.name_uk}). "
            f"Визначте, який електрод є анодом, і обчисліть стандартну ЕРС ℰ° (В)."
        )
        formula_ltx = r"\mathcal{E}^\circ = E^\circ(\text{катода}) - E^\circ(\text{анода})"
        sub_ltx = (
            rf"\mathcal{{E}}^\circ = ({_ltx_num(sim.cathode_cell.e_std_v)}) - "
            rf"({_ltx_num(sim.anode_cell.e_std_v)}) = \; ?"
        )
        missing_z = None
        ln_lg_trap = None
    else:
        prompt = (
            f"При t = {fmt_ua(temp_c, 1)} °C зібрано гальванічний елемент: "
            f"ліворуч — **{l_spec.couple_unicode}** ({l_spec.name_uk}, [{l_spec.ion_formula}] = {lc_txt} моль/л), "
            f"праворуч — **{r_spec.couple_unicode}** ({r_spec.name_uk}, [{r_spec.ion_formula}] = {rc_txt} моль/л). "
            f"Користуючись рівнянням Нернста, визначте анод та обчисліть ЕРС елемента ℰ (В)."
        )
        t_k = temp_c + KELVIN_OFFSET
        coef_ln = (R_J_MOL_K * t_k) / FARADAY_C_MOL
        formula_ltx = (
            r"E = E^\circ + \frac{R \cdot T}{z \cdot F} \cdot \ln(a_{\text{ок}}), \quad "
            r"\mathcal{E} = E(\text{катода}) - E(\text{анода})"
        )
        c_an_pow = sim.anode_conc_mol_l ** sim.anode_cell.ion_stoich
        c_cat_pow = sim.cathode_conc_mol_l ** sim.cathode_cell.ion_stoich
        sub_ltx = (
            rf"E(\text{{а}}) = {_ltx_num(sim.anode_cell.e_std_v)} + "
            rf"\frac{{0{{,}}05916}}{{{sim.anode_cell.electrons_z}}} \cdot \lg\left({_ltx_conc(c_an_pow)}\right), \quad "
            rf"E(\text{{к}}) = {_ltx_num(sim.cathode_cell.e_std_v)} + "
            rf"\frac{{0{{,}}05916}}{{{sim.cathode_cell.electrons_z}}} \cdot \lg\left({_ltx_conc(c_cat_pow)}\right)"
        )

        # Пастка 1: забули поділити на z у рівнянні Нернста.
        e_l_noz = l_spec.e_std_v + coef_ln * math.log(left_conc ** l_spec.ion_stoich)
        e_r_noz = r_spec.e_std_v + coef_ln * math.log(right_conc ** r_spec.ion_stoich)
        missing_z = abs(e_r_noz - e_l_noz)

        # Пастка 2: підставили ln замість lg з коефіцієнтом 0,05916 (або навпаки).
        e_l_lnlg = l_spec.e_std_v + (0.05916 / l_spec.electrons_z) * math.log(left_conc ** l_spec.ion_stoich)
        e_r_lnlg = r_spec.e_std_v + (0.05916 / r_spec.electrons_z) * math.log(right_conc ** r_spec.ion_stoich)
        ln_lg_trap = abs(e_r_lnlg - e_l_lnlg)

    return RedoxTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category=category,
        left_id=left_id,
        left_conc_mol_l=float(left_conc),
        right_id=right_id,
        right_conc_mol_l=float(right_conc),
        temp_c=float(temp_c),
        prompt_uk=prompt,
        formula_latex=formula_ltx,
        substitution_latex=sub_ltx,
        expected_anode_side=sim.anode_side,  # type: ignore[arg-type]
        expected_emf_v=sim.emf_v,
        emf_std_v=sim.emf_std_v,
        missing_z_emf_v=missing_z,
        ln_lg_trap_emf_v=ln_lg_trap,
    )


REDOX_TASK_VARIANTS: tuple[RedoxTask, ...] = (
    # --- 6 стандартних варіантів (1,00 М, 25 °C) ---
    _make_task("R01", 1, "Варіант № 1", "Zn", 1.0, "Cu", 1.0),
    _make_task("R02", 2, "Варіант № 2", "Ag", 1.0, "Zn", 1.0),  # правий анод, різновалентна
    _make_task("R03", 3, "Варіант № 3", "Fe", 1.0, "Cu", 1.0),
    _make_task("R04", 4, "Варіант № 4", "Cu", 1.0, "Ag", 1.0),  # різновалентна
    _make_task("R05", 5, "Варіант № 5", "Pb", 1.0, "Ni", 1.0),  # правий анод
    _make_task("R06", 6, "Варіант № 6", "Mg", 1.0, "H2", 1.0),  # водневий електрод
    # --- 6 варіантів із рівнянням Нернста ---
    _make_task("R07", 7, "Варіант № 7", "Zn", 1.0e-2, "Cu", 1.0),
    _make_task("R08", 8, "Варіант № 8", "Zn", 1.0, "Cu", 1.0e-2),
    _make_task("R09", 9, "Варіант № 9", "Cu", 1.0e-3, "Cu", 1.0),  # концентраційний елемент
    _make_task("R10", 10, "Варіант № 10", "Fe", 1.0e-2, "Ag", 1.0e-1),  # різновалентна
    _make_task("R11", 11, "Варіант № 11", "H2", 1.0e-2, "Cu", 1.0),  # квадрат [H⁺]²!
    _make_task("R12", 12, "Варіант № 12", "Ag", 1.0, "Cu", 1.0e-2),  # правий анод
)


def get_redox_task_by_id(task_id: str) -> RedoxTask:
    """Повертає задачу за ідентифікатором (R01–R12)."""
    for task in REDOX_TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі з ОВР: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> RedoxTask:
    """Генерує випадкову задачу (стандартну, Нернста або концентраційну)."""
    gen = rng if rng is not None else random.SystemRandom()
    kind = gen.choice(["standard", "nernst", "concentration"])
    uid = gen.randint(1000, 9999)

    if kind == "concentration":
        el_id = gen.choice(["Cu", "Zn", "Ag", "Ni", "Fe", "Pb"])
        c_lo = 10.0 ** gen.choice([-4, -3, -2])
        c_hi = 10.0 ** gen.choice([-1, 0])
        if gen.choice([True, False]):
            return _make_task(f"RRND-{uid}", None, f"Випадковий зразок № {uid}", el_id, c_lo, el_id, c_hi)
        return _make_task(f"RRND-{uid}", None, f"Випадковий зразок № {uid}", el_id, c_hi, el_id, c_lo)

    left_id, right_id = gen.sample(list(HALF_CELL_ORDER_LIST), 2)
    if kind == "standard":
        return _make_task(f"RRND-{uid}", None, f"Випадковий зразок № {uid}", left_id, 1.0, right_id, 1.0)

    c1 = gen.choice([1.0e-3, 1.0e-2, 1.0e-1, 1.0])
    c2 = gen.choice([1.0e-3, 1.0e-2, 1.0e-1, 1.0])
    if abs(c1 - 1.0) < 1e-9 and abs(c2 - 1.0) < 1e-9:
        c1 = 1.0e-2
    return _make_task(f"RRND-{uid}", None, f"Випадковий зразок № {uid}", left_id, c1, right_id, c2)


def evaluate_redox_task(
    task: RedoxTask,
    selected_anode_side: str,
    student_emf_v: float,
) -> RedoxTaskEvaluation:
    """Оцінює вибір анода та ЕРС ℰ (≤ 0,015 В — відмінно, ≤ 0,030 В — зараховано)."""
    ans = float(student_emf_v)
    expected = float(task.expected_emf_v)
    abs_err = abs(ans - expected)

    anode_ok = selected_anode_side == task.expected_anode_side
    exp_side_label = ANODE_SIDE_LABELS_UK[task.expected_anode_side]
    an_spec = HALF_CELLS[task.left_id if task.expected_anode_side == "left" else task.right_id]

    if anode_ok:
        anode_crit = RedoxCriterionResult(
            key="anode",
            title_uk="1. Визначення анода",
            status="excellent",
            summary_uk="Правильно",
            detail_uk=(
                f"Анодом дійсно є «{exp_side_label}» ({an_spec.couple_unicode}), "
                "оскільки його електродний потенціал менший, і саме там відбувається окиснення."
            ),
        )
    else:
        anode_crit = RedoxCriterionResult(
            key="anode",
            title_uk="1. Визначення анода",
            status="error",
            summary_uk=f"Невірно (очікувалося: {exp_side_label})",
            detail_uk=(
                f"Анодом є той електрод, потенціал E якого менший. У цій парі анод — "
                f"«{exp_side_label}» ({an_spec.couple_unicode})."
            ),
        )

    # Діагностика типових помилок.
    detected_sign = ans < -0.005 and abs(abs(ans) - expected) <= 0.035
    detected_std = (
        task.category == "nernst"
        and abs_err > 0.030
        and abs(ans - task.emf_std_v) <= 0.020
    )
    detected_noz = (
        task.missing_z_emf_v is not None
        and abs_err > 0.030
        and abs(task.missing_z_emf_v - expected) > 0.025
        and abs(ans - task.missing_z_emf_v) <= 0.020
    )
    detected_ln_lg = (
        task.ln_lg_trap_emf_v is not None
        and abs_err > 0.030
        and abs(task.ln_lg_trap_emf_v - expected) > 0.025
        and abs(ans - task.ln_lg_trap_emf_v) <= 0.025
    )

    if abs_err <= 0.015:
        emf_crit = RedoxCriterionResult(
            key="emf",
            title_uk="2. Точність розрахунку ЕРС ℰ",
            status="excellent",
            summary_uk="Відмінно",
            detail_uk=(
                f"Ваша відповідь ℰ = {fmt_signed_v(ans, 3)} збігається з точним значенням "
                f"{fmt_signed_v(expected, 3)} (похибка {fmt_ua(abs_err, 3)} В, допуск ≤ 0,015 В)."
            ),
        )
    elif abs_err <= 0.030:
        emf_crit = RedoxCriterionResult(
            key="emf",
            title_uk="2. Точність розрахунку ЕРС ℰ",
            status="passed",
            summary_uk="Зараховано",
            detail_uk=(
                f"Ваша відповідь ℰ = {fmt_signed_v(ans, 3)} при точному значенні "
                f"{fmt_signed_v(expected, 3)} (похибка {fmt_ua(abs_err, 3)} В — у межах допуску ≤ 0,030 В)."
            ),
        )
    else:
        if detected_sign:
            hint = (
                " Типова помилка: переплутано порядок віднімання! "
                "ЕРС гальванічного елемента завжди додатна: ℰ = E(катода) − E(анода) > 0."
            )
        elif detected_std:
            hint = (
                f" Типова помилка: використано стандартну ℰ° = {fmt_ua(task.emf_std_v, 3)} В без поправки Нернста! "
                "При концентраціях, відмінних від 1,00 М, обов'язково враховуйте доданок (0,05916 / z) · lg(c)."
            )
        elif detected_noz:
            hint = (
                " Типова помилка: у рівнянні Нернста забули поділити на число електронів z! "
                "Перевірте, скільки електронів приймає кожен йон у напівреакції."
            )
        elif detected_ln_lg:
            hint = (
                " Типова помилка: переплутано натуральний (ln) і десятковий (lg) логарифми! "
                "При 25 °C коефіцієнт 0,05916 В використовується з lg, а 0,02569 В — із ln."
            )
        else:
            hint = " Перевірте знаки потенціалів, коефіцієнт при z та обчислення логарифма."

        emf_crit = RedoxCriterionResult(
            key="emf",
            title_uk="2. Точність розрахунку ЕРС ℰ",
            status="error",
            summary_uk="Похибка > 0,030 В",
            detail_uk=(
                f"Введено ℰ = {fmt_ua(ans, 3)} В, тоді як точне значення — "
                f"{fmt_ua(expected, 3)} В (відхилення {fmt_ua(abs_err, 3)} В).{hint}"
            ),
        )

    emf_ok = abs_err <= 0.030
    overall_passed = anode_ok and emf_ok
    if overall_passed and abs_err <= 0.015:
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = "Відмінно! Анод визначено правильно, ЕРС розраховано точно."
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = "Зараховано! Анод правильний, похибка ЕРС у межах ≤ 0,030 В."
    else:
        overall_status = "failed"
        overall_summary_uk = "Потрібно доопрацювати: зверніть увагу на розбір помилок нижче."

    return RedoxTaskEvaluation(
        task=task,
        selected_anode_side=selected_anode_side,
        student_emf_v=ans,
        expected_emf_v=expected,
        abs_error_v=abs_err,
        detected_sign_error=detected_sign,
        detected_standard_instead_of_nernst=detected_std,
        detected_missing_z_error=detected_noz,
        detected_ln_lg_error=detected_ln_lg,
        anode_criterion=anode_crit,
        emf_criterion=emf_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
