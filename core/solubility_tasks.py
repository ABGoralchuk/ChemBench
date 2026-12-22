"""Банк задач і логіка оцінювання для модуля «💎 Осадження» у ChemBench.

Містить 12 фіксованих варіантів (S01–S12) та генератор випадкових зразків:
- S01–S06: перевірка умови утворення осаду при змішуванні двох розчинів (Q vs ДР);
- S07–S10: розрахунок молярної розчинності S (моль/л) за добутком розчинності;
- S11–S12: мінімальна концентрація осаджувача для початку випадіння осаду.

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
from core.solubility_engine import (
    CommonIonRole,
    ElectrolyteSpec,
    fmt_ua,
    get_electrolyte,
    ionic_product,
    min_precipitant_concentration,
    molar_solubility_pure,
)

TaskCategory = Literal["precipitation_check", "molar_solubility", "min_precipitant"]
CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]

CATEGORY_LABELS_UK: dict[TaskCategory, str] = {
    "precipitation_check": "Умова утворення осаду (порівняння Q та ДР)",
    "molar_solubility": "Молярна розчинність S за значенням ДР",
    "min_precipitant": "Мінімальна концентрація осаджувача",
}


@dataclass(frozen=True)
class SolubilityTask:
    """Опис однієї розрахункової задачі з теми «Розчинність та осадження»."""

    id: str
    variant_number: int | None
    title_uk: str
    category: TaskCategory
    electrolyte_id: str
    prompt_uk: str
    formula_latex: str
    substitution_latex: str
    target_symbol_uk: str
    target_unit_uk: str
    expected_value: float
    expected_precipitate: bool | None
    # Параметри для візуалізації змішування в стакані у режимі task_review.
    sim_v1_ml: float
    sim_c1_mol_l: float
    sim_v2_ml: float
    sim_c2_mol_l: float
    # Типові помилкові відповіді для точної діагностики.
    no_dilution_trap_value: float | None = None
    missing_power_trap_value: float | None = None


@dataclass(frozen=True)
class SolubilityCriterionResult:
    """Результат перевірки окремого критерію розв'язку."""

    key: str
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class SolubilityTaskEvaluation:
    """Повний розбір відповіді студента для задачі з осадження."""

    task: SolubilityTask
    student_value: float
    expected_value: float
    rel_error_pct: float
    predicted_precipitate: bool | None
    detected_no_dilution_error: bool
    detected_missing_power_error: bool
    detected_power_of_10_error: bool
    primary_criterion: SolubilityCriterionResult
    calculation_criterion: SolubilityCriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str


def _ltx_sci(value: float, sig_figs: int = 3) -> str:
    """Форматує число у безпечний LaTeX-запис із десятковою комою {,}."""
    v = float(value)
    if v == 0.0:
        return "0"
    mant_str, exp_str = f"{v:.{sig_figs - 1}e}".split("e")
    exp_int = int(exp_str)
    if -2 <= exp_int <= 2:
        decimals = max(0, sig_figs - 1 - exp_int)
        return f"{v:.{decimals}f}".replace(".", "{,}")
    mant_ltx = mant_str.replace(".", "{,}")
    return rf"{mant_ltx} \cdot 10^{{{exp_int}}}"


def _ltx_ion(formula_unicode: str) -> str:
    """Перетворює просту Unicode-формулу йона на LaTeX для формул."""
    mapping = {
        "Ag⁺": r"\text{Ag}^+",
        "Cl⁻": r"\text{Cl}^-",
        "Pb²⁺": r"\text{Pb}^{2+}",
        "I⁻": r"\text{I}^-",
        "Ba²⁺": r"\text{Ba}^{2+}",
        "SO₄²⁻": r"\text{SO}_4^{2-}",
        "CrO₄²⁻": r"\text{CrO}_4^{2-}",
        "Ca²⁺": r"\text{Ca}^{2+}",
        "CO₃²⁻": r"\text{CO}_3^{2-}",
        "Cu²⁺": r"\text{Cu}^{2+}",
        "OH⁻": r"\text{OH}^-",
    }
    return mapping.get(formula_unicode, rf"\text{{{formula_unicode}}}")


def _make_precipitation_task(
    task_id: str,
    number: int | None,
    title_uk: str,
    electrolyte_id: str,
    v1_ml: float,
    c1_mol_l: float,
    v2_ml: float,
    c2_mol_l: float,
) -> SolubilityTask:
    spec = get_electrolyte(electrolyte_id)
    v_tot = v1_ml + v2_ml
    c_m = (c1_mol_l * v1_ml) / v_tot
    c_x = (c2_mol_l * v2_ml) / v_tot
    q_val = ionic_product(spec, c_m, c_x)
    will_precip = q_val > spec.ksp_25c

    # Типові помилки: забули розбавлення (V₁ + V₂) або забули степінь m/n.
    no_dil = ionic_product(spec, c1_mol_l, c2_mol_l)
    missing_pow = c_m * c_x if (spec.cation_stoich != 1 or spec.anion_stoich != 1) else None

    c1_txt = format_scientific_ua(c1_mol_l)
    c2_txt = format_scientific_ua(c2_mol_l)
    ksp_txt = format_scientific_ua(spec.ksp_25c)

    prompt = (
        f"Змішують {fmt_ua(v1_ml, 0)} мл розчину {spec.source1_formula} ({spec.source1_name_uk}) "
        f"із концентрацією {c1_txt} моль/л та {fmt_ua(v2_ml, 0)} мл розчину {spec.source2_formula} "
        f"({spec.source2_name_uk}) із концентрацією {c2_txt} моль/л. "
        f"Для {spec.formula_unicode} ({spec.name_uk}) при 25 °C ДР = {ksp_txt}. "
        f"Обчисліть йонний добуток Q та визначте, чи випаде осад."
    )

    m_ltx = _ltx_ion(spec.cation_formula)
    x_ltx = _ltx_ion(spec.anion_formula)
    m_exp = f"^{spec.cation_stoich}" if spec.cation_stoich > 1 else ""
    n_exp = f"^{spec.anion_stoich}" if spec.anion_stoich > 1 else ""

    formula_ltx = (
        rf"Q = [{m_ltx}]{m_exp} \cdot [{x_ltx}]{n_exp}, \quad "
        rf"c_{{\text{{розб}}}} = \frac{{c \cdot V}}{{V_1 + V_2}}"
    )
    cm_term = rf"\left({_ltx_sci(c_m)}\right)^{spec.cation_stoich}" if spec.cation_stoich > 1 else _ltx_sci(c_m)
    cx_term = rf"\left({_ltx_sci(c_x)}\right)^{spec.anion_stoich}" if spec.anion_stoich > 1 else _ltx_sci(c_x)
    sub_ltx = (
        rf"Q = {cm_term} \cdot {cx_term} = \; ?"
    )

    return SolubilityTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="precipitation_check",
        electrolyte_id=electrolyte_id,
        prompt_uk=prompt,
        formula_latex=formula_ltx,
        substitution_latex=sub_ltx,
        target_symbol_uk="Q",
        target_unit_uk=spec.ksp_unit_uk,
        expected_value=q_val,
        expected_precipitate=will_precip,
        sim_v1_ml=v1_ml,
        sim_c1_mol_l=c1_mol_l,
        sim_v2_ml=v2_ml,
        sim_c2_mol_l=c2_mol_l,
        no_dilution_trap_value=no_dil,
        missing_power_trap_value=missing_pow,
    )


def _make_solubility_task(
    task_id: str,
    number: int | None,
    title_uk: str,
    electrolyte_id: str,
) -> SolubilityTask:
    spec = get_electrolyte(electrolyte_id)
    s_val = molar_solubility_pure(spec)
    ksp_txt = format_scientific_ua(spec.ksp_25c)

    # Для візуалізації у task_review готуємо змішування трохи вище порога насичення.
    c_vis_m = max(1e-6, spec.cation_stoich * s_val * 2.4)
    c_vis_x = max(1e-6, spec.anion_stoich * s_val * 2.4)

    missing_pow: float | None = None
    if spec.cation_stoich + spec.anion_stoich == 3:
        # Типова помилка: використали √ДР замість ∛(ДР / 4).
        missing_pow = math.sqrt(spec.ksp_25c)

    prompt = (
        f"Добуток розчинності {spec.formula_unicode} ({spec.name_uk}) при 25 °C становить "
        f"ДР = {ksp_txt} {spec.ksp_unit_uk}. Обчисліть молярну розчинність S "
        f"цієї сполуки у чистій воді (моль/л)."
    )

    return SolubilityTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="molar_solubility",
        electrolyte_id=electrolyte_id,
        prompt_uk=prompt,
        formula_latex=spec.solubility_formula_latex,
        substitution_latex=(
            rf"S = \sqrt{{{_ltx_sci(spec.ksp_25c)}}} = \; ?"
            if spec.cation_stoich + spec.anion_stoich == 2
            else rf"S = \sqrt[3]{{\frac{{{_ltx_sci(spec.ksp_25c)}}}{{4}}}} = \; ?"
        ),
        target_symbol_uk="S",
        target_unit_uk="моль/л",
        expected_value=s_val,
        expected_precipitate=None,
        sim_v1_ml=25.0,
        sim_c1_mol_l=2.0 * c_vis_m,
        sim_v2_ml=25.0,
        sim_c2_mol_l=2.0 * c_vis_x,
        no_dilution_trap_value=None,
        missing_power_trap_value=missing_pow,
    )


def _make_min_precipitant_task(
    task_id: str,
    number: int | None,
    title_uk: str,
    electrolyte_id: str,
    known_ion_conc_mol_l: float,
    target_role: CommonIonRole = "anion",
) -> SolubilityTask:
    spec = get_electrolyte(electrolyte_id)
    ans = min_precipitant_concentration(spec, known_ion_conc_mol_l, target_role=target_role)
    known_ion = spec.cation_formula if target_role == "anion" else spec.anion_formula
    target_ion = spec.anion_formula if target_role == "anion" else spec.cation_formula
    target_power = spec.anion_stoich if target_role == "anion" else spec.cation_stoich
    known_power = spec.cation_stoich if target_role == "anion" else spec.anion_stoich

    known_txt = format_scientific_ua(known_ion_conc_mol_l)
    ksp_txt = format_scientific_ua(spec.ksp_25c)

    missing_pow: float | None = None
    if target_power > 1 or known_power > 1:
        missing_pow = spec.ksp_25c / known_ion_conc_mol_l

    prompt = (
        f"У розчині {spec.name_uk} ({spec.source1_formula}) концентрація йонів "
        f"[{known_ion}] = {known_txt} моль/л. Для {spec.formula_unicode} при 25 °C "
        f"ДР = {ksp_txt}. Розрахуйте мінімальну рівноважну концентрацію осаджувача "
        f"[{target_ion}] для початку утворення осаду (моль/л)."
    )

    k_ltx = _ltx_ion(known_ion)
    t_ltx = _ltx_ion(target_ion)
    k_denom = rf"[{k_ltx}]^{known_power}" if known_power > 1 else rf"[{k_ltx}]"
    k_sub = rf"\left({_ltx_sci(known_ion_conc_mol_l)}\right)^{known_power}" if known_power > 1 else _ltx_sci(known_ion_conc_mol_l)

    if target_power == 2:
        formula_ltx = rf"[{t_ltx}] = \sqrt{{\frac{{K_{{\text{{sp}}}}}}{{{k_denom}}}}}"
        sub_ltx = rf"[{t_ltx}] = \sqrt{{\frac{{{_ltx_sci(spec.ksp_25c)}}}{{{k_sub}}}}} = \; ?"
    else:
        formula_ltx = rf"[{t_ltx}] = \frac{{K_{{\text{{sp}}}}}}{{{k_denom}}}"
        sub_ltx = rf"[{t_ltx}] = \frac{{{_ltx_sci(spec.ksp_25c)}}}{{{k_sub}}} = \; ?"

    # Для візуалізації змішування у task_review (трохи вище порога початку осадження).
    c1_vis = 2.0 * (known_ion_conc_mol_l if target_role == "anion" else ans * 2.5)
    c2_vis = 2.0 * (ans * 2.5 if target_role == "anion" else known_ion_conc_mol_l)

    return SolubilityTask(
        id=task_id,
        variant_number=number,
        title_uk=title_uk,
        category="min_precipitant",
        electrolyte_id=electrolyte_id,
        prompt_uk=prompt,
        formula_latex=formula_ltx,
        substitution_latex=sub_ltx,
        target_symbol_uk=f"[{target_ion}]",
        target_unit_uk="моль/л",
        expected_value=ans,
        expected_precipitate=None,
        sim_v1_ml=25.0,
        sim_c1_mol_l=c1_vis,
        sim_v2_ml=25.0,
        sim_c2_mol_l=c2_vis,
        no_dilution_trap_value=None,
        missing_power_trap_value=missing_pow,
    )


SOLUBILITY_TASK_VARIANTS: tuple[SolubilityTask, ...] = (
    # --- 6 варіантів на умову утворення осаду (Q vs ДР) ---
    # S01: без розбавлення Q = 2,4×10⁻¹⁰ > ДР, після розбавлення вдвічі Q = 6,0×10⁻¹¹ < ДР!
    _make_precipitation_task("S01", 1, "Варіант № 1", "AgCl", 25.0, 2.0e-5, 25.0, 1.2e-5),
    # S02: AgCl, Q = 1,0×10⁻⁸ > ДР = 1,8×10⁻¹⁰ → випадає осад.
    _make_precipitation_task("S02", 2, "Варіант № 2", "AgCl", 20.0, 2.0e-4, 20.0, 2.0e-4),
    # S03: PbI₂ (1:2), Q = 1,0×10⁻⁷ > ДР = 8,5×10⁻⁹ → «золотий дощ».
    _make_precipitation_task("S03", 3, "Варіант № 3", "PbI2", 25.0, 2.0e-3, 25.0, 2.0e-2),
    # S04: PbI₂ (1:2), після розбавлення Q = 1,0×10⁻¹⁰ < ДР (без розбавлення Q = 8×10⁻¹⁰; з квадратом).
    _make_precipitation_task("S04", 4, "Варіант № 4", "PbI2", 25.0, 8.0e-4, 25.0, 1.0e-3),
    # S05: Ag₂CrO₄ (2:1), Q = 2,0×10⁻¹¹ > ДР = 1,1×10⁻¹² → цегляно-червоний осад.
    _make_precipitation_task("S05", 5, "Варіант № 5", "Ag2CrO4", 20.0, 4.0e-4, 20.0, 1.0e-3),
    # S06: BaSO₄, Q = 6,0×10⁻¹¹ < ДР = 1,1×10⁻¹⁰ → осад не утворюється.
    _make_precipitation_task("S06", 6, "Варіант № 6", "BaSO4", 30.0, 1.2e-5, 20.0, 2.0e-5),
    # --- 4 варіанти на розрахунок молярної розчинності S за ДР ---
    _make_solubility_task("S07", 7, "Варіант № 7", "BaSO4"),
    _make_solubility_task("S08", 8, "Варіант № 8", "PbI2"),
    _make_solubility_task("S09", 9, "Варіант № 9", "Ag2CrO4"),
    _make_solubility_task("S10", 10, "Варіант № 10", "CaCO3"),
    # --- 2 варіанти на мінімальну концентрацію осаджувача ---
    _make_min_precipitant_task("S11", 11, "Варіант № 11", "AgCl", 1.5e-3, target_role="anion"),
    _make_min_precipitant_task("S12", 12, "Варіант № 12", "CuOH2", 1.0e-2, target_role="anion"),
)


def get_solubility_task_by_id(task_id: str) -> SolubilityTask:
    """Повертає варіант задачі за ідентифікатором (S01–S12)."""
    for task in SOLUBILITY_TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі з осадження: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> SolubilityTask:
    """Генерує випадкову задачу з осадження або розчинності."""
    gen = rng if rng is not None else random.SystemRandom()
    kind: TaskCategory = gen.choice(["precipitation_check", "molar_solubility", "min_precipitant"])
    el_id = gen.choice(["AgCl", "PbI2", "BaSO4", "Ag2CrO4", "CaCO3", "CuOH2"])
    spec: ElectrolyteSpec = get_electrolyte(el_id)
    uid = gen.randint(1000, 9999)

    if kind == "precipitation_check":
        want_precip = gen.choice([True, False])
        s0 = molar_solubility_pure(spec)
        factor = gen.uniform(2.5, 9.0) if want_precip else gen.uniform(0.18, 0.65)
        v1 = float(gen.choice([15, 20, 25, 30]))
        v2 = float(gen.choice([15, 20, 25, 30]))
        v_tot = v1 + v2
        c_m_target = spec.cation_stoich * s0 * factor
        c_x_target = spec.anion_stoich * s0 * factor
        c1 = float(f"{c_m_target * (v_tot / v1):.2g}")
        c2 = float(f"{c_x_target * (v_tot / v2):.2g}")
        return _make_precipitation_task(
            f"SRND-{uid}", None, f"Випадковий зразок № {uid}", el_id, v1, c1, v2, c2
        )

    if kind == "molar_solubility":
        return _make_solubility_task(f"SRND-{uid}", None, f"Випадковий зразок № {uid}", el_id)

    c_known_mant = gen.choice([1.0, 1.5, 2.0, 2.5, 4.0, 5.0])
    c_known_exp = gen.choice([-4, -3, -2])
    c_known = c_known_mant * (10.0**c_known_exp)
    return _make_min_precipitant_task(
        f"SRND-{uid}", None, f"Випадковий зразок № {uid}", el_id, c_known, target_role="anion"
    )


def _is_close_rel(a: float, b: float, rel_tol: float = 0.08) -> bool:
    if a <= 0.0 or b <= 0.0 or not math.isfinite(a) or not math.isfinite(b):
        return False
    return abs(a - b) / b <= rel_tol


def evaluate_solubility_task(
    task: SolubilityTask,
    student_value: float,
    predicted_precipitate: bool | None = None,
) -> SolubilityTaskEvaluation:
    """Оцінює відповідь студента та діагностує типові помилки."""
    ans = float(student_value)
    expected = float(task.expected_value)

    if not math.isfinite(ans) or ans < 0.0:
        rel_err_pct = 100.0
    else:
        rel_err_pct = abs(ans - expected) / max(abs(expected), 1e-30) * 100.0

    # Діагностика типових студентських помилок.
    detected_no_dilution = False
    detected_missing_power = False
    detected_power_of_10 = False

    if (
        task.no_dilution_trap_value is not None
        and rel_err_pct > 7.0
        and _is_close_rel(ans, task.no_dilution_trap_value, rel_tol=0.10)
    ):
        detected_no_dilution = True

    if (
        not detected_no_dilution
        and task.missing_power_trap_value is not None
        and rel_err_pct > 7.0
        and _is_close_rel(ans, task.missing_power_trap_value, rel_tol=0.12)
    ):
        detected_missing_power = True

    if (
        not detected_no_dilution
        and not detected_missing_power
        and ans > 0.0
        and expected > 0.0
        and rel_err_pct > 7.0
    ):
        exp_order = math.floor(math.log10(expected))
        ans_order = math.floor(math.log10(ans))
        if exp_order != ans_order:
            mant_ratio = (ans / (10.0**ans_order)) / (expected / (10.0**exp_order))
            if 0.85 <= mant_ratio <= 1.18:
                detected_power_of_10 = True

    exp_txt = format_scientific_ua(expected)
    ans_txt = format_scientific_ua(ans) if ans > 0.0 else "0"

    # --- Критерій 1 ---
    if task.category == "precipitation_check":
        pred_ok = predicted_precipitate is task.expected_precipitate
        expected_label = "Випаде осад" if task.expected_precipitate else "Осад не утвориться"
        spec = get_electrolyte(task.electrolyte_id)
        ksp_txt = format_scientific_ua(spec.ksp_25c)
        cmp_sym = ">" if task.expected_precipitate else "<"
        if pred_ok:
            primary_crit = SolubilityCriterionResult(
                key="primary",
                title_uk="1. Прогноз осадження",
                status="excellent",
                summary_uk="Правильно",
                detail_uk=(
                    f"Ви правильно визначили: «{expected_label}», "
                    f"оскільки Q = {exp_txt} {cmp_sym} ДР = {ksp_txt}."
                ),
            )
        else:
            primary_crit = SolubilityCriterionResult(
                key="primary",
                title_uk="1. Прогноз осадження",
                status="error",
                summary_uk=f"Невірно (очікувалося: {expected_label})",
                detail_uk=(
                    f"Порівняння йонного добутку з ДР показує: "
                    f"Q = {exp_txt} {cmp_sym} ДР = {ksp_txt}, тому правильний прогноз — «{expected_label}»."
                ),
            )
    else:
        exp_order = math.floor(math.log10(expected))
        order_ok = ans > 0.0 and math.floor(math.log10(ans)) == exp_order
        if order_ok:
            primary_crit = SolubilityCriterionResult(
                key="primary",
                title_uk="1. Порядок степеня 10",
                status="excellent",
                summary_uk="Правильно",
                detail_uk=f"Порядок величини ({exp_txt} {task.target_unit_uk}) визначено коректно.",
            )
        else:
            hint_extra = (
                " Зверніть увагу на стехіометрію (корінь кубічний або квадратний)."
                if detected_missing_power
                else " Перевірте операції зі степенями 10 під коренем або при діленні."
            )
            primary_crit = SolubilityCriterionResult(
                key="primary",
                title_uk="1. Порядок степеня 10",
                status="error",
                summary_uk="Помилка у степені",
                detail_uk=(
                    f"Введений порядок величини не збігається з очікуваним "
                    f"({exp_txt} {task.target_unit_uk}).{hint_extra}"
                ),
            )

    # --- Критерій 2: точність обчислення + діагностика ---
    if rel_err_pct <= 3.0:
        calc_crit = SolubilityCriterionResult(
            key="calculation",
            title_uk=f"2. Точність обчислення {task.target_symbol_uk}",
            status="excellent",
            summary_uk="Відмінно",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"(очікувано {exp_txt} {task.target_unit_uk}, похибка {fmt_ua(rel_err_pct, 2)}%, допуск ≤ 3%)."
            ),
        )
    elif rel_err_pct <= 7.0:
        calc_crit = SolubilityCriterionResult(
            key="calculation",
            title_uk=f"2. Точність обчислення {task.target_symbol_uk}",
            status="passed",
            summary_uk="Зараховано",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {ans_txt} {task.target_unit_uk} "
                f"при точному значенні {exp_txt} {task.target_unit_uk} "
                f"(похибка {fmt_ua(rel_err_pct, 2)}% — у межах допуску 3–7%)."
            ),
        )
    else:
        if detected_no_dilution:
            trap_hint = (
                " Типова помилка: не враховано розбавлення розчинів при змішуванні! "
                "Перед обчисленням Q потрібно поділити кожну концентрацію на сумарний об'єм (V₁ + V₂)."
            )
        elif detected_missing_power:
            trap_hint = (
                " Типова помилка: не враховано стехіометричний показник степеня! "
                "Для електролітів типу AB₂ або A₂B концентрацію відповідного йона слід підносити до квадрата, "
                "а розчинність знаходити за формулою кубічного кореня з ДР / 4."
            )
        elif detected_power_of_10:
            trap_hint = (
                " Мантису обчислено правильно, але допущено помилку в показнику степеня 10! "
                "Перевірте показники степенів при множенні, діленні або добуванні кореня."
            )
        else:
            trap_hint = " Перевірте розбавлення, стехіометричні степені та підстановку у формулу."

        calc_crit = SolubilityCriterionResult(
            key="calculation",
            title_uk=f"2. Точність обчислення {task.target_symbol_uk}",
            status="error",
            summary_uk="Похибка > 7%",
            detail_uk=(
                f"Введено {ans_txt} {task.target_unit_uk}, тоді як очікувалося "
                f"{exp_txt} {task.target_unit_uk} (похибка {fmt_ua(rel_err_pct, 2)}%).{trap_hint}"
            ),
        )

    calc_ok = rel_err_pct <= 7.0
    if task.category == "precipitation_check":
        primary_ok = predicted_precipitate is task.expected_precipitate
    else:
        primary_ok = primary_crit.status == "excellent"

    overall_passed = primary_ok and calc_ok
    if overall_passed and rel_err_pct <= 3.0:
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = "Відмінно! Розв'язок і висновок виконано точно."
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = "Зараховано! Результат у межах допустимої похибки (≤ 7%)."
    else:
        overall_status = "failed"
        overall_summary_uk = "Потрібно доопрацювати: зверніть увагу на розбір помилок нижче."

    return SolubilityTaskEvaluation(
        task=task,
        student_value=ans,
        expected_value=expected,
        rel_error_pct=rel_err_pct,
        predicted_precipitate=predicted_precipitate,
        detected_no_dilution_error=detected_no_dilution,
        detected_missing_power_error=detected_missing_power,
        detected_power_of_10_error=detected_power_of_10,
        primary_criterion=primary_crit,
        calculation_criterion=calc_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
