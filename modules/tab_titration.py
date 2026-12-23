"""Вкладка «Кислотно-основне титрування» для платформи ChemBench.

Реалізує двомодовий стандарт ChemBench:
- «🔬 Демонстрація» — вільний вибір усіх параметрів і повна візуалізація;
- «📝 Задача» — банк із 15 варіантів + випадковий зразок, сліпе титрування,
  автоматична підстановка у формулу та 4-пунктовий розбір результату.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.reagents import ACIDS, BASES, INDICATORS, REAGENTS, Reagent
from core.titration_engine import TitrationResult, fmt_ua, simulate_titration
from core.titration_tasks import (
    STANDARD_TITRANT_CONC_MOL_L,
    TASK_VARIANTS,
    CriterionResult,
    TaskEvaluation,
    TitrationTask,
    calculate_analyte_concentration,
    evaluate_task_submission,
    generate_random_task,
    simulate_task_titration,
    stoichiometric_coefficients,
)

_PREFIX = "titration_"
_BASE_DIR = Path(__file__).resolve().parent.parent
_CANVAS_HTML_PATH = _BASE_DIR / "components" / "titration_canvas.html"
_DATA_SLOT_MARKER = "window.TITRATION_DATA = window.TITRATION_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"

PAIR_TYPES: dict[str, tuple[str, str]] = {
    "Сильна кислота + Сильна основа": ("strong", "strong"),
    "Слабка кислота + Сильна основа": ("weak", "strong"),
    "Сильна кислота + Слабка основа": ("strong", "weak"),
    "Слабка кислота + Слабка основа": ("weak", "weak"),
}

DIRECTION_ACID_IN_FLASK = "Кислота в колбі (титрант — основа)"
DIRECTION_BASE_IN_FLASK = "Основа в колбі (титрант — кислота)"

# Порядок титрантів у режимі «Задача»: спочатку основи, потім кислоти.
_TASK_TITRANT_ORDER: tuple[str, ...] = tuple(BASES.keys()) + tuple(ACIDS.keys())

# Стехіометричні праві частини реакцій (8 кислот × 7 основ = 56) у Unicode-типографіці.
_REACTION_PRODUCTS: dict[tuple[str, str], str] = {
    # HCl
    ("HCl", "NaOH"): "NaCl + H₂O",
    ("HCl", "KOH"): "KCl + H₂O",
    ("HCl", "NH3_H2O"): "NH₄Cl + H₂O",
    ("HCl", "CH3NH2"): "CH₃NH₃Cl",
    ("HCl", "C5H5N"): "C₅H₅NHCl",
    ("HCl", "NaHCO3"): "NaCl + H₂O + CO₂↑",
    ("HCl", "Na2CO3"): "2NaCl + H₂O + CO₂↑",
    # HNO₃
    ("HNO3", "NaOH"): "NaNO₃ + H₂O",
    ("HNO3", "KOH"): "KNO₃ + H₂O",
    ("HNO3", "NH3_H2O"): "NH₄NO₃ + H₂O",
    ("HNO3", "CH3NH2"): "CH₃NH₃NO₃",
    ("HNO3", "C5H5N"): "C₅H₅NHNO₃",
    ("HNO3", "NaHCO3"): "NaNO₃ + H₂O + CO₂↑",
    ("HNO3", "Na2CO3"): "2NaNO₃ + H₂O + CO₂↑",
    # H₂SO₄ (2 еквіваленти)
    ("H2SO4", "NaOH"): "Na₂SO₄ + 2H₂O",
    ("H2SO4", "KOH"): "K₂SO₄ + 2H₂O",
    ("H2SO4", "NH3_H2O"): "(NH₄)₂SO₄ + 2H₂O",
    ("H2SO4", "CH3NH2"): "(CH₃NH₃)₂SO₄",
    ("H2SO4", "C5H5N"): "(C₅H₅NH)₂SO₄",
    ("H2SO4", "NaHCO3"): "Na₂SO₄ + 2H₂O + 2CO₂↑",
    ("H2SO4", "Na2CO3"): "Na₂SO₄ + H₂O + CO₂↑",
    # CH₃COOH
    ("CH3COOH", "NaOH"): "CH₃COONa + H₂O",
    ("CH3COOH", "KOH"): "CH₃COOK + H₂O",
    ("CH3COOH", "NH3_H2O"): "CH₃COONH₄ + H₂O",
    ("CH3COOH", "CH3NH2"): "CH₃COO⁻ + CH₃NH₃⁺",
    ("CH3COOH", "C5H5N"): "CH₃COO⁻ + C₅H₅NH⁺",
    ("CH3COOH", "NaHCO3"): "CH₃COONa + H₂O + CO₂↑",
    ("CH3COOH", "Na2CO3"): "2CH₃COONa + H₂O + CO₂↑",
    # HCOOH
    ("HCOOH", "NaOH"): "HCOONa + H₂O",
    ("HCOOH", "KOH"): "HCOOK + H₂O",
    ("HCOOH", "NH3_H2O"): "HCOONH₄ + H₂O",
    ("HCOOH", "CH3NH2"): "HCOO⁻ + CH₃NH₃⁺",
    ("HCOOH", "C5H5N"): "HCOO⁻ + C₅H₅NH⁺",
    ("HCOOH", "NaHCO3"): "HCOONa + H₂O + CO₂↑",
    ("HCOOH", "Na2CO3"): "2HCOONa + H₂O + CO₂↑",
    # HF
    ("HF", "NaOH"): "NaF + H₂O",
    ("HF", "KOH"): "KF + H₂O",
    ("HF", "NH3_H2O"): "NH₄F + H₂O",
    ("HF", "CH3NH2"): "CH₃NH₃F",
    ("HF", "C5H5N"): "C₅H₅NHF",
    ("HF", "NaHCO3"): "NaF + H₂O + CO₂↑",
    ("HF", "Na2CO3"): "2NaF + H₂O + CO₂↑",
    # C₆H₅COOH
    ("C6H5COOH", "NaOH"): "C₆H₅COONa + H₂O",
    ("C6H5COOH", "KOH"): "C₆H₅COOK + H₂O",
    ("C6H5COOH", "NH3_H2O"): "C₆H₅COONH₄ + H₂O",
    ("C6H5COOH", "CH3NH2"): "C₆H₅COO⁻ + CH₃NH₃⁺",
    ("C6H5COOH", "C5H5N"): "C₆H₅COO⁻ + C₅H₅NH⁺",
    ("C6H5COOH", "NaHCO3"): "C₆H₅COONa + H₂O + CO₂↑",
    ("C6H5COOH", "Na2CO3"): "2C₆H₅COONa + H₂O + CO₂↑",
    # H₂C₂O₄ (двохосновна слабка кислота)
    ("H2C2O4", "NaOH"): "Na₂C₂O₄ + 2H₂O",
    ("H2C2O4", "KOH"): "K₂C₂O₄ + 2H₂O",
    ("H2C2O4", "NH3_H2O"): "(NH₄)₂C₂O₄ + 2H₂O",
    ("H2C2O4", "CH3NH2"): "(CH₃NH₃)₂C₂O₄",
    ("H2C2O4", "C5H5N"): "(C₅H₅NH)₂C₂O₄",
    ("H2C2O4", "NaHCO3"): "Na₂C₂O₄ + 2H₂O + 2CO₂↑",
    ("H2C2O4", "Na2CO3"): "Na₂C₂O₄ + H₂O + CO₂↑",
}


def filter_reagents_by_strength(
    pool: dict[str, Reagent], strength: str
) -> list[str]:
    """Повертає список ідентифікаторів реагентів заданої сили."""
    return [rid for rid, reagent in pool.items() if reagent.strength == strength]


def format_reagent_option(reagent: Reagent) -> str:
    """Формує підпис реагенту для випадаючого списку з формулою та pKa/pKb."""
    if reagent.strength == "strong" and not reagent.weak_pk_values:
        return f"{reagent.formula_unicode} — {reagent.name_uk}"
    if reagent.category == "acid" and reagent.strong_equivalents == 1:
        pk2 = fmt_ua(reagent.weak_pk_values[0], 2)
        return f"{reagent.formula_unicode} — {reagent.name_uk} (pKa₂ = {pk2})"
    pk_label = "pKa" if reagent.category == "acid" else "pKb"
    if len(reagent.weak_pk_values) == 2:
        pk1 = fmt_ua(reagent.weak_pk_values[0], 2)
        pk2 = fmt_ua(reagent.weak_pk_values[1], 2)
        return f"{reagent.formula_unicode} — {reagent.name_uk} ({pk_label}₁ = {pk1}; {pk_label}₂ = {pk2})"
    pk_val = fmt_ua(reagent.weak_pk_values[0], 2)
    return f"{reagent.formula_unicode} — {reagent.name_uk} ({pk_label} = {pk_val})"


def format_task_titrant_option(reagent_id: str) -> str:
    """Формує підпис титранту для випадаючого списку в режимі «Задача»."""
    reagent = REAGENTS[reagent_id]
    cat_uk = "кислота" if reagent.category == "acid" else "основа"
    strength_uk = "сильна" if reagent.strength == "strong" else "слабка"
    return f"{reagent.formula_unicode} — {reagent.name_uk} ({strength_uk} {cat_uk})"


def build_balanced_reaction(acid: Reagent, base: Reagent) -> str:
    """Повертає збалансоване рівняння реакції нейтралізації з Unicode-індексами."""
    arrow = "⇌" if acid.strength == "weak" and base.strength == "weak" else "→"
    g = math.gcd(acid.total_equivalents, base.total_equivalents)
    acid_coeff = base.total_equivalents // g
    base_coeff = acid.total_equivalents // g
    acid_prefix = f"{acid_coeff}" if acid_coeff > 1 else ""
    base_prefix = f"{base_coeff}" if base_coeff > 1 else ""
    products = _REACTION_PRODUCTS.get((acid.id, base.id), "сіль + H₂O")
    return (
        f"{acid_prefix}{acid.formula_unicode} + "
        f"{base_prefix}{base.formula_unicode} {arrow} {products}"
    )


def build_stepwise_reactions(acid: Reagent, base: Reagent) -> list[str]:
    """Повертає ступеневі рівняння для двохосновних кислот і карбонатних основ."""
    if base.id == "Na2CO3" and acid.id == "HCl":
        return [
            "Na₂CO₃ + HCl → NaHCO₃ + NaCl",
            "NaHCO₃ + HCl → NaCl + H₂O + CO₂↑",
        ]
    if base.id == "Na2CO3" and acid.id == "HNO3":
        return [
            "Na₂CO₃ + HNO₃ → NaHCO₃ + NaNO₃",
            "NaHCO₃ + HNO₃ → NaNO₃ + H₂O + CO₂↑",
        ]
    if acid.id == "H2C2O4" and base.id == "NaOH":
        return [
            "H₂C₂O₄ + NaOH → NaHC₂O₄ + H₂O",
            "NaHC₂O₄ + NaOH → Na₂C₂O₄ + H₂O",
        ]
    if acid.id == "H2C2O4" and base.id == "KOH":
        return [
            "H₂C₂O₄ + KOH → KHC₂O₄ + H₂O",
            "KHC₂O₄ + KOH → K₂C₂O₄ + H₂O",
        ]
    return []


def _fmt_latex_ua(value: float, digits: int = 2) -> str:
    """Форматує число для LaTeX із десятковою комою без зайвого пробілу."""
    return f"{value:.{digits}f}".replace(".", "{,}")


def build_canvas_payload(
    result: TitrationResult,
    *,
    mode: str = "demo",
    storage_key: str | None = None,
    student_volume_ml: float | None = None,
    show_chart: bool | None = None,
) -> dict:
    """Формує JSON-сумісний об'єкт window.TITRATION_DATA для HTML5 Canvas."""
    ind = result.indicator
    resolved_show_chart = (
        (mode != "task_blind") if show_chart is None else bool(show_chart)
    )
    return {
        "mode": mode,
        "show_chart": resolved_show_chart,
        "storage_key": storage_key,
        "student_volume_ml": (
            round(float(student_volume_ml), 2)
            if student_volume_ml is not None
            else None
        ),
        "volumes": [round(float(v), 2) for v in result.volumes_ml],
        "ph": [round(float(p), 4) for p in result.ph_values],
        "rgba": [
            [c.r, c.g, c.b, round(float(c.a), 4)]
            for c in result.colors
        ],
        "max_volume_ml": round(float(result.volumes_ml[-1]), 2),
        "step_ml": round(float(result.volumes_ml[1] - result.volumes_ml[0]), 4)
        if len(result.volumes_ml) > 1
        else 0.05,
        "analyte": {
            "id": result.analyte.id,
            "name_uk": result.analyte.name_uk,
            "formula": result.analyte.formula_unicode,
            "category": result.analyte.category,
            "concentration": round(float(result.analyte_conc_mol_l), 4),
            "volume_ml": round(float(result.analyte_volume_ml), 2),
        },
        "titrant": {
            "id": result.titrant.id,
            "name_uk": result.titrant.name_uk,
            "formula": result.titrant.formula_unicode,
            "category": result.titrant.category,
            "concentration": round(float(result.titrant_conc_mol_l), 4),
        },
        "indicator": {
            "id": ind.id,
            "name_uk": ind.name_uk,
            "pk_in": ind.pk_in,
            "ph_min": ind.ph_min,
            "ph_max": ind.ph_max,
            "color_transition_uk": ind.color_transition_uk,
            "acid_rgba": list(ind.acid_rgba),
            "mid_rgba": list(ind.mid_rgba) if ind.mid_rgba is not None else None,
            "base_rgba": list(ind.base_rgba),
            "colorless_acid_form": ind.colorless_acid_form,
        },
        "v_eq": round(float(result.v_eq), 4) if result.v_eq is not None else None,
        "ph_eq": round(float(result.ph_eq), 4) if result.ph_eq is not None else None,
        "equivalence_points": [
            {
                "volume_ml": round(float(eq.volume_ml), 4),
                "ph": round(float(eq.ph), 4),
                "step": eq.step,
                "label_uk": eq.label_uk,
                "in_range": eq.in_range,
            }
            for eq in result.equivalence_points
        ],
    }


def render_titration_html(
    result: TitrationResult,
    *,
    mode: str = "demo",
    storage_key: str | None = None,
    student_volume_ml: float | None = None,
    show_chart: bool | None = None,
) -> str:
    """Читає шаблон HTML5 Canvas та безпечно ін'єктує JSON у window.TITRATION_DATA."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    if _DATA_SLOT_MARKER not in template:
        raise ValueError(
            f"У шаблоні {_CANVAS_HTML_PATH.name} відсутній маркер {_DATA_SLOT_MARKER!r}."
        )
    payload = build_canvas_payload(
        result,
        mode=mode,
        storage_key=storage_key,
        student_volume_ml=student_volume_ml,
        show_chart=show_chart,
    )
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(
        _DATA_SLOT_MARKER,
        f"window.TITRATION_DATA = {serialized};",
        1,
    )


def build_csv_bytes(result: TitrationResult) -> bytes:
    """Формує таблицю кривої титрування у CSV (UTF-8 з BOM для Excel)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Об'єм титранту, мл", "pH розчину", "Колір розчину (RGBA)"])
    for vol, ph, color in zip(result.volumes_ml, result.ph_values, result.colors):
        writer.writerow([f"{float(vol):.2f}", f"{float(ph):.4f}", color.to_css()])
    return buffer.getvalue().encode("utf-8-sig")


def _render_indicator_banner(assessment) -> None:
    """Відображає кольорову методичну оцінку доцільності індикатора."""
    if assessment.status == "optimal":
        st.success(assessment.message_uk)
    elif assessment.status == "acceptable":
        st.warning(assessment.message_uk)
    else:
        st.error(assessment.message_uk)


def _render_criterion_card(criterion: CriterionResult) -> None:
    """Відображає один пункт 4-критеріального розбору результату."""
    header = f"**{criterion.title_uk} — {criterion.summary_uk}**\n\n{criterion.detail_uk}"
    if criterion.status == "excellent":
        st.success(header)
    elif criterion.status == "passed":
        st.info(header)
    elif criterion.status == "warning":
        st.warning(header)
    else:
        st.error(header)


def _init_task_state() -> None:
    """Ініціалізує ізольовані ключі стану режиму «Задача»."""
    defaults = {
        f"{_PREFIX}task_select": TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_run_nonce": 0,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_v_stud": 0.0,
        f"{_PREFIX}task_c_stud": 0.0,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_show_chart": False,
        f"{_PREFIX}task_last_config": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _clear_attempt_state(*, bump_nonce: bool) -> None:
    """Скидає результати поточної спроби без зміни обраного варіанта."""
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_v_stud"] = 0.0
    st.session_state[f"{_PREFIX}task_c_stud"] = 0.0
    st.session_state[f"{_PREFIX}task_show_calc"] = False
    st.session_state[f"{_PREFIX}task_show_chart"] = False
    if bump_nonce:
        st.session_state[f"{_PREFIX}task_run_nonce"] = (
            int(st.session_state.get(f"{_PREFIX}task_run_nonce", 0)) + 1
        )


def _activate_random_task() -> None:
    """Callback кнопки «Випадковий зразок»."""
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_attempt_state(bump_nonce=True)


def _reset_task_attempt() -> None:
    """Callback кнопки «Спробувати ще раз»."""
    _clear_attempt_state(bump_nonce=True)


def _handle_check_submission(
    task: TitrationTask,
    titrant_id: str,
    titrant_conc: float,
    indicator_id: str,
) -> None:
    """Callback кнопки «Перевірити відповідь»."""
    v_stud = float(st.session_state.get(f"{_PREFIX}task_v_stud", 0.0))
    c_stud = float(st.session_state.get(f"{_PREFIX}task_c_stud", 0.0))
    evaluation = evaluate_task_submission(
        task=task,
        titrant_id=titrant_id,
        titrant_conc_mol_l=titrant_conc,
        indicator_id=indicator_id,
        student_volume_ml=v_stud,
        student_conc_mol_l=c_stud,
        max_volume_ml=50.0,
    )
    st.session_state[f"{_PREFIX}task_evaluation"] = evaluation
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_chart"] = True


def _resolve_selected_task(selected_label: str) -> TitrationTask:
    """Повертає активну задачу за підписом у випадаючому списку."""
    if selected_label == RANDOM_TASK_OPTION:
        rnd_task = st.session_state.get(f"{_PREFIX}task_random")
        if rnd_task is None:
            rnd_task = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd_task
        return rnd_task
    for variant in TASK_VARIANTS:
        if variant.title_uk == selected_label:
            return variant
    return TASK_VARIANTS[0]


def _render_demo_mode() -> None:
    """Відображає класичний режим «🔬 Демонстрація» без зміни логіки."""
    pair_names = list(PAIR_TYPES.keys())
    indicator_ids = list(INDICATORS.keys())

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування титрування")

        pair_label = st.selectbox(
            "Тип кислотно-основної пари",
            options=pair_names,
            index=1,  # Типово: Слабка кислота + Сильна основа (наочний перехід).
            key=f"{_PREFIX}pair_type",
        )
        acid_strength, base_strength = PAIR_TYPES[pair_label]

        direction = st.radio(
            "Напрямок титрування",
            options=[DIRECTION_ACID_IN_FLASK, DIRECTION_BASE_IN_FLASK],
            key=f"{_PREFIX}direction",
        )

        acid_options = filter_reagents_by_strength(ACIDS, acid_strength)
        base_options = filter_reagents_by_strength(BASES, base_strength)

        acid_id = st.selectbox(
            "Кислота",
            options=acid_options,
            format_func=lambda rid: format_reagent_option(ACIDS[rid]),
            key=f"{_PREFIX}acid_{acid_strength}",
        )
        base_id = st.selectbox(
            "Основа",
            options=base_options,
            format_func=lambda rid: format_reagent_option(BASES[rid]),
            key=f"{_PREFIX}base_{base_strength}",
        )

        col_ca, col_cb = st.columns(2)
        with col_ca:
            acid_conc = st.number_input(
                "c(кислоти), моль/л",
                min_value=0.01,
                max_value=1.00,
                value=0.10,
                step=0.01,
                format="%.2f",
                key=f"{_PREFIX}acid_conc",
            )
        with col_cb:
            base_conc = st.number_input(
                "c(основи), моль/л",
                min_value=0.01,
                max_value=1.00,
                value=0.10,
                step=0.01,
                format="%.2f",
                key=f"{_PREFIX}base_conc",
            )

        analyte_volume_ml = st.number_input(
            "Об'єм розчину в колбі, мл",
            min_value=10.0,
            max_value=50.0,
            value=25.0,
            step=1.0,
            format="%.1f",
            key=f"{_PREFIX}analyte_volume_ml",
        )

        indicator_id = st.selectbox(
            "Індикатор",
            options=indicator_ids,
            index=0,
            format_func=lambda iid: INDICATORS[iid].display_label,
            key=f"{_PREFIX}indicator",
        )

        sidebar_download_slot = st.empty()

    if direction == DIRECTION_ACID_IN_FLASK:
        analyte_id, analyte_conc = acid_id, acid_conc
        titrant_id, titrant_conc = base_id, base_conc
    else:
        analyte_id, analyte_conc = base_id, base_conc
        titrant_id, titrant_conc = acid_id, acid_conc

    try:
        result = simulate_titration(
            analyte_id=analyte_id,
            analyte_volume_ml=analyte_volume_ml,
            analyte_conc_mol_l=analyte_conc,
            titrant_id=titrant_id,
            titrant_conc_mol_l=titrant_conc,
            indicator_id=indicator_id,
            max_volume_ml=50.0,
            step_ml=0.05,
        )
    except ValueError as exc:
        st.error(f"Помилка розрахунку: {exc}")
        return

    full_eq = result.equivalence_points[-1]
    overflow_hint: str | None = None
    if full_eq.volume_ml > 50.0:
        overflow_hint = (
            f"Повна нейтралізація настає при V = {fmt_ua(full_eq.volume_ml, 1)} мл "
            "(поза шкалою бюретки 50 мл) — зменшіть об'єм аналіту (наприклад, до 15–20 мл) "
            "або збільште концентрацію титранту."
        )
    elif full_eq.volume_ml > 48.0:
        overflow_hint = (
            f"Повна нейтралізація настає при V = {fmt_ua(full_eq.volume_ml, 1)} мл "
            "(на межі шкали бюретки 50 мл) — зменшіть об'єм аналіту (наприклад, до 15–20 мл) "
            "або збільште концентрацію титранту."
        )

    csv_bytes = build_csv_bytes(result)
    csv_filename = f"chembench_titration_{result.analyte.id}_{result.titrant.id}.csv"

    with sidebar_download_slot:
        if overflow_hint is not None:
            st.warning(overflow_hint)
        st.download_button(
            label="📥 Завантажити дані кривої (CSV)",
            data=csv_bytes,
            file_name=csv_filename,
            mime="text/csv",
            key=f"{_PREFIX}export_csv_sidebar",
            use_container_width=True,
        )

    # Головний інтерактивний HTML5 Canvas симулятор (60 FPS).
    html_doc = render_titration_html(result, mode="demo")
    components.html(html_doc, height=690, scrolling=False)

    # Методична довідка для викладача (згортається).
    assessment = result.indicator_assessment
    reaction_eq = build_balanced_reaction(ACIDS[acid_id], BASES[base_id])
    stepwise_eqs = build_stepwise_reactions(ACIDS[acid_id], BASES[base_id])

    with st.expander("Методична довідка та рівняння реакції", expanded=False):
        if overflow_hint is not None:
            st.warning(overflow_hint)
        if stepwise_eqs:
            st.markdown(
                f"**Ступінь 1:**  `{stepwise_eqs[0]}`  \n"
                f"**Ступінь 2:**  `{stepwise_eqs[1]}`  \n"
                f"**Сумарне рівняння:**  `{reaction_eq}`"
            )
        else:
            st.markdown(f"**Рівняння реакції:**  `{reaction_eq}`")

        if len(result.equivalence_points) == 2:
            eq1, eq2 = result.equivalence_points[0], result.equivalence_points[1]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Початковий pH", fmt_ua(result.initial_ph, 2))
            m2.metric("V екв. 1", f"{fmt_ua(eq1.volume_ml, 2)} мл")
            m3.metric("pH екв. 1", fmt_ua(eq1.ph, 2))
            m4.metric("V екв. 2", f"{fmt_ua(eq2.volume_ml, 2)} мл")
            m5.metric("pH екв. 2", fmt_ua(eq2.ph, 2))
        else:
            eq = result.equivalence_points[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Початковий pH", fmt_ua(result.initial_ph, 2))
            m2.metric("Теоретичний V екв.", f"{fmt_ua(eq.volume_ml, 2)} мл")
            m3.metric("pH у точці еквівалентності", fmt_ua(eq.ph, 2))
            if assessment.jump_ph_min is not None and assessment.jump_ph_max is not None:
                m4.metric(
                    "Стрибок pH (±0,1%)",
                    f"{fmt_ua(assessment.jump_ph_min, 2)}–{fmt_ua(assessment.jump_ph_max, 2)}",
                )
            else:
                m4.metric("Стрибок pH (±0,1%)", "—")

        _render_indicator_banner(assessment)

        st.download_button(
            label="📥 Завантажити таблицю даних кривої (CSV, UTF-8 з BOM)",
            data=csv_bytes,
            file_name=csv_filename,
            mime="text/csv",
            key=f"{_PREFIX}export_csv_main",
        )


def _render_task_result_card(evaluation: TaskEvaluation) -> None:
    """Відображає підсумкову картку результату та 4-пунктовий розбір."""
    st.markdown("#### 📊 Результат перевірки")

    if evaluation.overall_status == "excellent":
        st.success(f"**{evaluation.overall_summary_uk}**")
    elif evaluation.overall_status == "passed":
        st.info(f"**{evaluation.overall_summary_uk}**")
    else:
        st.error(f"**{evaluation.overall_summary_uk}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Істинна концентрація c іст.",
        f"{fmt_ua(evaluation.task.true_conc_mol_l, 3)} моль/л",
    )
    m2.metric(
        "Істинний об'єм V екв.",
        f"{fmt_ua(evaluation.true_v_eq_ml, 2)} мл"
        if evaluation.true_v_eq_ml is not None
        else "—",
    )
    m3.metric(
        "Похибка титрування",
        f"{fmt_ua(evaluation.volume_rel_error_pct, 2)}%"
        if evaluation.volume_rel_error_pct is not None
        else "—",
    )
    m4.metric(
        "Похибка концентрації",
        f"{fmt_ua(evaluation.conc_true_rel_error_pct, 2)}%"
        if evaluation.conc_true_rel_error_pct is not None
        else "—",
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        _render_criterion_card(evaluation.titrant_criterion)
        _render_criterion_card(evaluation.titration_criterion)
    with c2:
        _render_criterion_card(evaluation.indicator_criterion)
        _render_criterion_card(evaluation.calculation_criterion)


def _render_task_mode() -> None:
    """Відображає режим «📝 Задача» (визначення невідомої концентрації)."""
    _init_task_state()
    task_options = [v.title_uk for v in TASK_VARIANTS] + [RANDOM_TASK_OPTION]
    indicator_ids = list(INDICATORS.keys())

    with st.sidebar:
        st.markdown("### 📝 Крок 1. Вибір завдання")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=task_options,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            RANDOM_TASK_OPTION,
            on_click=_activate_random_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        task = _resolve_selected_task(selected_label)
        analyte = REAGENTS[task.analyte_id]
        v_x_text = (
            fmt_ua(task.analyte_volume_ml, 0)
            if abs(task.analyte_volume_ml - round(task.analyte_volume_ml)) < 1e-6
            else fmt_ua(task.analyte_volume_ml, 1)
        )
        instruction_line = (
            f"\n\n**Вказівка:** {task.instruction_uk}" if task.instruction_uk else ""
        )
        st.info(
            f"**{task.title_uk}**\n\n"
            f"У колбі: **{task.analyte_label_uk}** ({analyte.name_uk})\n\n"
            f"Об'єм проби: **Vₓ = {v_x_text} мл**\n\n"
            f"Концентрація: **cₓ = ? моль/л**{instruction_line}"
        )

        st.markdown("### 🧪 Крок 2. Підготовка експерименту")
        titrant_id = st.selectbox(
            "Титрант у бюретці",
            options=list(_TASK_TITRANT_ORDER),
            format_func=format_task_titrant_option,
            key=f"{_PREFIX}task_titrant",
        )
        titrant_conc = st.number_input(
            "Концентрація титранту, моль/л",
            min_value=0.01,
            max_value=1.00,
            value=STANDARD_TITRANT_CONC_MOL_L,
            step=0.01,
            format="%.2f",
            key=f"{_PREFIX}task_titrant_conc",
        )
        indicator_id = st.selectbox(
            "Індикатор",
            options=indicator_ids,
            format_func=lambda iid: INDICATORS[iid].display_label,
            key=f"{_PREFIX}task_indicator",
        )

        titrant = REAGENTS[titrant_id]
        same_category = analyte.category == titrant.category
        if same_category:
            need_uk = "основу" if analyte.category == "acid" else "кислоту"
            st.warning(
                f"Увага: реакція нейтралізації між {analyte.formula_unicode} та "
                f"{titrant.formula_unicode} не відбудеться. Оберіть як титрант {need_uk}."
            )

    # При зміні задачі або параметрів експерименту скидаємо попередню перевірку до рендеру полів вводу.
    current_config = (task.id, titrant_id, round(float(titrant_conc), 4), indicator_id)
    last_config = st.session_state.get(f"{_PREFIX}task_last_config")
    if last_config is not None and last_config != current_config:
        _clear_attempt_state(bump_nonce=False)
    st.session_state[f"{_PREFIX}task_last_config"] = current_config

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: TaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")
    run_nonce = int(st.session_state.get(f"{_PREFIX}task_run_nonce", 0))

    # Компактний рядок умови + перемикач видимості графіка над правою панеллю.
    col_step3, col_chart_toggle = st.columns([1.15, 1.0], vertical_alignment="center")
    with col_step3:
        task_note = f" · **{task.instruction_uk}**" if task.instruction_uk else ""
        st.markdown(
            f"**Крок 3. Проведення титрування** · {task.title_uk}: "
            f"**{task.analyte_label_uk}** ({v_x_text} мл) · "
            f"титрант: **{titrant.formula_unicode}** ({fmt_ua(titrant_conc, 2)} М) · "
            f"індикатор: **{INDICATORS[indicator_id].name_uk}**{task_note}"
        )
    with col_chart_toggle:
        show_task_chart = st.toggle(
            "👁️ Показати графік титрування (для розбору помилки)",
            key=f"{_PREFIX}task_show_chart",
        )
    if same_category:
        need_uk = "основу (наприклад, NaOH)" if analyte.category == "acid" else "кислоту (наприклад, HCl)"
        st.warning(
            f"Реакція нейтралізації не відбудеться: {analyte.formula_unicode} і "
            f"{titrant.formula_unicode} належать до одного класу сполук. "
            f"Дослід не заблоковано, але для визначення концентрації оберіть {need_uk}."
        )

    try:
        result = simulate_task_titration(
            task=task,
            titrant_id=titrant_id,
            titrant_conc_mol_l=titrant_conc,
            indicator_id=indicator_id,
            max_volume_ml=50.0,
            step_ml=0.05,
        )
    except ValueError as exc:
        st.error(f"Помилка розрахунку: {exc}")
        return

    storage_key = (
        f"chembench_titration_vol::{task.id}::{titrant_id}::"
        f"{titrant_conc:.4f}::{indicator_id}::{run_nonce}"
    )
    canvas_mode = "task_review" if checked and evaluation is not None else "task_blind"
    student_vol_marker = (
        evaluation.student_volume_ml if (checked and evaluation is not None) else None
    )
    html_doc = render_titration_html(
        result,
        mode=canvas_mode,
        storage_key=storage_key,
        student_volume_ml=student_vol_marker,
        show_chart=show_task_chart,
    )
    components.html(html_doc, height=660, scrolling=False)

    # Крок 4 — Розрахунок і перевірка.
    st.markdown("#### 🧮 Крок 4. Розрахунок і перевірка")
    col_formula, col_inputs = st.columns([1.2, 1.0], gap="large")

    nu_x, nu_t = stoichiometric_coefficients(analyte, titrant)
    with col_formula:
        if same_category:
            st.info(
                "Оберіть титрант протилежного хімічного характеру, щоб скласти "
                "рівняння реакції нейтралізації та визначити стехіометричні коефіцієнти."
            )
        else:
            acid_obj = analyte if analyte.category == "acid" else titrant
            base_obj = titrant if analyte.category == "acid" else analyte
            reaction_eq = build_balanced_reaction(acid_obj, base_obj)
            st.markdown(
                f"**Рівняння реакції:** `{reaction_eq}`  "
                f"(стехіометрія: νₓ = {nu_x}, ν титр. = {nu_t})"
            )

        st.latex(
            r"c_x = \frac{c_{\text{титр}} \cdot V_{\text{титр}}}{V_x} \cdot \frac{\nu_x}{\nu_{\text{титр}}}"
        )

        v_entered = float(st.session_state.get(f"{_PREFIX}task_v_stud", 0.0))
        if v_entered > 0.0 and not same_category:
            c_t_ltx = _fmt_latex_ua(float(titrant_conc), 2)
            v_t_ltx = _fmt_latex_ua(v_entered, 2)
            v_x_ltx = (
                f"{int(round(task.analyte_volume_ml))}"
                if abs(task.analyte_volume_ml - round(task.analyte_volume_ml)) < 1e-6
                else _fmt_latex_ua(task.analyte_volume_ml, 1)
            )
            show_calc = st.checkbox(
                "Показати обчислення за підстановкою",
                key=f"{_PREFIX}task_show_calc",
            )
            if show_calc:
                calc_val = calculate_analyte_concentration(
                    titrant_conc_mol_l=titrant_conc,
                    titrant_volume_ml=v_entered,
                    analyte_volume_ml=task.analyte_volume_ml,
                    nu_analyte=nu_x,
                    nu_titrant=nu_t,
                )
                rhs = rf"= {_fmt_latex_ua(calc_val, 3)}\ \text{{моль/л}}"
            else:
                rhs = r"= \; ?"
            st.latex(
                rf"c_x = \frac{{{c_t_ltx} \cdot {v_t_ltx}}}{{{v_x_ltx}}} \cdot \frac{{{nu_x}}}{{{nu_t}}} {rhs}"
            )
        elif not same_category:
            st.caption(
                "Після введення витраченого об'єму V титр. > 0 мл тут автоматично з'явиться "
                "підстановка числових даних у формулу."
            )

    with col_inputs:
        st.number_input(
            "Витрачений об'єм титранту V титр., мл",
            min_value=0.0,
            max_value=50.0,
            step=0.05,
            format="%.2f",
            key=f"{_PREFIX}task_v_stud",
        )
        st.number_input(
            "Визначена концентрація cₓ, моль/л",
            min_value=0.0,
            max_value=5.0,
            step=0.001,
            format="%.3f",
            key=f"{_PREFIX}task_c_stud",
        )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            st.button(
                "✅ Перевірити відповідь",
                type="primary",
                on_click=_handle_check_submission,
                args=(task, titrant_id, float(titrant_conc), indicator_id),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with btn_col2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_reset_task_attempt,
                use_container_width=True,
                key=f"{_PREFIX}task_retry_btn",
            )

    if checked and evaluation is not None:
        st.divider()
        _render_task_result_card(evaluation)


def render() -> None:
    """Відображає вкладку «Кислотно-основне титрування» (два режими)."""
    active_mode = st.radio(
        "Режим роботи",
        options=[MODE_DEMO, MODE_TASK],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key=f"{_PREFIX}mode",
    )
    if active_mode == MODE_TASK:
        _render_task_mode()
    else:
        _render_demo_mode()
