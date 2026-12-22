r"""Вкладка «⚡ Кінетика» для платформи ChemBench.

Дотримується єдиного UI-стандарту ChemBench:
- усі вхідні налаштування й CSV розміщено у `st.sidebar` під заголовком
  «⚙️ Налаштування кінетики»;
- усі числові параметри — через `st.number_input` (без `st.slider`);
- над полотном у головній області — лише компактний перемикач режимів
  «🔬 Демонстрація | 📝 Задача»;
- формули LaTeX — з `\text{...}` для одиниць і `\cdot` із пробілами.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.kinetics_engine import (
    R_J_MOL_K,
    REACTION_ORDER_LIST,
    REACTIONS,
    KineticsResult,
    fmt_ua,
    simulate_kinetics,
)
from core.formatting import format_scientific_ua
from core.kinetics_tasks import (
    CATEGORY_LABELS_UK,
    KINETICS_TASK_VARIANTS,
    KineticsCriterionResult,
    KineticsTask,
    KineticsTaskEvaluation,
    TaskCategory,
    evaluate_kinetics_task,
    generate_random_task,
)

_PREFIX = "kinetics_"
_CANVAS_HTML_PATH = Path(__file__).resolve().parent / "kinetics_canvas.html"
_DATA_SLOT_MARKER = "window.KINETICS_DATA = window.KINETICS_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"


def _fmt_latex_ua(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def build_kinetics_canvas_payload(
    result: KineticsResult,
    *,
    mode: str = "demo",
    show_charts: bool | None = None,
    storage_key: str | None = None,
) -> dict:
    """Формує JSON-сумісний об'єкт window.KINETICS_DATA для HTML5 Canvas."""
    resolved_show = (mode != "task_blind") if show_charts is None else bool(show_charts)
    ep = result.energy_profile
    rxn = result.reaction
    return {
        "mode": mode,
        "show_charts": resolved_show,
        "storage_key": storage_key,
        "reaction": {
            "id": rxn.id,
            "name_uk": rxn.name_uk,
            "equation_unicode": rxn.equation_unicode,
            "reactant_label_uk": rxn.reactant_label_uk,
            "product_label_uk": rxn.product_label_uk,
            "order": rxn.order,
            "catalyst_name_uk": rxn.catalyst_name_uk,
        },
        "c0_mol_l": round(float(result.c0_mol_l), 4),
        "temp_c": round(float(result.temp_c), 2),
        "temp_k": round(float(result.temp_k), 2),
        "use_catalyst": bool(result.use_catalyst),
        "t_half_s": float(result.t_half_s),
        "t_end_s": float(result.times_s[-1]),
        "energy": {
            "coord": [round(float(x), 4) for x in ep.coord],
            "uncat": [round(float(y), 3) for y in ep.energy_uncat_kj],
            "cat": [round(float(y), 3) for y in ep.energy_cat_kj],
            "e_reactants": round(float(ep.e_reactants_kj), 3),
            "e_products": round(float(ep.e_products_kj), 3),
            "ea_uncat": round(float(ep.ea_uncat_kj), 2),
            "ea_cat": round(float(ep.ea_cat_kj), 2),
            "delta_h": round(float(ep.delta_h_kj), 2),
        },
        "kinetics": {
            "times": [float(t) for t in result.times_s],
            "reactant": [round(float(c), 6) for c in result.reactant_conc],
            "product": [round(float(c), 6) for c in result.product_conc],
        },
    }


def render_kinetics_html(
    result: KineticsResult,
    *,
    mode: str = "demo",
    show_charts: bool | None = None,
    storage_key: str | None = None,
) -> str:
    """Читає шаблон kinetics_canvas.html та ін'єктує JSON."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    if _DATA_SLOT_MARKER not in template:
        raise ValueError(
            f"У шаблоні {_CANVAS_HTML_PATH.name} відсутній маркер {_DATA_SLOT_MARKER!r}."
        )
    payload = build_kinetics_canvas_payload(
        result,
        mode=mode,
        show_charts=show_charts,
        storage_key=storage_key,
    )
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(
        _DATA_SLOT_MARKER,
        f"window.KINETICS_DATA = {serialized};",
        1,
    )


def build_kinetics_csv_bytes(result: KineticsResult) -> bytes:
    """Експортує кінетичні криві c(t) у CSV (UTF-8 з BOM для Excel)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Час t, с", "[Реагент], моль/л", "[Продукт], моль/л"])
    for t, r_c, p_c in zip(result.times_s, result.reactant_conc, result.product_conc):
        writer.writerow([f"{float(t):.6g}", f"{float(r_c):.6f}", f"{float(p_c):.6f}"])
    return buffer.getvalue().encode("utf-8-sig")


def _render_criterion_card(criterion: KineticsCriterionResult) -> None:
    text = f"**{criterion.title_uk} — {criterion.summary_uk}**\n\n{criterion.detail_uk}"
    if criterion.status == "excellent":
        st.success(text)
    elif criterion.status == "passed":
        st.info(text)
    elif criterion.status == "warning":
        st.warning(text)
    else:
        st.error(text)


def _render_demo_mode() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Налаштування кінетики")

        reaction_id = st.selectbox(
            "Хімічна реакція",
            options=list(REACTION_ORDER_LIST),
            format_func=lambda rid: f"{REACTIONS[rid].equation_unicode} — {REACTIONS[rid].name_uk}",
            key=f"{_PREFIX}demo_reaction",
        )
        spec = REACTIONS[reaction_id]

        c0_mol_l = st.number_input(
            "Початкова концентрація c₀, моль/л",
            min_value=0.10,
            max_value=2.00,
            value=1.00,
            step=0.10,
            format="%.2f",
            key=f"{_PREFIX}demo_c0",
        )
        temp_c = st.number_input(
            "Температура t, °C",
            min_value=float(spec.temp_min_c),
            max_value=float(spec.temp_max_c),
            value=float(spec.default_temp_c),
            step=5.0,
            format="%.1f",
            key=f"{_PREFIX}demo_temp_{reaction_id}",
        )
        use_catalyst = st.toggle(
            "Каталізатор (увімк./вимк.)",
            value=False,
            key=f"{_PREFIX}demo_catalyst",
        )
        sidebar_download_slot = st.empty()

    result = simulate_kinetics(
        reaction_id=reaction_id,
        c0_mol_l=c0_mol_l,
        temp_c=temp_c,
        use_catalyst=use_catalyst,
    )
    csv_bytes = build_kinetics_csv_bytes(result)
    with sidebar_download_slot:
        st.download_button(
            label="📥 Завантажити кінетичні дані (CSV)",
            data=csv_bytes,
            file_name=f"chembench_kinetics_{reaction_id}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{_PREFIX}export_csv",
        )

    storage_key = f"chembench_kinetics_demo::{reaction_id}::{c0_mol_l:.2f}::{temp_c:.1f}::{int(use_catalyst)}"
    html_doc = render_kinetics_html(
        result,
        mode="demo",
        show_charts=True,
        storage_key=storage_key,
    )
    components.html(html_doc, height=620, scrolling=False)

    with st.expander("Методична довідка та формули", expanded=False):
        st.markdown(f"**{spec.name_uk}:** `{spec.equation_unicode}` — {spec.description_uk}")
        st.latex(
            rf"k(T) = A \cdot \exp\left(-\frac{{E_a \cdot 10^3}}{{R \cdot T}}\right), \quad "
            rf"R = {_fmt_latex_ua(R_J_MOL_K, 5)}\ \frac{{\text{{Дж}}}}{{\text{{моль}} \cdot \text{{К}}}}"
        )
        if spec.order == 0:
            st.latex(r"c(t) = c_0 - k \cdot t, \quad t_{1/2} = \frac{c_0}{2 \cdot k}")
        elif spec.order == 1:
            st.latex(r"c(t) = c_0 \cdot e^{-k \cdot t}, \quad t_{1/2} = \frac{\ln 2}{k}")
        else:
            st.latex(r"c(t) = \frac{c_0}{1 + k \cdot c_0 \cdot t}, \quad t_{1/2} = \frac{1}{k \cdot c_0}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Константа швидкості k", f"{format_scientific_ua(result.k_active)} {spec.k_unit_uk}")
        m2.metric(
            "Час напівперетворення t₁/₂",
            f"{format_scientific_ua(result.t_half_s)} с",
        )
        ea_now = spec.ea_cat_kj_mol if use_catalyst else spec.ea_uncat_kj_mol
        m3.metric("Енергія активації Ea", f"{fmt_ua(ea_now, 1)} кДж/моль")
        m4.metric("Ентальпія ΔH (незмінна)", f"{fmt_ua(spec.delta_h_kj_mol, 1)} кДж/моль")


def _init_task_state() -> None:
    defaults = {
        f"{_PREFIX}task_select": KINETICS_TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_answer": 0.0,
        f"{_PREFIX}task_category": "order_rate",
        f"{_PREFIX}task_show_charts": False,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_last_id": None,
        f"{_PREFIX}task_nonce": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_kinetics_attempt(*, bump_nonce: bool = False) -> None:
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_answer"] = 0.0
    st.session_state[f"{_PREFIX}task_show_charts"] = False
    st.session_state[f"{_PREFIX}task_show_calc"] = False
    if bump_nonce:
        st.session_state[f"{_PREFIX}task_nonce"] = int(st.session_state.get(f"{_PREFIX}task_nonce", 0)) + 1


def _activate_random_kinetics_task() -> None:
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_kinetics_attempt(bump_nonce=True)


def _retry_kinetics_task() -> None:
    _clear_kinetics_attempt(bump_nonce=True)


def _resolve_kinetics_task(label: str) -> KineticsTask:
    if label == RANDOM_TASK_OPTION:
        rnd = st.session_state.get(f"{_PREFIX}task_random")
        if rnd is None:
            rnd = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd
        return rnd
    for v in KINETICS_TASK_VARIANTS:
        if v.title_uk == label:
            return v
    return KINETICS_TASK_VARIANTS[0]


def _check_kinetics_submission(task: KineticsTask) -> None:
    cat: TaskCategory = st.session_state.get(f"{_PREFIX}task_category", "order_rate")
    ans = float(st.session_state.get(f"{_PREFIX}task_answer", 0.0))
    ev = evaluate_kinetics_task(task, cat, ans)
    st.session_state[f"{_PREFIX}task_evaluation"] = ev
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_charts"] = True


def _render_task_mode() -> None:
    _init_task_state()
    task_options = [v.title_uk for v in KINETICS_TASK_VARIANTS] + [RANDOM_TASK_OPTION]

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування кінетики")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=task_options,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            RANDOM_TASK_OPTION,
            on_click=_activate_random_kinetics_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        # Скидаємо попередню спробу при зміні варіанта ДО створення віджета toggle.
        task = _resolve_kinetics_task(selected_label)
        if st.session_state.get(f"{_PREFIX}task_last_id") != task.id:
            if st.session_state.get(f"{_PREFIX}task_last_id") is not None:
                _clear_kinetics_attempt(bump_nonce=True)
            st.session_state[f"{_PREFIX}task_last_id"] = task.id

        st.divider()
        show_charts = st.toggle(
            "👁️ Показати графіки кінетики",
            key=f"{_PREFIX}task_show_charts",
        )

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: KineticsTaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")
    nonce = int(st.session_state.get(f"{_PREFIX}task_nonce", 0))

    st.info(f"**{task.title_uk}.** {task.prompt_uk}")

    result = simulate_kinetics(
        reaction_id=task.reaction_id,
        c0_mol_l=task.c0_mol_l,
        temp_c=task.temp_c,
        use_catalyst=task.use_catalyst,
    )
    canvas_mode = "task_review" if (checked and evaluation is not None) else "task_blind"
    storage_key = f"chembench_kinetics_task::{task.id}::{nonce}"
    html_doc = render_kinetics_html(
        result,
        mode=canvas_mode,
        show_charts=show_charts,
        storage_key=storage_key,
    )
    components.html(html_doc, height=565, scrolling=False)

    col_left, col_right = st.columns([1.25, 1.0], gap="large")
    with col_left:
        selected_cat: TaskCategory = st.selectbox(
            "Оберіть тип розрахунку / формули",
            options=list(CATEGORY_LABELS_UK.keys()),
            format_func=lambda cid: CATEGORY_LABELS_UK[cid],
            key=f"{_PREFIX}task_category",
        )
        if selected_cat == task.category:
            st.latex(task.formula_latex)
            show_calc = st.checkbox(
                "Показати обчислення за підстановкою",
                key=f"{_PREFIX}task_show_calc",
            )
            if show_calc:
                exp_ltx = (
                    f"{task.expected_answer:.4f}".replace(".", "{,}")
                    if abs(task.expected_answer) < 0.1
                    else _fmt_latex_ua(task.expected_answer, 2)
                )
                unit_ltx = rf"\text{{{task.target_unit_uk}}}"
                if task.target_unit_uk == "с⁻¹":
                    unit_ltx = r"\text{с}^{-1}"
                st.latex(
                    task.substitution_latex.replace(
                        r"= \; ?",
                        rf"= {exp_ltx}\ {unit_ltx}",
                    )
                )
            else:
                st.latex(task.substitution_latex)
        else:
            st.caption("Оберіть відповідний тип розрахунку, щоб побачити робочу формулу з підстановкою.")

    with col_right:
        step_val = 0.0001 if abs(task.expected_answer) < 0.2 else 0.1
        fmt_str = "%.4f" if abs(task.expected_answer) < 0.2 else "%.2f"
        st.number_input(
            f"Ваша відповідь {task.target_symbol_uk}, {task.target_unit_uk}",
            min_value=0.0,
            max_value=250000.0,
            step=step_val,
            format=fmt_str,
            key=f"{_PREFIX}task_answer",
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "✅ Перевірити відповідь",
                type="primary",
                on_click=_check_kinetics_submission,
                args=(task,),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with b2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_retry_kinetics_task,
                use_container_width=True,
                key=f"{_PREFIX}task_retry_btn",
            )

    if checked and evaluation is not None:
        st.divider()
        st.markdown("#### 📊 Результат перевірки")
        if evaluation.overall_status == "excellent":
            st.success(f"**{evaluation.overall_summary_uk}**")
        elif evaluation.overall_status == "passed":
            st.info(f"**{evaluation.overall_summary_uk}**")
        else:
            st.error(f"**{evaluation.overall_summary_uk}**")

        use_sci = abs(evaluation.expected_answer) < 0.05 or abs(evaluation.expected_answer) >= 10000.0
        exp_txt = format_scientific_ua(evaluation.expected_answer) if use_sci else fmt_ua(evaluation.expected_answer, 2)
        ans_txt = format_scientific_ua(evaluation.student_answer) if use_sci else fmt_ua(evaluation.student_answer, 2)
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Очікувано ({task.target_symbol_uk})", f"{exp_txt} {task.target_unit_uk}")
        m2.metric(f"Ваша відповідь ({task.target_symbol_uk})", f"{ans_txt} {task.target_unit_uk}")
        m3.metric("Відносна похибка", f"{fmt_ua(evaluation.rel_error_pct, 2)}%")

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            _render_criterion_card(evaluation.method_criterion)
        with c2:
            _render_criterion_card(evaluation.units_criterion)
        with c3:
            _render_criterion_card(evaluation.accuracy_criterion)


def render() -> None:
    """Відображає вкладку «⚡ Кінетика» (два режими)."""
    active_mode = st.radio(
        "Режим роботи (Кінетика)",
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
