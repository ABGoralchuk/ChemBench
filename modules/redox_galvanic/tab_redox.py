r"""Вкладка «🔋 ОВР і елементи» для платформи ChemBench.

Дотримується єдиного UI-стандарту ChemBench:
- усі налаштування активної теми та кнопка експорту CSV розміщено у `st.sidebar`
  під заголовком «⚙️ Налаштування ОВР і елементів»;
- усі числові параметри — через `st.number_input` (жодних `st.slider`);
- наукова нотація — виключно через `core.formatting.format_scientific_ua`;
- суворо без сирих символів `^` і `_` у видимих текстах UI, метриках і Canvas.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.formatting import format_scientific_ua
from core.redox_engine import (
    HALF_CELL_ORDER_LIST,
    HALF_CELLS,
    GalvanicCellResult,
    fmt_signed_v,
    fmt_ua,
    generate_emf_concentration_curve,
    simulate_galvanic_cell,
)
from core.redox_tasks import (
    ANODE_SIDE_LABELS_UK,
    CATEGORY_LABELS_UK,
    REDOX_TASK_VARIANTS,
    RedoxCriterionResult,
    RedoxTask,
    RedoxTaskEvaluation,
    evaluate_redox_task,
    generate_random_task,
)

_PREFIX = "redox_galvanic_"
_CANVAS_HTML_PATH = Path(__file__).resolve().parent / "redox_canvas.html"
_DATA_SLOT_MARKER = "window.REDOX_DATA = window.REDOX_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"


def _build_canvas_payload(
    result: GalvanicCellResult,
    mode: str,
    show_chart: bool,
) -> dict[str, object]:
    def _hc_dict(spec, conc: float, e_v: float) -> dict[str, object]:
        return {
            "id": spec.id,
            "couple_unicode": spec.couple_unicode,
            "name_uk": spec.name_uk,
            "metal_formula": spec.metal_formula,
            "ion_formula": spec.ion_formula,
            "e_std_v": float(spec.e_std_v),
            "e_v": float(e_v),
            "conc_mol_l": float(conc),
            "is_hydrogen": bool(spec.is_hydrogen),
            "metal_hex": spec.metal_hex,
            "metal_highlight_hex": spec.metal_highlight_hex,
            "solution_rgb": list(spec.solution_rgb),
            "solution_max_alpha": float(spec.solution_max_alpha),
        }

    return {
        "mode": mode,
        "show_chart": bool(show_chart),
        "temp_c": float(result.temp_c),
        "anode_side": result.anode_side,
        "is_equilibrium": bool(result.is_equilibrium),
        "emf_v": float(result.emf_v),
        "emf_std_v": float(result.emf_std_v),
        "e_anode_v": float(result.e_anode_v),
        "e_cathode_v": float(result.e_cathode_v),
        "left": _hc_dict(result.left_cell, result.left_conc_mol_l, result.left_e_v),
        "right": _hc_dict(result.right_cell, result.right_conc_mol_l, result.right_e_v),
        "anode_half_eq": result.anode_half_eq_unicode,
        "cathode_half_eq": result.cathode_half_eq_unicode,
        "overall_eq": result.overall_eq_unicode,
        "cell_notation_iupac": result.cell_notation_iupac,
    }


def render_redox_html(
    result: GalvanicCellResult,
    mode: str = "demo",
    show_chart: bool = True,
) -> str:
    """Підставляє розрахункові дані в локальний офлайн-шаблон HTML5 Canvas."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    payload = _build_canvas_payload(result, mode=mode, show_chart=show_chart)
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(_DATA_SLOT_MARKER, f"window.REDOX_DATA = {payload_json};", 1)


def build_redox_csv_bytes(result: GalvanicCellResult) -> bytes:
    """Формує CSV залежності ЕРС від концентрації правого йона (UTF-8 з BOM)."""
    curve = generate_emf_concentration_curve(
        result.left_cell.id,
        result.left_conc_mol_l,
        result.right_cell.id,
        temp_c=result.temp_c,
        n_points=25,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            f"Концентрація правого йона [{result.right_cell.ion_formula}], моль/л",
            "Потенціал лівого електрода, В",
            "Потенціал правого електрода, В",
            "ЕРС елемента, В",
            "Енергія Гіббса ΔG, кДж/моль",
            "Анодна пара",
        ]
    )
    for row in curve:
        writer.writerow(
            [
                f"{float(row['right_conc_mol_l']):.6e}",
                f"{float(row['e_left_v']):.4f}",
                f"{float(row['e_right_v']):.4f}",
                f"{float(row['emf_v']):.4f}",
                f"{float(row['delta_g_kj_mol']):.2f}",
                str(row["anode_couple"]),
            ]
        )
    return buf.getvalue().encode("utf-8-sig")


def _render_criterion_card(crit: RedoxCriterionResult) -> None:
    color_map = {
        "excellent": ("#166534", "#f0fdf4", "#86efac", "✅"),
        "passed": ("#1e40af", "#eff6ff", "#93c5fd", "☑️"),
        "warning": ("#92400e", "#fffbeb", "#fcd34d", "⚠️"),
        "error": ("#991b1b", "#fef2f2", "#fca5a5", "❌"),
    }
    fg, bg, border, icon = color_map[crit.status]
    st.markdown(
        (
            f'<div style="border:1.5px solid {border}; background:{bg}; border-radius:10px; '
            f'padding:10px 12px; margin-bottom:8px;">'
            f'<div style="font-weight:700; color:{fg}; font-size:0.95rem;">'
            f"{icon} {crit.title_uk} — {crit.summary_uk}</div>"
            f'<div style="color:#1e293b; font-size:0.88rem; margin-top:4px; line-height:1.4;">'
            f"{crit.detail_uk}</div></div>"
        ),
        unsafe_allow_html=True,
    )


def _init_demo_state() -> None:
    defaults = {
        f"{_PREFIX}demo_left_id": "Zn",
        f"{_PREFIX}demo_left_mant": 1.00,
        f"{_PREFIX}demo_left_exp": 0,
        f"{_PREFIX}demo_right_id": "Cu",
        f"{_PREFIX}demo_right_mant": 1.00,
        f"{_PREFIX}demo_right_exp": 0,
        f"{_PREFIX}demo_temp_c": 25.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_demo_mode() -> None:
    _init_demo_state()

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування ОВР і елементів")

        fmt_hc = lambda cid: (
            f"{HALF_CELLS[cid].couple_unicode} — {HALF_CELLS[cid].name_uk} "
            f"(E° = {fmt_signed_v(HALF_CELLS[cid].e_std_v, 2)})"
        )

        st.markdown("**Лівий напівелемент**")
        left_id = st.selectbox(
            "Електродна пара (ліворуч)",
            options=list(HALF_CELL_ORDER_LIST),
            format_func=fmt_hc,
            key=f"{_PREFIX}demo_left_id",
        )
        lc1, lc2 = st.columns(2)
        with lc1:
            l_mant = st.number_input(
                "Мантиса (лівий)",
                min_value=1.00,
                max_value=9.99,
                step=0.10,
                format="%.2f",
                key=f"{_PREFIX}demo_left_mant",
            )
        with lc2:
            l_exp = st.number_input(
                "Степінь 10ⁿ (лівий)",
                min_value=-4,
                max_value=0,
                step=1,
                format="%d",
                key=f"{_PREFIX}demo_left_exp",
            )
        l_conc = float(l_mant) * (10.0 ** int(l_exp))
        st.caption(f"[{HALF_CELLS[left_id].ion_formula}] = **{format_scientific_ua(l_conc)} моль/л**")

        st.divider()
        st.markdown("**Правий напівелемент**")
        right_id = st.selectbox(
            "Електродна пара (праворуч)",
            options=list(HALF_CELL_ORDER_LIST),
            format_func=fmt_hc,
            key=f"{_PREFIX}demo_right_id",
        )
        rc1, rc2 = st.columns(2)
        with rc1:
            r_mant = st.number_input(
                "Мантиса (правий)",
                min_value=1.00,
                max_value=9.99,
                step=0.10,
                format="%.2f",
                key=f"{_PREFIX}demo_right_mant",
            )
        with rc2:
            r_exp = st.number_input(
                "Степінь 10ⁿ (правий)",
                min_value=-4,
                max_value=0,
                step=1,
                format="%d",
                key=f"{_PREFIX}demo_right_exp",
            )
        r_conc = float(r_mant) * (10.0 ** int(r_exp))
        st.caption(f"[{HALF_CELLS[right_id].ion_formula}] = **{format_scientific_ua(r_conc)} моль/л**")

        st.divider()
        temp_c = float(
            st.number_input(
                "Температура t, °C",
                min_value=0.0,
                max_value=80.0,
                step=5.0,
                format="%.1f",
                key=f"{_PREFIX}demo_temp_c",
            )
        )

        st.divider()
        sidebar_csv_slot = st.container()

    result = simulate_galvanic_cell(left_id, l_conc, right_id, r_conc, temp_c=temp_c)

    csv_bytes = build_redox_csv_bytes(result)
    with sidebar_csv_slot:
        st.download_button(
            label="📥 Завантажити дані ЕРС (CSV)",
            data=csv_bytes,
            file_name=f"chembench_redox_{left_id}_{right_id}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{_PREFIX}export_csv",
        )

    html_doc = render_redox_html(result, mode="demo", show_chart=True)
    components.html(html_doc, height=616, scrolling=False)

    with st.expander("Методична довідка, рівняння Нернста та реакції", expanded=False):
        st.markdown(f"**Схема гальванічного елемента за IUPAC:** `{result.cell_notation_iupac}`")
        st.markdown(f"- {result.anode_half_eq_unicode}")
        st.markdown(f"- {result.cathode_half_eq_unicode}")
        st.markdown(f"- **Сумарне рівняння ОВР:** `{result.overall_eq_unicode}`")

        st.latex(
            r"E = E^\circ + \frac{R \cdot T}{z \cdot F} \cdot \ln\left(a_{\text{ок}}\right), \qquad "
            r"\mathcal{E} = E(\text{к}) - E(\text{а}), \qquad "
            r"\Delta G = -n \cdot F \cdot \mathcal{E}"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Потенціал анода E(а)", fmt_signed_v(result.e_anode_v, 3))
        m2.metric("Потенціал катода E(к)", fmt_signed_v(result.e_cathode_v, 3))
        m3.metric("ЕРС елемента ℰ", f"{fmt_ua(result.emf_v, 3)} В")
        m4.metric("Енергія Гіббса ΔG", f"{fmt_ua(result.delta_g_kj_mol, 1)} кДж/моль")

        if result.is_equilibrium:
            st.info("Потенціали обох електродів рівні — система перебуває в електрохімічній рівновазі (струм не тече).")
        elif result.is_concentration_cell:
            st.info(
                "Це **концентраційний гальванічний елемент**: електроди однакові, але різниця потенціалів "
                "виникає завдяки різній концентрації йонів у розчинах (рівняння Нернста)."
            )


def _init_task_state() -> None:
    defaults = {
        f"{_PREFIX}task_select": REDOX_TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_anode_choice": ANODE_SIDE_LABELS_UK["left"],
        f"{_PREFIX}task_emf_input": 0.0,
        f"{_PREFIX}task_show_chart": False,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_last_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_redox_attempt() -> None:
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_emf_input"] = 0.0
    st.session_state[f"{_PREFIX}task_show_chart"] = False
    st.session_state[f"{_PREFIX}task_show_calc"] = False


def _activate_random_redox_task() -> None:
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_redox_attempt()


def _resolve_redox_task(label: str) -> RedoxTask:
    if label == RANDOM_TASK_OPTION:
        rnd = st.session_state.get(f"{_PREFIX}task_random")
        if rnd is None:
            rnd = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd
        return rnd
    for t in REDOX_TASK_VARIANTS:
        if t.title_uk == label:
            return t
    return REDOX_TASK_VARIANTS[0]


def _check_redox_submission(task: RedoxTask) -> None:
    choice_lbl = st.session_state.get(f"{_PREFIX}task_anode_choice", ANODE_SIDE_LABELS_UK["left"])
    side = "left" if choice_lbl == ANODE_SIDE_LABELS_UK["left"] else "right"
    emf_val = float(st.session_state.get(f"{_PREFIX}task_emf_input", 0.0))
    ev = evaluate_redox_task(task, side, emf_val)
    st.session_state[f"{_PREFIX}task_evaluation"] = ev
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_chart"] = True


def _render_reference_table() -> None:
    with st.expander("📋 Довідкова таблиця стандартних потенціалів E° (25 °C)", expanded=False):
        rows = [
            {
                "Напівелемент": HALF_CELLS[cid].couple_unicode,
                "Назва (МОН/IUPAC)": HALF_CELLS[cid].name_uk,
                "Число e⁻ (z)": HALF_CELLS[cid].electrons_z,
                "E°, В": fmt_signed_v(HALF_CELLS[cid].e_std_v, 2),
            }
            for cid in HALF_CELL_ORDER_LIST
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_task_mode() -> None:
    _init_task_state()
    variant_labels = [t.title_uk for t in REDOX_TASK_VARIANTS] + [RANDOM_TASK_OPTION]

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування ОВР і елементів")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=variant_labels,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            "🎲 Випадковий зразок",
            on_click=_activate_random_redox_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        # Скидаємо стан спроби ДО ініціалізації st.toggle!
        task = _resolve_redox_task(selected_label)
        if st.session_state.get(f"{_PREFIX}task_last_id") != task.id:
            st.session_state[f"{_PREFIX}task_last_id"] = task.id
            _clear_redox_attempt()

        st.divider()
        show_chart = st.toggle(
            "👁️ Показати шкалу потенціалів (для розбору помилки)",
            key=f"{_PREFIX}task_show_chart",
        )

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: RedoxTaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")

    sim_result = simulate_galvanic_cell(
        task.left_id,
        task.left_conc_mol_l,
        task.right_id,
        task.right_conc_mol_l,
        temp_c=task.temp_c,
    )

    canvas_mode = "task_review" if checked else "task_blind"
    html_doc = render_redox_html(sim_result, mode=canvas_mode, show_chart=bool(show_chart))
    components.html(html_doc, height=616, scrolling=False)

    st.markdown(f"#### 📝 {task.title_uk} — {CATEGORY_LABELS_UK[task.category]}")
    st.info(task.prompt_uk)
    _render_reference_table()

    col_left, col_right = st.columns([1.15, 1.0], gap="large")
    with col_left:
        st.markdown("**Робоча формула та підстановка**")
        st.latex(task.formula_latex)
        st.latex(task.substitution_latex)
        show_calc = st.checkbox(
            "Показати проміжне обчислення за підстановкою",
            key=f"{_PREFIX}task_show_calc",
        )
        if show_calc:
            st.caption(
                f"Результат: **E(а) = {fmt_signed_v(sim_result.e_anode_v, 3)}, "
                f"E(к) = {fmt_signed_v(sim_result.e_cathode_v, 3)}, "
                f"ℰ = {fmt_ua(sim_result.emf_v, 3)} В**"
            )

    with col_right:
        st.radio(
            "Який електрод є анодом (окиснення)?",
            options=[ANODE_SIDE_LABELS_UK["left"], ANODE_SIDE_LABELS_UK["right"]],
            horizontal=True,
            key=f"{_PREFIX}task_anode_choice",
        )

        st.number_input(
            "Розрахована ЕРС елемента ℰ, В",
            min_value=-5.0,
            max_value=5.0,
            step=0.001,
            format="%.3f",
            key=f"{_PREFIX}task_emf_input",
        )

        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "✅ Замкнути коло та перевірити",
                type="primary",
                on_click=_check_redox_submission,
                args=(task,),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with b2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_clear_redox_attempt,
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

        m1, m2, m3 = st.columns(3)
        m1.metric("Очікувана ЕРС ℰ", f"{fmt_ua(evaluation.expected_emf_v, 3)} В")
        m2.metric("Ваша відповідь ℰ", f"{fmt_ua(evaluation.student_emf_v, 3)} В")
        m3.metric("Відхилення", f"{fmt_ua(evaluation.abs_error_v, 3)} В")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _render_criterion_card(evaluation.anode_criterion)
        with c2:
            _render_criterion_card(evaluation.emf_criterion)


def render() -> None:
    """Відображає вкладку «🔋 ОВР і елементи» (два режими)."""
    active_mode = st.radio(
        "Режим роботи (ОВР і елементи)",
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
