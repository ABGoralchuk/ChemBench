r"""Вкладка «💎 Осадження» для платформи ChemBench.

Дотримується єдиного UI-стандарту ChemBench:
- усі налаштування активної теми та кнопка експорту CSV розміщено у `st.sidebar`
  під заголовком «⚙️ Налаштування осадження»;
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
from core.solubility_engine import (
    ELECTROLYTE_ORDER_LIST,
    ELECTROLYTES,
    CommonIonRole,
    SolubilityMixResult,
    fmt_ua,
    format_mass_ua,
    simulate_precipitation,
)
from core.solubility_tasks import (
    CATEGORY_LABELS_UK,
    SOLUBILITY_TASK_VARIANTS,
    SolubilityCriterionResult,
    SolubilityTask,
    SolubilityTaskEvaluation,
    evaluate_solubility_task,
    generate_random_task,
)

_PREFIX = "solubility_"
_CANVAS_HTML_PATH = Path(__file__).resolve().parent / "solubility_canvas.html"
_DATA_SLOT_MARKER = "window.SOLUBILITY_DATA = window.SOLUBILITY_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"

_PRED_YES = "Випаде осад"
_PRED_NO = "Осад не утвориться"


def _build_canvas_payload(
    result: SolubilityMixResult,
    mode: str,
    show_chart: bool,
) -> dict[str, object]:
    el = result.electrolyte
    return {
        "mode": mode,
        "show_chart": bool(show_chart),
        "electrolyte": {
            "id": el.id,
            "formula_unicode": el.formula_unicode,
            "name_uk": el.name_uk,
            "cation_formula": el.cation_formula,
            "anion_formula": el.anion_formula,
            "source1_formula": el.source1_formula,
            "source2_formula": el.source2_formula,
            "solution1_rgba": el.solution1_rgba,
            "solution2_rgba": el.solution2_rgba,
            "precipitate_hex": el.precipitate_hex,
            "precipitate_texture": el.precipitate_texture,
            "precipitate_desc_uk": el.precipitate_desc_uk,
            "net_ionic_eq_unicode": el.net_ionic_eq_unicode,
        },
        "v1_ml": round(float(result.v1_ml), 2),
        "c1_mol_l": float(result.c1_mol_l),
        "v2_ml": round(float(result.v2_ml), 2),
        "c2_mol_l": float(result.c2_mol_l),
        "v_total_ml": round(float(result.v_total_ml), 2),
        "c_cation_initial": float(result.c_cation_initial),
        "c_anion_initial": float(result.c_anion_initial),
        "c_cation_eq": float(result.c_cation_eq),
        "c_anion_eq": float(result.c_anion_eq),
        "ionic_product_q": float(result.ionic_product_q),
        "ksp": float(result.ksp),
        "will_precipitate": bool(result.will_precipitate),
        "status": result.status,
        "status_label_uk": result.status_label_uk,
        "precipitate_mass_mg": float(result.precipitate_mass_mg),
        "mass_formatted_uk": format_mass_ua(result.precipitate_mass_g),
        "q_formatted_uk": format_scientific_ua(result.ionic_product_q),
        "ksp_formatted_uk": format_scientific_ua(result.ksp),
    }


def render_solubility_html(
    result: SolubilityMixResult,
    mode: str = "demo",
    show_chart: bool = True,
) -> str:
    """Підставляє розрахункові дані в локальний офлайн-шаблон HTML5 Canvas."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    payload = _build_canvas_payload(result, mode=mode, show_chart=show_chart)
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(_DATA_SLOT_MARKER, f"window.SOLUBILITY_DATA = {payload_json};", 1)


def build_solubility_csv_bytes(result: SolubilityMixResult) -> bytes:
    """Формує CSV (UTF-8 з BOM, десяткова крапка у числових комірках)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    el = result.electrolyte
    writer.writerow(["Параметр", "Значення", "Одиниця"])
    writer.writerow(["Сполука", f"{el.formula_unicode} ({el.name_uk})", "—"])
    writer.writerow(["Молекулярне рівняння", el.molecular_eq_unicode, "—"])
    writer.writerow(["Скорочене йонне рівняння", el.net_ionic_eq_unicode, "—"])
    writer.writerow(["Об'єм розчину 1", f"{result.v1_ml:.2f}", "мл"])
    writer.writerow(["Концентрація розчину 1", f"{result.c1_mol_l:.6e}", "моль/л"])
    writer.writerow(["Об'єм розчину 2", f"{result.v2_ml:.2f}", "мл"])
    writer.writerow(["Концентрація розчину 2", f"{result.c2_mol_l:.6e}", "моль/л"])
    writer.writerow(["Загальний об'єм", f"{result.v_total_ml:.2f}", "мл"])
    writer.writerow(["Концентрація спільного йона", f"{result.common_ion_conc_mol_l:.6e}", "моль/л"])
    writer.writerow(["Початкова концентрація катіона", f"{result.c_cation_initial:.6e}", "моль/л"])
    writer.writerow(["Початкова концентрація аніона", f"{result.c_anion_initial:.6e}", "моль/л"])
    writer.writerow(["Рівноважна концентрація катіона", f"{result.c_cation_eq:.6e}", "моль/л"])
    writer.writerow(["Рівноважна концентрація аніона", f"{result.c_anion_eq:.6e}", "моль/л"])
    writer.writerow(["Добуток розчинності (ДР, 25 °C)", f"{result.ksp:.6e}", el.ksp_unit_uk])
    writer.writerow(["Йонний добуток Q", f"{result.ionic_product_q:.6e}", el.ksp_unit_uk])
    writer.writerow(["Молярна розчинність у чистій воді", f"{result.molar_solubility_pure_mol_l:.6e}", "моль/л"])
    writer.writerow(["Молярна розчинність (поточна)", f"{result.molar_solubility_active_mol_l:.6e}", "моль/л"])
    writer.writerow(["Кількість речовини осаду", f"{result.precipitate_moles:.6e}", "моль"])
    writer.writerow(["Маса осаду", f"{result.precipitate_mass_mg:.4f}", "мг"])
    writer.writerow(["Висновок", result.status_label_uk, "—"])
    return buf.getvalue().encode("utf-8-sig")


def _render_criterion_card(crit: SolubilityCriterionResult) -> None:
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


def _sync_default_concentrations() -> None:
    """Підставляє рекомендовані концентрації при зміні сполуки."""
    el_id = str(st.session_state.get(f"{_PREFIX}demo_el", "PbI2"))
    spec = ELECTROLYTES[el_id]
    st.session_state[f"{_PREFIX}demo_c1_mant"] = float(spec.default_c1_mant)
    st.session_state[f"{_PREFIX}demo_c1_exp"] = int(spec.default_c1_exp)
    st.session_state[f"{_PREFIX}demo_c2_mant"] = float(spec.default_c2_mant)
    st.session_state[f"{_PREFIX}demo_c2_exp"] = int(spec.default_c2_exp)


def _init_demo_state() -> None:
    defaults = {
        f"{_PREFIX}demo_el": "PbI2",
        f"{_PREFIX}demo_v1": 25.0,
        f"{_PREFIX}demo_c1_mant": float(ELECTROLYTES["PbI2"].default_c1_mant),
        f"{_PREFIX}demo_c1_exp": int(ELECTROLYTES["PbI2"].default_c1_exp),
        f"{_PREFIX}demo_v2": 25.0,
        f"{_PREFIX}demo_c2_mant": float(ELECTROLYTES["PbI2"].default_c2_mant),
        f"{_PREFIX}demo_c2_exp": int(ELECTROLYTES["PbI2"].default_c2_exp),
        f"{_PREFIX}demo_common_on": False,
        f"{_PREFIX}demo_common_role": "Аніон",
        f"{_PREFIX}demo_common_conc": 0.05,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_demo_mode() -> None:
    _init_demo_state()

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування осадження")

        el_id = st.selectbox(
            "Малорозчинна сполука",
            options=list(ELECTROLYTE_ORDER_LIST),
            format_func=lambda eid: (
                f"{ELECTROLYTES[eid].formula_unicode} — {ELECTROLYTES[eid].name_uk} "
                f"(ДР = {format_scientific_ua(ELECTROLYTES[eid].ksp_25c)})"
            ),
            on_change=_sync_default_concentrations,
            key=f"{_PREFIX}demo_el",
        )
        spec = ELECTROLYTES[el_id]

        st.markdown(f"**Розчин 1 (катіон): {spec.source1_formula}** ({spec.source1_name_uk})")
        v1_ml = st.number_input(
            "Об'єм V₁, мл",
            min_value=5.0,
            max_value=100.0,
            step=5.0,
            format="%.0f",
            key=f"{_PREFIX}demo_v1",
        )
        c1_col1, c1_col2 = st.columns(2)
        with c1_col1:
            c1_mant = st.number_input(
                "Мантиса (c₁)",
                min_value=1.00,
                max_value=9.99,
                step=0.10,
                format="%.2f",
                key=f"{_PREFIX}demo_c1_mant",
            )
        with c1_col2:
            c1_exp = st.number_input(
                "Степінь 10ⁿ (c₁)",
                min_value=-6,
                max_value=0,
                step=1,
                format="%d",
                key=f"{_PREFIX}demo_c1_exp",
            )
        c1_val = float(c1_mant) * (10.0 ** int(c1_exp))
        st.caption(f"c₁ = **{format_scientific_ua(c1_val)} моль/л**")

        st.markdown(f"**Розчин 2 (аніон): {spec.source2_formula}** ({spec.source2_name_uk})")
        v2_ml = st.number_input(
            "Об'єм V₂, мл",
            min_value=5.0,
            max_value=100.0,
            step=5.0,
            format="%.0f",
            key=f"{_PREFIX}demo_v2",
        )
        c2_col1, c2_col2 = st.columns(2)
        with c2_col1:
            c2_mant = st.number_input(
                "Мантиса (c₂)",
                min_value=1.00,
                max_value=9.99,
                step=0.10,
                format="%.2f",
                key=f"{_PREFIX}demo_c2_mant",
            )
        with c2_col2:
            c2_exp = st.number_input(
                "Степінь 10ⁿ (c₂)",
                min_value=-6,
                max_value=0,
                step=1,
                format="%d",
                key=f"{_PREFIX}demo_c2_exp",
            )
        c2_val = float(c2_mant) * (10.0 ** int(c2_exp))
        st.caption(f"c₂ = **{format_scientific_ua(c2_val)} моль/л**")

        st.divider()
        st.markdown("**Ефект спільного йона**")
        common_on = st.checkbox(
            "Додати спільний йон",
            key=f"{_PREFIX}demo_common_on",
        )
        common_role: CommonIonRole = "anion"
        common_conc = 0.0
        if common_on:
            role_label = st.radio(
                "Який йон додаємо:",
                options=[f"Аніон ({spec.anion_formula})", f"Катіон ({spec.cation_formula})"],
                horizontal=True,
                key=f"{_PREFIX}demo_common_role_pick",
            )
            common_role = "anion" if role_label.startswith("Аніон") else "cation"
            common_conc = float(
                st.number_input(
                    "Концентрація спільного йона, моль/л",
                    min_value=0.001,
                    max_value=2.0,
                    step=0.01,
                    format="%.3f",
                    key=f"{_PREFIX}demo_common_conc",
                )
            )

        st.divider()
        sidebar_csv_slot = st.container()

    result = simulate_precipitation(
        electrolyte_id=el_id,
        v1_ml=float(v1_ml),
        c1_mol_l=c1_val,
        v2_ml=float(v2_ml),
        c2_mol_l=c2_val,
        common_ion_conc_mol_l=common_conc,
        common_ion_role=common_role,
    )

    csv_bytes = build_solubility_csv_bytes(result)
    with sidebar_csv_slot:
        st.download_button(
            label="📥 Завантажити дані розрахунку (CSV)",
            data=csv_bytes,
            file_name=f"chembench_solubility_{el_id}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{_PREFIX}export_csv",
        )

    html_doc = render_solubility_html(result, mode="demo", show_chart=True)
    components.html(html_doc, height=616, scrolling=False)

    with st.expander("Методична довідка, рівняння та розрахунок", expanded=False):
        st.markdown(f"**Сполука:** {spec.formula_unicode} — {spec.name_uk} ({spec.precipitate_desc_uk}).")
        st.markdown(f"**Молекулярне рівняння:** `{spec.molecular_eq_unicode}`")
        st.markdown(f"**Скорочене йонне рівняння:** `{spec.net_ionic_eq_unicode}`")
        st.latex(spec.ksp_formula_latex + r", \qquad " + spec.solubility_formula_latex)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Добуток розчинності (ДР)", format_scientific_ua(result.ksp))
        m2.metric("Йонний добуток Q", format_scientific_ua(result.ionic_product_q))
        m3.metric("Молярна розчинність S", f"{format_scientific_ua(result.molar_solubility_active_mol_l)} моль/л")
        m4.metric("Маса осаду", format_mass_ua(result.precipitate_mass_g))

        if result.will_precipitate:
            st.warning(f"**Висновок:** {result.status_label_uk}.")
        else:
            st.success(f"**Висновок:** {result.status_label_uk}.")

        if result.common_ion_conc_mol_l > 0.0:
            s0_txt = format_scientific_ua(result.molar_solubility_pure_mol_l)
            sc_txt = format_scientific_ua(result.molar_solubility_common_mol_l)
            factor_txt = format_scientific_ua(result.solubility_reduction_factor)
            st.info(
                f"**Ефект спільного йона:** у чистій воді розчинність S₀ = {s0_txt} моль/л; "
                f"у присутності спільного йона ({format_scientific_ua(result.common_ion_conc_mol_l)} моль/л) "
                f"розчинність зменшилася у **{factor_txt} разів** до S = {sc_txt} моль/л."
            )


def _init_task_state() -> None:
    defaults = {
        f"{_PREFIX}task_select": SOLUBILITY_TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_pred": _PRED_NO,
        f"{_PREFIX}task_ans_mant": 1.0,
        f"{_PREFIX}task_ans_exp": -10,
        f"{_PREFIX}task_show_chart": False,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_last_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_sol_attempt() -> None:
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_ans_mant"] = 1.0
    st.session_state[f"{_PREFIX}task_ans_exp"] = -10
    st.session_state[f"{_PREFIX}task_show_chart"] = False
    st.session_state[f"{_PREFIX}task_show_calc"] = False


def _activate_random_sol_task() -> None:
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_sol_attempt()


def _resolve_sol_task(label: str) -> SolubilityTask:
    if label == RANDOM_TASK_OPTION:
        rnd = st.session_state.get(f"{_PREFIX}task_random")
        if rnd is None:
            rnd = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd
        return rnd
    for t in SOLUBILITY_TASK_VARIANTS:
        if t.title_uk == label:
            return t
    return SOLUBILITY_TASK_VARIANTS[0]


def _check_sol_submission(task: SolubilityTask) -> None:
    mant = float(st.session_state.get(f"{_PREFIX}task_ans_mant", 0.0))
    exp = int(st.session_state.get(f"{_PREFIX}task_ans_exp", 0))
    student_val = mant * (10.0 ** exp)
    pred: bool | None = None
    if task.category == "precipitation_check":
        pred = st.session_state.get(f"{_PREFIX}task_pred", _PRED_NO) == _PRED_YES
    ev = evaluate_solubility_task(task, student_val, predicted_precipitate=pred)
    st.session_state[f"{_PREFIX}task_evaluation"] = ev
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_chart"] = True


def _render_task_mode() -> None:
    _init_task_state()
    variant_labels = [t.title_uk for t in SOLUBILITY_TASK_VARIANTS] + [RANDOM_TASK_OPTION]

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування осадження")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=variant_labels,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            "🎲 Випадковий зразок",
            on_click=_activate_random_sol_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        # Важливо: скидаємо стан спроби ДО ініціалізації st.toggle!
        task = _resolve_sol_task(selected_label)
        if st.session_state.get(f"{_PREFIX}task_last_id") != task.id:
            st.session_state[f"{_PREFIX}task_last_id"] = task.id
            _clear_sol_attempt()

        st.divider()
        show_chart = st.toggle(
            "👁️ Показати діаграму Q і ДР (для розбору помилки)",
            key=f"{_PREFIX}task_show_chart",
        )

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: SolubilityTaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")

    sim_result = simulate_precipitation(
        electrolyte_id=task.electrolyte_id,
        v1_ml=task.sim_v1_ml,
        c1_mol_l=task.sim_c1_mol_l,
        v2_ml=task.sim_v2_ml,
        c2_mol_l=task.sim_c2_mol_l,
    )

    canvas_mode = "task_review" if checked else "task_blind"
    html_doc = render_solubility_html(sim_result, mode=canvas_mode, show_chart=bool(show_chart))
    components.html(html_doc, height=616, scrolling=False)

    st.markdown(f"#### 📝 {task.title_uk} — {CATEGORY_LABELS_UK[task.category]}")
    st.info(task.prompt_uk)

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
                f"Результат підстановки: **{task.target_symbol_uk} = "
                f"{format_scientific_ua(task.expected_value)} {task.target_unit_uk}**"
            )

    with col_right:
        if task.category == "precipitation_check":
            st.radio(
                "Прогноз утворення осаду:",
                options=[_PRED_YES, _PRED_NO],
                horizontal=True,
                key=f"{_PREFIX}task_pred",
            )

        st.markdown(f"**Введіть вашу відповідь ({task.target_symbol_uk}, {task.target_unit_uk}):**")
        in1, in2 = st.columns(2)
        with in1:
            ans_mant = st.number_input(
                "Мантиса",
                min_value=0.00,
                max_value=9.99,
                step=0.05,
                format="%.2f",
                key=f"{_PREFIX}task_ans_mant",
            )
        with in2:
            ans_exp = st.number_input(
                "Степінь 10ⁿ",
                min_value=-25,
                max_value=5,
                step=1,
                format="%d",
                key=f"{_PREFIX}task_ans_exp",
            )
        preview_val = float(ans_mant) * (10.0 ** int(ans_exp))
        st.caption(
            f"Попередній перегляд: **{task.target_symbol_uk} = "
            f"{format_scientific_ua(preview_val)} {task.target_unit_uk}**"
        )

        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "✅ Змішати та перевірити",
                type="primary",
                on_click=_check_sol_submission,
                args=(task,),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with b2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_clear_sol_attempt,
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
        m1.metric(
            f"Очікувано ({task.target_symbol_uk})",
            f"{format_scientific_ua(evaluation.expected_value)} {task.target_unit_uk}",
        )
        m2.metric(
            f"Ваша відповідь ({task.target_symbol_uk})",
            f"{format_scientific_ua(evaluation.student_value)} {task.target_unit_uk}",
        )
        m3.metric("Відносна похибка", f"{fmt_ua(evaluation.rel_error_pct, 2)}%")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _render_criterion_card(evaluation.primary_criterion)
        with c2:
            _render_criterion_card(evaluation.calculation_criterion)


def render() -> None:
    """Відображає вкладку «💎 Осадження» (два режими)."""
    active_mode = st.radio(
        "Режим роботи (Осадження)",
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
