"""Вкладка «🎈 Газові закони» для платформи ChemBench.

Реалізує двомодовий стандарт ChemBench:
- «🔬 Демонстрація» — вільний вибір процесу, n та параметрів стану + методична довідка + CSV;
- «📝 Задача» — 12 варіантів + випадковий зразок, вибір закону, підстановка у формулу,
  діагностика помилки °C / К, перемикач графіка та анімація переходу (1 → 2).

Усі вхідні налаштування активної теми та експорт CSV розміщено у лівій панелі
(`st.sidebar`) відповідно до єдиного UI-стандарту ChemBench.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.gas_laws_engine import (
    KELVIN_OFFSET,
    PROCESS_CATALOG,
    PROCESS_ORDER,
    R_KPA_L,
    GasProcessResult,
    GasState,
    ProcessType,
    fmt_ua,
    simulate_gas_process,
)
from core.gas_laws_tasks import (
    GAS_TASK_VARIANTS,
    GasCriterionResult,
    GasTask,
    GasTaskEvaluation,
    evaluate_gas_task,
    generate_random_task,
)

_PREFIX = "gas_laws_"
_CANVAS_HTML_PATH = Path(__file__).resolve().parent / "gas_canvas.html"
_DATA_SLOT_MARKER = "window.GAS_LAWS_DATA = window.GAS_LAWS_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"


def _fmt_latex_ua(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def _unit_latex(unit: str) -> str:
    """Повертає безпечне LaTeX-позначення одиниці вимірювання."""
    if unit == "°C":
        return r"^\circ\text{C}"
    return rf"\text{{{unit}}}"


def _state_to_dict(state: GasState) -> dict[str, float]:
    return {
        "pressure_kpa": round(float(state.pressure_kpa), 3),
        "volume_l": round(float(state.volume_l), 3),
        "temp_k": round(float(state.temp_k), 3),
        "temp_c": round(float(state.temp_c), 3),
        "rel_molecular_speed": round(float(state.rel_molecular_speed), 4),
    }


def build_gas_canvas_payload(
    *,
    mode: str = "demo",
    show_chart: bool | None = None,
    process_result: GasProcessResult | None = None,
    task: GasTask | None = None,
    student_answer: float | None = None,
) -> dict:
    """Формує JSON-об'єкт window.GAS_LAWS_DATA для HTML5 Canvas."""
    resolved_show_chart = (mode != "task_blind") if show_chart is None else bool(show_chart)

    if task is not None:
        info = PROCESS_CATALOG[task.process_type]
        if task.process_type == "isothermal":
            v_lo = max(3.0, min(task.state1.volume_l, task.state2.volume_l) * 0.65)
            v_hi = max(48.0, max(task.state1.volume_l, task.state2.volume_l) * 1.15)
            res = simulate_gas_process(
                "isothermal",
                task.n_mol,
                volume_l=task.state1.volume_l,
                temp_k=task.state1.temp_k,
                x_range=(v_lo, v_hi),
            )
            y_max = max(res.y_max, task.state1.pressure_kpa * 1.15, task.state2.pressure_kpa * 1.15)
        elif task.process_type == "isobaric":
            t_hi = max(540.0, max(task.state1.temp_k, task.state2.temp_k) * 1.18)
            res = simulate_gas_process(
                "isobaric",
                task.n_mol,
                pressure_kpa=task.state1.pressure_kpa,
                temp_k=task.state1.temp_k,
                x_range=(100.0, t_hi),
            )
            y_max = max(res.y_max, task.state1.volume_l * 1.18, task.state2.volume_l * 1.18, 45.0)
        else:
            t_hi = max(540.0, max(task.state1.temp_k, task.state2.temp_k) * 1.18)
            res = simulate_gas_process(
                "isochoric",
                task.n_mol,
                volume_l=task.state1.volume_l,
                temp_k=task.state1.temp_k,
                x_range=(100.0, t_hi),
            )
            y_max = max(res.y_max, task.state1.pressure_kpa * 1.18, task.state2.pressure_kpa * 1.18)

        return {
            "mode": mode,
            "show_chart": resolved_show_chart,
            "process": {
                "id": info.id,
                "title_uk": info.title_uk,
                "short_title_uk": info.short_title_uk,
                "law_name_uk": info.law_name_uk,
                "constant_param_uk": info.constant_param_uk,
                "formula_unicode": info.formula_unicode,
                "chart_type": info.chart_type,
                "x_label_uk": info.x_label_uk,
                "y_label_uk": info.y_label_uk,
                "x_unit_uk": info.x_unit_uk,
                "y_unit_uk": info.y_unit_uk,
            },
            "n_mol": round(float(task.n_mol), 4),
            "state1": _state_to_dict(task.state1),
            "state2": _state_to_dict(task.state2),
            "target_param": task.target_param,
            "target_symbol_uk": task.target_symbol_uk,
            "target_unit_uk": task.target_unit_uk,
            "student_answer": round(float(student_answer), 3) if student_answer is not None else None,
            "curve": {
                "x": [round(float(v), 3) for v in res.x_values],
                "y": [round(float(v), 3) for v in res.y_values],
                "x_min": round(float(res.x_min), 3),
                "x_max": round(float(res.x_max), 3),
                "y_min": round(float(res.y_min), 3),
                "y_max": round(float(y_max), 3),
            },
        }

    if process_result is None:
        raise ValueError("Передайте process_result або task для побудови payload Canvas.")
    info = process_result.process
    return {
        "mode": "demo",
        "show_chart": True,
        "process": {
            "id": info.id,
            "title_uk": info.title_uk,
            "short_title_uk": info.short_title_uk,
            "law_name_uk": info.law_name_uk,
            "constant_param_uk": info.constant_param_uk,
            "formula_unicode": info.formula_unicode,
            "chart_type": info.chart_type,
            "x_label_uk": info.x_label_uk,
            "y_label_uk": info.y_label_uk,
            "x_unit_uk": info.x_unit_uk,
            "y_unit_uk": info.y_unit_uk,
        },
        "n_mol": round(float(process_result.current_state.n_mol), 4),
        "state1": _state_to_dict(process_result.current_state),
        "state2": None,
        "target_param": None,
        "target_symbol_uk": None,
        "target_unit_uk": None,
        "student_answer": None,
        "curve": {
            "x": [round(float(v), 3) for v in process_result.x_values],
            "y": [round(float(v), 3) for v in process_result.y_values],
            "x_min": round(float(process_result.x_min), 3),
            "x_max": round(float(process_result.x_max), 3),
            "y_min": round(float(process_result.y_min), 3),
            "y_max": round(float(process_result.y_max), 3),
        },
    }


def render_gas_html(
    *,
    mode: str = "demo",
    show_chart: bool | None = None,
    process_result: GasProcessResult | None = None,
    task: GasTask | None = None,
    student_answer: float | None = None,
) -> str:
    """Читає шаблон modules/gas_laws/gas_canvas.html та ін'єктує JSON."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    if _DATA_SLOT_MARKER not in template:
        raise ValueError(
            f"У шаблоні {_CANVAS_HTML_PATH.name} відсутній маркер {_DATA_SLOT_MARKER!r}."
        )
    payload = build_gas_canvas_payload(
        mode=mode,
        show_chart=show_chart,
        process_result=process_result,
        task=task,
        student_answer=student_answer,
    )
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(
        _DATA_SLOT_MARKER,
        f"window.GAS_LAWS_DATA = {serialized};",
        1,
    )


def build_gas_csv_bytes(result: GasProcessResult) -> bytes:
    """Експортує ізолінію газового процесу у CSV (UTF-8 з BOM для Excel)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "Тиск P, кПа",
            "Об'єм V, л",
            "Температура t, °C",
            "Абсолютна температура T, К",
            "Відносна швидкість молекул",
        ]
    )
    for p, v, tc, tk, spd in zip(
        result.pressures_kpa,
        result.volumes_l,
        result.temps_c,
        result.temps_k,
        result.rel_speeds,
    ):
        writer.writerow(
            [
                f"{float(p):.3f}",
                f"{float(v):.3f}",
                f"{float(tc):.2f}",
                f"{float(tk):.2f}",
                f"{float(spd):.4f}",
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")


def _render_criterion_card(criterion: GasCriterionResult) -> None:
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
        st.markdown("### ⚙️ Налаштування газових законів")

        process_type: ProcessType = st.selectbox(
            "Тип процесу",
            options=list(PROCESS_ORDER),
            format_func=lambda pid: f"{PROCESS_CATALOG[pid].title_uk} — {PROCESS_CATALOG[pid].law_name_uk}",
            key=f"{_PREFIX}demo_process",
        )
        n_mol = st.number_input(
            "Кількість речовини n, моль",
            min_value=0.1,
            max_value=2.0,
            value=1.0,
            step=0.1,
            format="%.1f",
            key=f"{_PREFIX}demo_n_mol",
        )

        if process_type == "isothermal":
            temp_c = st.number_input(
                "Температура t, °C (T = const)",
                min_value=-50.0,
                max_value=250.0,
                value=25.0,
                step=5.0,
                format="%.1f",
                key=f"{_PREFIX}demo_iso_t_c",
            )
            volume_l = st.number_input(
                "Об'єм V, л",
                min_value=5.0,
                max_value=50.0,
                value=24.0,
                step=1.0,
                format="%.1f",
                key=f"{_PREFIX}demo_iso_v_l",
            )
            result = simulate_gas_process("isothermal", n_mol, volume_l=volume_l, temp_c=temp_c)
        elif process_type == "isobaric":
            pressure_kpa = st.number_input(
                "Тиск P, кПа (P = const)",
                min_value=50.0,
                max_value=300.0,
                value=100.0,
                step=5.0,
                format="%.1f",
                key=f"{_PREFIX}demo_bar_p_kpa",
            )
            temp_c = st.number_input(
                "Температура t, °C",
                min_value=-50.0,
                max_value=250.0,
                value=25.0,
                step=5.0,
                format="%.1f",
                key=f"{_PREFIX}demo_bar_t_c",
            )
            result = simulate_gas_process("isobaric", n_mol, pressure_kpa=pressure_kpa, temp_c=temp_c)
        else:
            volume_l = st.number_input(
                "Об'єм V, л (V = const)",
                min_value=5.0,
                max_value=50.0,
                value=20.0,
                step=1.0,
                format="%.1f",
                key=f"{_PREFIX}demo_chor_v_l",
            )
            temp_c = st.number_input(
                "Температура t, °C",
                min_value=-50.0,
                max_value=250.0,
                value=25.0,
                step=5.0,
                format="%.1f",
                key=f"{_PREFIX}demo_chor_t_c",
            )
            result = simulate_gas_process("isochoric", n_mol, volume_l=volume_l, temp_c=temp_c)

        sidebar_download_slot = st.empty()

    info = result.process
    csv_bytes = build_gas_csv_bytes(result)
    with sidebar_download_slot:
        st.download_button(
            label="📥 Завантажити дані процесу (CSV)",
            data=csv_bytes,
            file_name=f"chembench_gas_{info.id}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{_PREFIX}export_csv",
        )

    html_doc = render_gas_html(mode="demo", show_chart=True, process_result=result)
    components.html(html_doc, height=620, scrolling=False)

    s = result.current_state
    with st.expander("Методична довідка та формули", expanded=False):
        st.markdown(f"**{info.law_name_uk}** ({info.title_uk}): {info.description_uk}")
        st.latex(
            rf"P \cdot V = n \cdot R \cdot T, \quad "
            rf"R = {_fmt_latex_ua(R_KPA_L, 5)}\ \frac{{\text{{кПа}} \cdot \text{{л}}}}{{\text{{моль}} \cdot \text{{К}}}}, \quad "
            rf"T(\text{{К}}) = t(^\circ\text{{C}}) + {_fmt_latex_ua(KELVIN_OFFSET, 2)}"
        )
        st.latex(info.formula_latex)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Тиск P", f"{fmt_ua(s.pressure_kpa, 1)} кПа")
        m2.metric("Об'єм V", f"{fmt_ua(s.volume_l, 2)} л")
        m3.metric("Температура", f"{fmt_ua(s.temp_c, 1)} °C ({fmt_ua(s.temp_k, 2)} К)")
        m4.metric("Відн. швидкість v ∝ √T", f"{fmt_ua(s.rel_molecular_speed, 2)}×")


def _init_task_state() -> None:
    defaults = {
        f"{_PREFIX}task_select": GAS_TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_answer": 0.0,
        f"{_PREFIX}task_selected_law": "isothermal",
        f"{_PREFIX}task_show_chart": False,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_last_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_gas_attempt() -> None:
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_answer"] = 0.0
    st.session_state[f"{_PREFIX}task_show_chart"] = False
    st.session_state[f"{_PREFIX}task_show_calc"] = False


def _activate_random_gas_task() -> None:
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_gas_attempt()


def _resolve_gas_task(label: str) -> GasTask:
    if label == RANDOM_TASK_OPTION:
        rnd = st.session_state.get(f"{_PREFIX}task_random")
        if rnd is None:
            rnd = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd
        return rnd
    for v in GAS_TASK_VARIANTS:
        if v.title_uk == label:
            return v
    return GAS_TASK_VARIANTS[0]


def _check_gas_submission(task: GasTask) -> None:
    selected_law: ProcessType = st.session_state.get(f"{_PREFIX}task_selected_law", "isothermal")
    student_ans = float(st.session_state.get(f"{_PREFIX}task_answer", 0.0))
    ev = evaluate_gas_task(task, selected_law, student_ans)
    st.session_state[f"{_PREFIX}task_evaluation"] = ev
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_chart"] = True


def _build_formula_and_substitution(task: GasTask, selected_process: ProcessType) -> tuple[str, str]:
    """Повертає (загальна формула LaTeX, підстановка LaTeX зі знаком = ?)."""
    s1, s2 = task.state1, task.state2
    p1, v1, t1 = _fmt_latex_ua(s1.pressure_kpa, 1), _fmt_latex_ua(s1.volume_l, 1), _fmt_latex_ua(s1.temp_k, 2)
    p2, v2, t2 = _fmt_latex_ua(s2.pressure_kpa, 1), _fmt_latex_ua(s2.volume_l, 1), _fmt_latex_ua(s2.temp_k, 2)

    if selected_process != task.process_type:
        return (PROCESS_CATALOG[selected_process].formula_latex, "")

    if task.process_type == "isothermal":
        if task.target_param == "P2":
            return (
                r"P_2 = \frac{P_1 \cdot V_1}{V_2}",
                rf"P_2 = \frac{{{p1} \cdot {v1}}}{{{v2}}} = \; ?",
            )
        return (
            r"V_2 = \frac{P_1 \cdot V_1}{P_2}",
            rf"V_2 = \frac{{{p1} \cdot {v1}}}{{{p2}}} = \; ?",
        )

    if task.process_type == "isobaric":
        if task.target_param == "V2":
            return (
                r"V_2 = \frac{V_1 \cdot T_2}{T_1}",
                rf"V_2 = \frac{{{v1} \cdot {t2}}}{{{t1}}} = \; ?",
            )
        if task.target_param == "T2_K":
            return (
                r"T_2 = \frac{T_1 \cdot V_2}{V_1}",
                rf"T_2 = \frac{{{t1} \cdot {v2}}}{{{v1}}} = \; ?",
            )
        return (
            r"t_2 = \frac{T_1 \cdot V_2}{V_1} - 273{,}15",
            rf"t_2 = \frac{{{t1} \cdot {v2}}}{{{v1}}} - 273{{,}}15 = \; ?",
        )

    # isochoric
    if task.target_param == "P2":
        return (
            r"P_2 = \frac{P_1 \cdot T_2}{T_1}",
            rf"P_2 = \frac{{{p1} \cdot {t2}}}{{{t1}}} = \; ?",
        )
    if task.target_param == "T2_K":
        return (
            r"T_2 = \frac{T_1 \cdot P_2}{P_1}",
            rf"T_2 = \frac{{{t1} \cdot {p2}}}{{{p1}}} = \; ?",
        )
    return (
        r"t_2 = \frac{T_1 \cdot P_2}{P_1} - 273{,}15",
        rf"t_2 = \frac{{{t1} \cdot {p2}}}{{{p1}}} - 273{{,}}15 = \; ?",
    )


def _render_task_mode() -> None:
    _init_task_state()
    task_options = [v.title_uk for v in GAS_TASK_VARIANTS] + [RANDOM_TASK_OPTION]

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування газових законів")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=task_options,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            RANDOM_TASK_OPTION,
            on_click=_activate_random_gas_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        # Скидаємо попередню спробу при зміні варіанта ДО створення віджета toggle.
        task = _resolve_gas_task(selected_label)
        if st.session_state.get(f"{_PREFIX}task_last_id") != task.id:
            if st.session_state.get(f"{_PREFIX}task_last_id") is not None:
                _clear_gas_attempt()
            st.session_state[f"{_PREFIX}task_last_id"] = task.id

        st.divider()
        show_chart = st.toggle(
            "👁️ Показати графік процесу",
            key=f"{_PREFIX}task_show_chart",
        )

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: GasTaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")

    st.info(f"**{task.title_uk}.** {task.prompt_uk}")

    canvas_mode = "task_review" if (checked and evaluation is not None) else "task_blind"
    html_doc = render_gas_html(
        mode=canvas_mode,
        show_chart=show_chart,
        task=task,
        student_answer=evaluation.student_answer if evaluation is not None else None,
    )
    components.html(html_doc, height=585 if checked else 545, scrolling=False)

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        selected_law: ProcessType = st.selectbox(
            "Оберіть газовий закон / процес",
            options=list(PROCESS_ORDER),
            format_func=lambda pid: f"{PROCESS_CATALOG[pid].law_name_uk} ({PROCESS_CATALOG[pid].short_title_uk.lower()}, {PROCESS_CATALOG[pid].constant_param_uk})",
            key=f"{_PREFIX}task_selected_law",
        )
        gen_ltx, sub_ltx = _build_formula_and_substitution(task, selected_law)
        st.latex(gen_ltx)
        if sub_ltx:
            if task.temp_given_in_celsius and task.process_type != "isothermal":
                st.caption(
                    f"Підказка: не забудьте перевести температуру з °C у К "
                    f"(T₁ = {fmt_ua(task.state1.temp_c, 1)} + 273,15 = {fmt_ua(task.state1.temp_k, 2)} К"
                    + (
                        f", T₂ = {fmt_ua(task.state2.temp_c, 1)} + 273,15 = {fmt_ua(task.state2.temp_k, 2)} К"
                        if task.target_param in ("P2", "V2")
                        else ""
                    )
                    + ")."
                )
            show_calc = st.checkbox(
                "Показати обчислення за підстановкою",
                key=f"{_PREFIX}task_show_calc",
            )
            if show_calc:
                st.latex(
                    sub_ltx.replace(
                        r"= \; ?",
                        rf"= {_fmt_latex_ua(task.expected_answer, 2)}\ {_unit_latex(task.target_unit_uk)}",
                    )
                )
            else:
                st.latex(sub_ltx)
        else:
            st.caption("Оберіть відповідний газовий закон, щоб побачити робочу формулу з підстановкою.")

    with col_right:
        st.number_input(
            f"Ваша відповідь {task.target_symbol_uk}, {task.target_unit_uk}",
            min_value=-273.0,
            max_value=5000.0,
            step=0.1,
            format="%.2f",
            key=f"{_PREFIX}task_answer",
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "✅ Перевірити відповідь",
                type="primary",
                on_click=_check_gas_submission,
                args=(task,),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with b2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_clear_gas_attempt,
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
            f"{fmt_ua(evaluation.expected_answer, 2)} {task.target_unit_uk}",
        )
        m2.metric(
            f"Ваша відповідь ({task.target_symbol_uk})",
            f"{fmt_ua(evaluation.student_answer, 2)} {task.target_unit_uk}",
        )
        m3.metric("Відносна похибка", f"{fmt_ua(evaluation.rel_error_pct, 2)}%")

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            _render_criterion_card(evaluation.law_criterion)
        with c2:
            _render_criterion_card(evaluation.kelvin_criterion)
        with c3:
            _render_criterion_card(evaluation.calculation_criterion)


def render() -> None:
    """Відображає вкладку «🎈 Газові закони» (два режими)."""
    active_mode = st.radio(
        "Режим роботи (Газові закони)",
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
