r"""Вкладка «⚖️ Рівновага» для платформи ChemBench.

Дотримується єдиного UI-стандарту ChemBench:
- усі вхідні налаштування, кнопки збурень і CSV розміщено у `st.sidebar`
  під заголовком «⚙️ Налаштування рівноваги»;
- числові параметри — через `st.number_input` (без `st.slider`);
- над полотном у головній області — лише перемикач режимів «🔬 Демонстрація | 📝 Задача».
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.equilibrium_engine import (
    EQUILIBRIUM_SYSTEMS,
    SYSTEM_ORDER_LIST,
    DisturbanceType,
    EquilibriumRelaxationResult,
    ShiftDirection,
    fmt_ua,
    simulate_disturbance,
)
from core.formatting import format_scientific_ua
from core.equilibrium_tasks import (
    EQUILIBRIUM_TASK_VARIANTS,
    SHIFT_LABELS_UK,
    EquilibriumCriterionResult,
    EquilibriumTask,
    EquilibriumTaskEvaluation,
    evaluate_equilibrium_task,
    generate_random_task,
)

_PREFIX = "equilibrium_"
_CANVAS_HTML_PATH = Path(__file__).resolve().parent / "equilibrium_canvas.html"
_DATA_SLOT_MARKER = "window.EQUILIBRIUM_DATA = window.EQUILIBRIUM_DATA || null;"

MODE_DEMO = "🔬 Демонстрація"
MODE_TASK = "📝 Задача"
RANDOM_TASK_OPTION = "🎲 Випадковий зразок"


def _fmt_latex_ua(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def build_equilibrium_canvas_payload(
    result: EquilibriumRelaxationResult,
    *,
    mode: str = "demo",
    show_chart: bool | None = None,
) -> dict:
    """Формує JSON-об'єкт window.EQUILIBRIUM_DATA для HTML5 Canvas."""
    resolved_show = (mode != "task_blind") if show_chart is None else bool(show_chart)
    sys = result.system
    return {
        "mode": mode,
        "show_chart": resolved_show,
        "system": {
            "id": sys.id,
            "name_uk": sys.name_uk,
            "equation_unicode": sys.equation_unicode,
            "phase": sys.phase,
            "delta_h_kj_mol": float(sys.delta_h_kj_mol),
            "delta_n": int(sys.delta_n),
            "species": [
                {
                    "key": sp.key,
                    "formula": sp.formula_unicode,
                    "color": sp.color_hex,
                    "coeff": sp.coeff,
                }
                for sp in sys.species
            ],
        },
        "disturbance": result.disturbance,
        "disturbance_label_uk": result.disturbance_label_uk,
        "disturbance_time_s": float(result.disturbance_time_s),
        "catalyst_active": bool(result.catalyst_active),
        "times": [round(float(t), 3) for t in result.times_s],
        "concentrations": {
            sp.key: [round(float(c), 6) for c in result.concentrations[sp.key]]
            for sp in sys.species
        },
        "volumes": [round(float(v), 3) for v in result.volumes_l],
        "temps": [round(float(t), 2) for t in result.temps_c],
        "q_values": [float(q) for q in result.q_values],
        "k_values": [float(k) for k in result.k_values],
        "v_forward": [round(float(v), 4) for v in result.v_forward],
        "v_reverse": [round(float(v), 4) for v in result.v_reverse],
    }


def render_equilibrium_html(
    result: EquilibriumRelaxationResult,
    *,
    mode: str = "demo",
    show_chart: bool | None = None,
) -> str:
    """Читає шаблон equilibrium_canvas.html та ін'єктує JSON."""
    template = _CANVAS_HTML_PATH.read_text(encoding="utf-8")
    if _DATA_SLOT_MARKER not in template:
        raise ValueError(
            f"У шаблоні {_CANVAS_HTML_PATH.name} відсутній маркер {_DATA_SLOT_MARKER!r}."
        )
    payload = build_equilibrium_canvas_payload(result, mode=mode, show_chart=show_chart)
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(
        _DATA_SLOT_MARKER,
        f"window.EQUILIBRIUM_DATA = {serialized};",
        1,
    )


def build_equilibrium_csv_bytes(result: EquilibriumRelaxationResult) -> bytes:
    """Експортує часову траєкторію рівноваги у CSV (UTF-8 з BOM)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    sp = result.system.species
    header = ["Час t, с", "Об'єм V, л", "Температура t, °C"] + [
        f"[{s.formula_unicode}], моль/л" for s in sp
    ] + ["Q", "K(T)"]
    writer.writerow(header)
    for i, t in enumerate(result.times_s):
        row = [f"{float(t):.2f}", f"{float(result.volumes_l[i]):.3f}", f"{float(result.temps_c[i]):.2f}"]
        row += [f"{float(result.concentrations[s.key][i]):.6f}" for s in sp]
        row += [f"{float(result.q_values[i]):.6g}", f"{float(result.k_values[i]):.6g}"]
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def _render_criterion_card(criterion: EquilibriumCriterionResult) -> None:
    text = f"**{criterion.title_uk} — {criterion.summary_uk}**\n\n{criterion.detail_uk}"
    if criterion.status == "excellent":
        st.success(text)
    elif criterion.status == "passed":
        st.info(text)
    elif criterion.status == "warning":
        st.warning(text)
    else:
        st.error(text)


def _set_disturbance(kind: DisturbanceType) -> None:
    st.session_state[f"{_PREFIX}demo_disturbance"] = kind


def _render_demo_mode() -> None:
    if f"{_PREFIX}demo_disturbance" not in st.session_state:
        st.session_state[f"{_PREFIX}demo_disturbance"] = "none"

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування рівноваги")
        system_id = st.selectbox(
            "Оборотна система",
            options=list(SYSTEM_ORDER_LIST),
            format_func=lambda sid: f"{EQUILIBRIUM_SYSTEMS[sid].equation_unicode} — {EQUILIBRIUM_SYSTEMS[sid].name_uk}",
            key=f"{_PREFIX}demo_system",
        )
        sys = EQUILIBRIUM_SYSTEMS[system_id]

        base_temp_c = st.number_input(
            "Базова температура t, °C",
            min_value=float(sys.temp_min_c),
            max_value=float(sys.temp_max_c),
            value=float(sys.default_temp_c),
            step=5.0,
            format="%.1f",
            key=f"{_PREFIX}demo_temp_{system_id}",
        )
        base_volume_l = st.number_input(
            "Базовий об'єм V, л",
            min_value=0.5,
            max_value=3.0,
            value=float(sys.default_volume_l),
            step=0.25,
            format="%.2f",
            key=f"{_PREFIX}demo_vol",
        )

        st.markdown("**Зовнішній вплив (Ле Шательє):**")
        d1, d2 = st.columns(2)
        with d1:
            st.button("+ Реагент", on_click=_set_disturbance, args=("add_reactant",), use_container_width=True, key=f"{_PREFIX}btn_add_r")
            st.button("↑ Тиск", on_click=_set_disturbance, args=("compress",), use_container_width=True, key=f"{_PREFIX}btn_comp")
            st.button("🔥 Нагріти", on_click=_set_disturbance, args=("heat",), use_container_width=True, key=f"{_PREFIX}btn_heat")
            st.button("⚡ Каталізатор", on_click=_set_disturbance, args=("catalyst",), use_container_width=True, key=f"{_PREFIX}btn_cat")
        with d2:
            st.button("+ Продукт", on_click=_set_disturbance, args=("add_product",), use_container_width=True, key=f"{_PREFIX}btn_add_p")
            st.button("↓ Тиск", on_click=_set_disturbance, args=("expand",), use_container_width=True, key=f"{_PREFIX}btn_exp")
            st.button("❄️ Охолодити", on_click=_set_disturbance, args=("cool",), use_container_width=True, key=f"{_PREFIX}btn_cool")
            st.button("↺ Скинути", on_click=_set_disturbance, args=("none",), use_container_width=True, key=f"{_PREFIX}btn_none")

        sidebar_csv_slot = st.empty()

    disturbance: DisturbanceType = st.session_state.get(f"{_PREFIX}demo_disturbance", "none")
    result = simulate_disturbance(
        system_id=system_id,
        base_temp_c=base_temp_c,
        base_volume_l=base_volume_l,
        disturbance=disturbance,
    )

    csv_bytes = build_equilibrium_csv_bytes(result)
    with sidebar_csv_slot:
        st.download_button(
            label="📥 Завантажити дані рівноваги (CSV)",
            data=csv_bytes,
            file_name=f"chembench_equilibrium_{system_id}_{disturbance}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{_PREFIX}export_csv",
        )

    html_doc = render_equilibrium_html(result, mode="demo", show_chart=True)
    components.html(html_doc, height=620, scrolling=False)

    with st.expander("Методична довідка та принцип Ле Шательє", expanded=False):
        st.markdown(f"**{sys.name_uk}:** `{sys.equation_unicode}` — {sys.description_uk}")
        st.latex(
            r"\ln\left(\frac{K(T)}{K_{298}}\right) = -\frac{\Delta H^\circ \cdot 10^3}{R} \cdot "
            r"\left(\frac{1}{T} - \frac{1}{298{,}15}\right)"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Константа K (початкова)", f"{format_scientific_ua(result.pre_state.k_c)} {sys.k_unit_uk}")
        m2.metric("Константа K (після впливу)", f"{format_scientific_ua(result.post_state.k_c)} {sys.k_unit_uk}")
        m3.metric("ΔH°", f"{fmt_ua(sys.delta_h_kj_mol, 1)} кДж/моль")
        m4.metric("Напрям зміщення", SHIFT_LABELS_UK[result.shift_direction])
        st.info(result.shift_explanation_uk)


def _init_task_state() -> None:
    defaults = {
        f"{_PREFIX}task_select": EQUILIBRIUM_TASK_VARIANTS[0].title_uk,
        f"{_PREFIX}task_random": None,
        f"{_PREFIX}task_checked": False,
        f"{_PREFIX}task_evaluation": None,
        f"{_PREFIX}task_shift": "right",
        f"{_PREFIX}task_value": 0.0,
        f"{_PREFIX}task_show_chart": False,
        f"{_PREFIX}task_show_calc": False,
        f"{_PREFIX}task_last_id": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_eq_attempt() -> None:
    st.session_state[f"{_PREFIX}task_checked"] = False
    st.session_state[f"{_PREFIX}task_evaluation"] = None
    st.session_state[f"{_PREFIX}task_value"] = 0.0
    st.session_state[f"{_PREFIX}task_show_chart"] = False
    st.session_state[f"{_PREFIX}task_show_calc"] = False


def _activate_random_eq_task() -> None:
    st.session_state[f"{_PREFIX}task_random"] = generate_random_task()
    st.session_state[f"{_PREFIX}task_select"] = RANDOM_TASK_OPTION
    _clear_eq_attempt()


def _resolve_eq_task(label: str) -> EquilibriumTask:
    if label == RANDOM_TASK_OPTION:
        rnd = st.session_state.get(f"{_PREFIX}task_random")
        if rnd is None:
            rnd = generate_random_task()
            st.session_state[f"{_PREFIX}task_random"] = rnd
        return rnd
    for v in EQUILIBRIUM_TASK_VARIANTS:
        if v.title_uk == label:
            return v
    return EQUILIBRIUM_TASK_VARIANTS[0]


def _check_eq_submission(task: EquilibriumTask) -> None:
    shift: ShiftDirection = st.session_state.get(f"{_PREFIX}task_shift", "right")
    val = float(st.session_state.get(f"{_PREFIX}task_value", 0.0))
    ev = evaluate_equilibrium_task(task, shift, val)
    st.session_state[f"{_PREFIX}task_evaluation"] = ev
    st.session_state[f"{_PREFIX}task_checked"] = True
    st.session_state[f"{_PREFIX}task_show_chart"] = True


def _render_task_mode() -> None:
    _init_task_state()
    task_options = [v.title_uk for v in EQUILIBRIUM_TASK_VARIANTS] + [RANDOM_TASK_OPTION]

    with st.sidebar:
        st.markdown("### ⚙️ Налаштування рівноваги")
        selected_label = st.selectbox(
            "Варіант задачі",
            options=task_options,
            key=f"{_PREFIX}task_select",
        )
        st.button(
            RANDOM_TASK_OPTION,
            on_click=_activate_random_eq_task,
            use_container_width=True,
            key=f"{_PREFIX}task_random_btn",
        )

        # Скидання попередньої спроби ДО створення віджета toggle.
        task = _resolve_eq_task(selected_label)
        if st.session_state.get(f"{_PREFIX}task_last_id") != task.id:
            if st.session_state.get(f"{_PREFIX}task_last_id") is not None:
                _clear_eq_attempt()
            st.session_state[f"{_PREFIX}task_last_id"] = task.id

        st.divider()
        show_chart = st.toggle(
            "👁️ Показати графік рівноваги",
            key=f"{_PREFIX}task_show_chart",
        )

    checked = bool(st.session_state.get(f"{_PREFIX}task_checked", False))
    evaluation: EquilibriumTaskEvaluation | None = st.session_state.get(f"{_PREFIX}task_evaluation")

    st.info(f"**{task.title_uk}.** {task.prompt_uk}")

    sim = simulate_disturbance(
        system_id=task.system_id,
        base_temp_c=task.base_temp_c,
        base_volume_l=task.base_volume_l,
        disturbance=task.disturbance,
    )
    canvas_mode = "task_review" if (checked and evaluation is not None) else "task_blind"
    html_doc = render_equilibrium_html(sim, mode=canvas_mode, show_chart=show_chart)
    components.html(html_doc, height=565, scrolling=False)

    col_p1, col_p2 = st.columns([1.05, 1.15], gap="large")
    with col_p1:
        st.markdown("**Частина 1. Прогноз за принципом Ле Шательє**")
        st.radio(
            "Куди зміститься рівновага?",
            options=list(SHIFT_LABELS_UK.keys()),
            format_func=lambda k: SHIFT_LABELS_UK[k],
            key=f"{_PREFIX}task_shift",
        )

    with col_p2:
        st.markdown(f"**Частина 2. Кількісний розрахунок ({task.target_symbol_uk})**")
        st.caption(task.quant_prompt_uk)
        st.latex(task.formula_latex)
        show_calc = st.checkbox(
            "Показати обчислення за підстановкою",
            key=f"{_PREFIX}task_show_calc",
        )
        if show_calc:
            exp_ltx = (
                f"{task.expected_value:.5f}".replace(".", "{,}")
                if abs(task.expected_value) < 0.05
                else _fmt_latex_ua(task.expected_value, 3)
            )
            st.latex(task.substitution_latex.replace(r"= \; ?", rf"= {exp_ltx}"))
        else:
            st.latex(task.substitution_latex)

        step_val = 0.0001 if abs(task.expected_value) < 0.1 else (0.01 if abs(task.expected_value) < 5 else 0.1)
        fmt_str = "%.4f" if abs(task.expected_value) < 0.1 else "%.3f"
        st.number_input(
            f"Ваша відповідь {task.target_symbol_uk}, {task.target_unit_uk}",
            min_value=0.0,
            max_value=1e7,
            step=step_val,
            format=fmt_str,
            key=f"{_PREFIX}task_value",
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "✅ Перевірити відповідь",
                type="primary",
                on_click=_check_eq_submission,
                args=(task,),
                use_container_width=True,
                key=f"{_PREFIX}task_check_btn",
            )
        with b2:
            st.button(
                "🔄 Спробувати ще раз",
                on_click=_clear_eq_attempt,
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

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _render_criterion_card(evaluation.shift_criterion)
        with c2:
            _render_criterion_card(evaluation.calculation_criterion)


def render() -> None:
    """Відображає вкладку «⚖️ Рівновага» (два режими)."""
    active_mode = st.radio(
        "Режим роботи (Рівновага)",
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
