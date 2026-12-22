"""Unit- та інтеграційні тести для модуля «⚖️ Рівновага» (ChemBench)."""

from __future__ import annotations

import ast
import json
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core.equilibrium_engine import (
    EQUILIBRIUM_SYSTEMS,
    SYSTEM_ORDER_LIST,
    celsius_to_kelvin,
    reaction_quotient,
    simulate_disturbance,
    solve_equilibrium,
    vant_hoff_k,
)
from core.equilibrium_tasks import (
    EQUILIBRIUM_TASK_VARIANTS,
    evaluate_equilibrium_task,
    generate_random_task,
    get_equilibrium_task_by_id,
)
from modules.equilibrium.tab_equilibrium import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    build_equilibrium_csv_bytes,
    render_equilibrium_html,
)
from modules.registry import get_registered_modules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EQ_CANVAS_HTML = PROJECT_ROOT / "modules" / "equilibrium" / "equilibrium_canvas.html"


def test_vant_hoff_and_equilibrium_q_equals_k() -> None:
    """Рівняння Вант-Гоффа і точне виконання Q = K_c для всіх 3 систем."""
    for sys_id in SYSTEM_ORDER_LIST:
        sys = EQUILIBRIUM_SYSTEMS[sys_id]
        t_std = celsius_to_kelvin(25.0)
        assert vant_hoff_k(sys.k_c_298, sys.delta_h_kj_mol, t_std) == pytest.approx(sys.k_c_298, rel=1e-9)

        t_hot = celsius_to_kelvin(sys.default_temp_c + 40.0)
        k_hot = vant_hoff_k(sys.k_c_298, sys.delta_h_kj_mol, t_hot)
        k_base = vant_hoff_k(sys.k_c_298, sys.delta_h_kj_mol, celsius_to_kelvin(sys.default_temp_c))
        if sys.delta_h_kj_mol > 0:
            assert k_hot > k_base
        else:
            assert k_hot < k_base

        st = solve_equilibrium(sys, sys.initial_moles, sys.default_volume_l, celsius_to_kelvin(sys.default_temp_c))
        assert reaction_quotient(sys, st.concentrations) == pytest.approx(st.k_c, rel=1e-6)


def test_le_chatelier_signs_and_catalyst_invariance() -> None:
    """Правильний знак зміщення за Ле Шательє та незмінність рівноваги при каталізаторі."""
    # N₂O₄ ⇌ 2NO₂ (ΔH° > 0, Δn = +1)
    assert simulate_disturbance("n2o4_no2", 25.0, 1.0, "heat").shift_direction == "right"
    assert simulate_disturbance("n2o4_no2", 50.0, 1.0, "cool").shift_direction == "left"
    assert simulate_disturbance("n2o4_no2", 25.0, 1.0, "compress").shift_direction == "left"
    assert simulate_disturbance("n2o4_no2", 25.0, 1.0, "expand").shift_direction == "right"
    assert simulate_disturbance("n2o4_no2", 25.0, 1.0, "add_reactant").shift_direction == "right"
    assert simulate_disturbance("n2o4_no2", 25.0, 1.0, "add_product").shift_direction == "left"

    # Fe³⁺ + SCN⁻ ⇌ [Fe(SCN)]²⁺ (ΔH° < 0)
    assert simulate_disturbance("fe_scn", 25.0, 1.0, "add_reactant").shift_direction == "right"
    assert simulate_disturbance("fe_scn", 25.0, 1.0, "heat").shift_direction == "left"
    assert simulate_disturbance("fe_scn", 25.0, 1.0, "expand").shift_direction == "left"

    # N₂ + 3H₂ ⇌ 2NH₃ (ΔH° < 0, Δn = -2)
    assert simulate_disturbance("haber_nh3", 400.0, 1.0, "compress").shift_direction == "right"
    assert simulate_disturbance("haber_nh3", 400.0, 1.0, "heat").shift_direction == "left"
    assert simulate_disturbance("haber_nh3", 400.0, 1.0, "cool").shift_direction == "right"

    # Каталізатор НЕ зміщує рівновагу і не змінює K(T).
    for sys_id in SYSTEM_ORDER_LIST:
        sys = EQUILIBRIUM_SYSTEMS[sys_id]
        cat_res = simulate_disturbance(sys_id, sys.default_temp_c, 1.0, "catalyst")
        assert cat_res.shift_direction == "none"
        assert cat_res.pre_state.k_c == pytest.approx(cat_res.post_state.k_c, rel=1e-12)
        assert np.allclose(cat_res.v_forward, cat_res.v_reverse, rtol=1e-12)
        for sp in sys.species:
            assert cat_res.pre_state.concentrations[sp.key] == pytest.approx(
                cat_res.post_state.concentrations[sp.key], rel=1e-12
            )


def test_mass_balance_across_all_relaxation_steps() -> None:
    """Збереження матеріального (атомного) балансу на всій траєкторії релаксації."""
    # N₂O₄ ⇌ 2NO₂: 2·n(N₂O₄) + n(NO₂) = const після t >= 5 с
    res_n = simulate_disturbance("n2o4_no2", 25.0, 1.0, "heat")
    mask = res_n.times_s >= res_n.disturbance_time_s
    n_atoms = (2 * res_n.concentrations["N2O4"][mask] + res_n.concentrations["NO2"][mask]) * res_n.volumes_l[mask]
    assert np.allclose(n_atoms, n_atoms[0], atol=1e-9)

    # Fe³⁺ + SCN⁻ ⇌ [Fe(SCN)]²⁺: n(Fe³⁺) + n([Fe(SCN)]²⁺) = const
    res_fe = simulate_disturbance("fe_scn", 25.0, 1.0, "expand")
    mask = res_fe.times_s >= res_fe.disturbance_time_s
    fe_tot = (res_fe.concentrations["Fe3+"][mask] + res_fe.concentrations["FeSCN2+"][mask]) * res_fe.volumes_l[mask]
    assert np.allclose(fe_tot, fe_tot[0], atol=1e-9)

    # N₂ + 3H₂ ⇌ 2NH₃: 2·n(N₂) + n(NH₃) = const
    res_h = simulate_disturbance("haber_nh3", 400.0, 1.0, "compress")
    mask = res_h.times_s >= res_h.disturbance_time_s
    n_tot = (2 * res_h.concentrations["N2"][mask] + res_h.concentrations["NH3"][mask]) * res_h.volumes_l[mask]
    assert np.allclose(n_tot, n_tot[0], atol=1e-9)


def test_all_12_equilibrium_variants_and_evaluation() -> None:
    """Усі 12 варіантів (по 4 на систему), випадковий зразок та оцінювання."""
    assert len(EQUILIBRIUM_TASK_VARIANTS) == 12
    assert len({t.id for t in EQUILIBRIUM_TASK_VARIANTS}) == 12
    counts = {s: 0 for s in SYSTEM_ORDER_LIST}
    for task in EQUILIBRIUM_TASK_VARIANTS:
        counts[task.system_id] += 1
        assert task.expected_value > 0.0
    assert counts == {"n2o4_no2": 4, "fe_scn": 4, "haber_nh3": 4}
    assert get_equilibrium_task_by_id("E04").expected_shift == "none"  # каталізатор-пастка
    assert get_equilibrium_task_by_id("E11").expected_shift == "none"  # каталізатор-пастка

    with pytest.raises(KeyError):
        get_equilibrium_task_by_id("E99")

    t1 = get_equilibrium_task_by_id("E01")
    ev_ok = evaluate_equilibrium_task(t1, t1.expected_shift, t1.expected_value)
    assert ev_ok.overall_passed is True
    assert ev_ok.overall_status == "excellent"

    ev_bad_shift = evaluate_equilibrium_task(t1, "left", t1.expected_value)
    assert ev_bad_shift.overall_passed is False
    assert ev_bad_shift.shift_criterion.status == "error"
    assert ev_bad_shift.calculation_criterion.status == "excellent"

    rng = random.Random(55)
    for _ in range(40):
        rnd = generate_random_task(rng=rng)
        assert rnd.id.startswith("ERND-")
        assert rnd.expected_value > 0.0


def test_core_no_streamlit_ui_standards_and_canvas_js() -> None:
    """core/ без streamlit, UI без st.slider / \\cdotp / 'аміак', Canvas 100% офлайн + node --check."""
    for fname in ("equilibrium_engine.py", "equilibrium_tasks.py"):
        path = PROJECT_ROOT / "core" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), fname

    ui_text = (PROJECT_ROOT / "modules" / "equilibrium" / "tab_equilibrium.py").read_text(encoding="utf-8")
    assert "st.slider(" not in ui_text
    assert r"\cdotp" not in ui_text
    assert "аміак" not in ui_text.lower()

    raw = EQ_CANVAS_HTML.read_text(encoding="utf-8")
    assert "http://" not in raw.lower()
    assert "https://" not in raw.lower()
    assert "//cdn" not in raw.lower()
    assert "аміак" not in raw.lower()
    assert "requestAnimationFrame" in raw
    assert "devicePixelRatio" in raw

    res = simulate_disturbance("n2o4_no2", 25.0, 1.0, "heat")
    csv_bytes = build_equilibrium_csv_bytes(res)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    assert "Час t, с" in csv_bytes.decode("utf-8-sig")

    node = shutil.which("node")
    checked = False
    for mode, show in (("demo", True), ("task_blind", False), ("task_review", True)):
        html = render_equilibrium_html(res, mode=mode, show_chart=show)
        m = re.search(r"window\.EQUILIBRIUM_DATA = (\{.*?\});", html, flags=re.DOTALL)
        assert m is not None
        payload = json.loads(m.group(1))
        assert payload["mode"] == mode
        assert payload["show_chart"] is show
        if node and not checked:
            scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
            for code in scripts:
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
                    tmp.write(code)
                    tmp_path = Path(tmp.name)
                try:
                    proc = subprocess.run([node, "--check", str(tmp_path)], capture_output=True, text=True, check=False)
                    assert proc.returncode == 0, proc.stderr
                finally:
                    tmp_path.unlink(missing_ok=True)
            checked = True


def test_registry_and_streamlit_apptest_equilibrium_full_flow() -> None:
    """equilibrium зареєстровано з order=3; ізоляція сайдбару та повний потік AppTest."""
    mods = {m.id: m for m in get_registered_modules()}
    assert mods["equilibrium"].order == 3
    assert mods["equilibrium"].icon == "⚖️"
    assert mods["equilibrium"].title == "Рівновага"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    at.button(key="nav_tab_equilibrium").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "equilibrium"

    # Ізоляція сайдбару.
    assert len(at.sidebar.slider) == 0
    sb_keys = [el.key for el in at.sidebar.selectbox] + [el.key for el in at.sidebar.number_input]
    assert "equilibrium_demo_system" in sb_keys
    assert not any(k and (k.startswith("titration_") or k.startswith("gas_laws_") or k.startswith("kinetics_")) for k in sb_keys)

    # Перевірка систем і збурень.
    for sys_id in SYSTEM_ORDER_LIST:
        at.sidebar.selectbox(key="equilibrium_demo_system").set_value(sys_id)
        at.run()
        assert not at.exception
    at.sidebar.button(key="equilibrium_btn_heat").click()
    at.run()
    assert not at.exception
    assert at.session_state["equilibrium_demo_disturbance"] == "heat"

    # Режим «Задача».
    at.radio(key="equilibrium_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception
    assert at.sidebar.toggle(key="equilibrium_task_show_chart").value is False

    t1 = get_equilibrium_task_by_id("E01")
    at.radio(key="equilibrium_task_shift").set_value(t1.expected_shift)
    at.number_input(key="equilibrium_task_value").set_value(round(t1.expected_value, 4))
    at.run()
    at.button(key="equilibrium_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["equilibrium_task_checked"] is True
    assert at.session_state["equilibrium_task_evaluation"].overall_passed is True
    assert at.sidebar.toggle(key="equilibrium_task_show_chart").value is True

    # Повтор і випадковий зразок.
    at.button(key="equilibrium_task_retry_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["equilibrium_task_checked"] is False
    assert at.sidebar.toggle(key="equilibrium_task_show_chart").value is False

    at.sidebar.button(key="equilibrium_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["equilibrium_task_select"] == RANDOM_TASK_OPTION
    assert at.session_state["equilibrium_task_random"] is not None
