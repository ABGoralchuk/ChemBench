"""Unit- та інтеграційні тести для модуля «⚡ Кінетика» (ChemBench)."""

from __future__ import annotations

import ast
import json
import math
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core.kinetics_engine import (
    R_J_MOL_K,
    REACTION_ORDER_LIST,
    REACTIONS,
    active_collision_fraction,
    arrhenius_ea_from_two_points,
    arrhenius_k,
    build_energy_profile,
    catalytic_rate_factor,
    celsius_to_kelvin,
    concentration_at_time,
    half_life,
    simulate_kinetics,
    temperature_rate_factor,
)
from core.kinetics_tasks import (
    KINETICS_TASK_VARIANTS,
    evaluate_kinetics_task,
    generate_random_task,
    get_kinetics_task_by_id,
)
from modules.kinetics.tab_kinetics import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    build_kinetics_csv_bytes,
    render_kinetics_html,
)
from modules.registry import get_registered_modules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KINETICS_CANVAS_HTML = PROJECT_ROOT / "modules" / "kinetics" / "kinetics_canvas.html"


def test_arrhenius_equation_and_rate_factors() -> None:
    """Точна узгодженість рівняння Арреніуса, визначення Ea та коефіцієнтів прискорення."""
    a_val = 5.0e10
    ea_kj = 75.0
    t1 = celsius_to_kelvin(25.0)
    t2 = celsius_to_kelvin(55.0)

    k1 = arrhenius_k(a_val, ea_kj, t1)
    k2 = arrhenius_k(a_val, ea_kj, t2)
    assert k2 > k1

    ea_recovered = arrhenius_ea_from_two_points(k1, t1, k2, t2)
    assert ea_recovered == pytest.approx(ea_kj, rel=1e-9)

    assert temperature_rate_factor(ea_kj, t1, t2) == pytest.approx(k2 / k1, rel=1e-9)

    k_cat = arrhenius_k(a_val, ea_kj - 26.0, t1)
    assert catalytic_rate_factor(26.0, t1) == pytest.approx(k_cat / k1, rel=1e-9)

    f1 = active_collision_fraction(ea_kj, t1)
    f2 = active_collision_fraction(ea_kj, t2)
    assert 0.0 < f1 < f2 < 1.0
    assert f1 == pytest.approx(math.exp(-(ea_kj * 1000.0) / (R_J_MOL_K * t1)), rel=1e-9)


def test_zero_first_second_order_kinetics_and_mass_balance() -> None:
    """Перевірка аналітичних кривих c(t), t₁/₂ та збереження маси для 0, 1 і 2 порядків."""
    c0 = 1.2
    k = 0.05

    # 0-й порядок
    t_half_0 = half_life(0, k, c0)
    assert t_half_0 == pytest.approx(c0 / (2 * k), rel=1e-9)
    assert concentration_at_time(0, c0, k, t_half_0) == pytest.approx(0.5 * c0, rel=1e-9)
    assert concentration_at_time(0, c0, k, 100.0) == 0.0

    # 1-й порядок
    t_half_1 = half_life(1, k, c0)
    assert t_half_1 == pytest.approx(math.log(2.0) / k, rel=1e-9)
    assert t_half_1 == pytest.approx(half_life(1, k, c0 * 3.0), rel=1e-9)  # не залежить від c₀
    assert concentration_at_time(1, c0, k, t_half_1) == pytest.approx(0.5 * c0, rel=1e-9)

    # 2-й порядок
    t_half_2 = half_life(2, k, c0)
    assert t_half_2 == pytest.approx(1.0 / (k * c0), rel=1e-9)
    assert concentration_at_time(2, c0, k, t_half_2) == pytest.approx(0.5 * c0, rel=1e-9)

    # Повна симуляція для всіх 4 реакцій
    for rxn_id in REACTION_ORDER_LIST:
        spec = REACTIONS[rxn_id]
        res = simulate_kinetics(rxn_id, 1.0, spec.default_temp_c, use_catalyst=False)
        assert np.allclose(res.reactant_conc + res.product_conc, 1.0, atol=1e-9)
        assert np.all(np.isfinite(res.reactant_conc))
        assert np.all(np.diff(res.reactant_conc) <= 1e-12)


def test_catalyst_lowers_ea_and_keeps_delta_h_invariant() -> None:
    """З каталізатором бар'єр Ea знижується, а ентальпія ΔH залишається СТРОГО незмінною."""
    for rxn_id in REACTION_ORDER_LIST:
        spec = REACTIONS[rxn_id]
        ep = build_energy_profile(spec.ea_uncat_kj_mol, spec.ea_cat_kj_mol, spec.delta_h_kj_mol)
        assert ep.energy_uncat_kj[0] == pytest.approx(ep.energy_cat_kj[0], abs=1e-9)
        assert ep.energy_uncat_kj[-1] == pytest.approx(ep.energy_cat_kj[-1], abs=1e-9)
        assert (ep.energy_uncat_kj[-1] - ep.energy_uncat_kj[0]) == pytest.approx(spec.delta_h_kj_mol, abs=1e-9)
        assert (ep.energy_cat_kj[-1] - ep.energy_cat_kj[0]) == pytest.approx(spec.delta_h_kj_mol, abs=1e-9)
        assert float(np.max(ep.energy_cat_kj)) < float(np.max(ep.energy_uncat_kj))
        assert float(np.max(ep.energy_uncat_kj)) - ep.e_reactants_kj == pytest.approx(spec.ea_uncat_kj_mol, abs=1e-9)
        assert float(np.max(ep.energy_cat_kj)) - ep.e_reactants_kj == pytest.approx(spec.ea_cat_kj_mol, abs=1e-9)


def test_validation_errors_kinetics_engine() -> None:
    """Некоректні вхідні дані викликають ValueError / KeyError."""
    with pytest.raises(KeyError):
        simulate_kinetics("unknown_rxn", 1.0, 25.0)
    with pytest.raises(ValueError):
        simulate_kinetics("h2o2_decomp", 0.0, 25.0)
    with pytest.raises(ValueError):
        arrhenius_ea_from_two_points(1.0, 300.0, 2.0, 300.0)
    with pytest.raises(ValueError):
        celsius_to_kelvin(-300.0)


def test_all_12_kinetics_variants_and_random_generator() -> None:
    """12 варіантів (по 4 кожного типу А, Б, В) та 60 випадкових зразків коректні."""
    assert len(KINETICS_TASK_VARIANTS) == 12
    assert len({t.id for t in KINETICS_TASK_VARIANTS}) == 12
    counts = {"order_rate": 0, "arrhenius_ea": 0, "speedup_factor": 0}
    for task in KINETICS_TASK_VARIANTS:
        counts[task.category] += 1
        assert task.expected_answer > 0.0
        assert math.isfinite(task.expected_answer)
        assert r"\cdotp" not in task.formula_latex
        assert r"\cdotp" not in task.substitution_latex
    assert counts == {"order_rate": 4, "arrhenius_ea": 4, "speedup_factor": 4}
    assert get_kinetics_task_by_id("K01").order == 1
    assert get_kinetics_task_by_id("K03").order == 2
    assert get_kinetics_task_by_id("K04").order == 0

    with pytest.raises(KeyError):
        get_kinetics_task_by_id("K99")

    rng = random.Random(77)
    seen: set[str] = set()
    for _ in range(60):
        rnd = generate_random_task(rng=rng)
        seen.add(rnd.category)
        assert rnd.id.startswith("KRND-")
        assert rnd.expected_answer > 0.0
        assert math.isfinite(rnd.expected_answer)
    assert seen == {"order_rate", "arrhenius_ea", "speedup_factor"}


def test_evaluate_kinetics_task_all_diagnostics() -> None:
    """Перевірка точності (≤2%, 2–5%), помилки методу та пасток кДж/Дж і °C/К."""
    t1 = get_kinetics_task_by_id("K01")
    ev_ok = evaluate_kinetics_task(t1, "order_rate", t1.expected_answer)
    assert ev_ok.overall_passed is True
    assert ev_ok.overall_status == "excellent"

    ev_pass = evaluate_kinetics_task(t1, "order_rate", t1.expected_answer * 1.035)
    assert ev_pass.overall_passed is True
    assert ev_pass.overall_status == "passed"

    ev_method = evaluate_kinetics_task(t1, "arrhenius_ea", t1.expected_answer)
    assert ev_method.overall_passed is False
    assert ev_method.method_criterion.status == "error"

    # Пастка Дж замість кДж у типі Б (K05).
    t5 = get_kinetics_task_by_id("K05")
    assert t5.kj_j_trap_answer is not None
    ev_kj = evaluate_kinetics_task(t5, "arrhenius_ea", t5.kj_j_trap_answer)
    assert ev_kj.overall_passed is False
    assert ev_kj.detected_unit_error is True
    assert "кДж" in ev_kj.units_criterion.detail_uk

    # Пастка °C замість К у типі Б (K05).
    assert t5.celsius_trap_answer is not None
    ev_c = evaluate_kinetics_task(t5, "arrhenius_ea", t5.celsius_trap_answer)
    assert ev_c.overall_passed is False
    assert ev_c.detected_celsius_error is True
    assert "°C" in ev_c.units_criterion.summary_uk

    # Пастка кДж замість Дж у типі В (K09 -> ≈ 1,0 замість ≈ 122).
    t9 = get_kinetics_task_by_id("K09")
    assert t9.kj_j_trap_answer is not None
    ev_c_kj = evaluate_kinetics_task(t9, "speedup_factor", t9.kj_j_trap_answer)
    assert ev_c_kj.overall_passed is False
    assert ev_c_kj.detected_unit_error is True


def test_core_kinetics_no_streamlit_and_ui_standards() -> None:
    """core/kinetics_*.py без streamlit; tab_kinetics.py без st.slider / \\cdotp / 'аміак'."""
    for fname in ("kinetics_engine.py", "kinetics_tasks.py"):
        path = PROJECT_ROOT / "core" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), fname

    ui_text = (PROJECT_ROOT / "modules" / "kinetics" / "tab_kinetics.py").read_text(encoding="utf-8")
    assert "st.slider(" not in ui_text
    assert r"\cdotp" not in ui_text
    assert "аміак" not in ui_text.lower()
    for match in re.finditer(r"\\text\{([^}]*)\}", ui_text):
        assert "·" not in match.group(1)


def test_kinetics_canvas_offline_js_and_csv() -> None:
    """kinetics_canvas.html 100% офлайн, проходить node --check; CSV має UTF-8 BOM."""
    raw = KINETICS_CANVAS_HTML.read_text(encoding="utf-8")
    assert "http://" not in raw.lower()
    assert "https://" not in raw.lower()
    assert "//cdn" not in raw.lower()
    assert "devicePixelRatio" in raw
    assert "requestAnimationFrame" in raw
    assert "window.KINETICS_DATA" in raw

    res = simulate_kinetics("h2o2_decomp", 1.0, 25.0, use_catalyst=True)
    csv_bytes = build_kinetics_csv_bytes(res)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "Час t, с" in csv_text
    assert len(csv_text.splitlines()) == 122

    node = shutil.which("node")
    checked_js = False
    for mode, show in (("demo", True), ("task_blind", False), ("task_blind", True), ("task_review", True)):
        html = render_kinetics_html(res, mode=mode, show_charts=show, storage_key="k::test")
        m = re.search(r"window\.KINETICS_DATA = (\{.*?\});", html, flags=re.DOTALL)
        assert m is not None
        payload = json.loads(m.group(1))
        assert payload["mode"] == mode
        assert payload["show_charts"] is show
        if node and not checked_js:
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
            checked_js = True


def test_registry_and_streamlit_apptest_kinetics_full_flow() -> None:
    """kinetics зареєстровано з order=2; ізоляція сайдбару та повний потік AppTest."""
    mods = {m.id: m for m in get_registered_modules()}
    assert mods["kinetics"].order == 2
    assert mods["kinetics"].icon == "⚡"
    assert mods["kinetics"].title == "Кінетика"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Перехід на вкладку «⚡ Кінетика».
    at.button(key="nav_tab_kinetics").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "kinetics"

    # Ізоляція сайдбару та відсутність st.slider.
    assert len(at.sidebar.slider) == 0
    sb_keys = [el.key for el in at.sidebar.selectbox] + [el.key for el in at.sidebar.number_input]
    assert "kinetics_demo_reaction" in sb_keys
    assert not any(k and (k.startswith("titration_") or k.startswith("gas_laws_")) for k in sb_keys)

    # Перевірка всіх 4 реакцій та каталізатора у режимі «Демонстрація».
    for rxn_id in REACTION_ORDER_LIST:
        at.sidebar.selectbox(key="kinetics_demo_reaction").set_value(rxn_id)
        at.run()
        assert not at.exception
    at.sidebar.toggle(key="kinetics_demo_catalyst").set_value(True)
    at.run()
    assert not at.exception

    # Перехід у режим «📝 Задача».
    at.radio(key="kinetics_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception
    assert at.sidebar.toggle(key="kinetics_task_show_charts").value is False

    # Вмикання/вимикання графіків до перевірки не ламає стан.
    at.sidebar.toggle(key="kinetics_task_show_charts").set_value(True)
    at.run()
    assert not at.exception
    at.sidebar.toggle(key="kinetics_task_show_charts").set_value(False)
    at.run()
    assert not at.exception

    # Правильна відповідь для K01 (t₁/₂ ≈ 30,01 с).
    t1 = get_kinetics_task_by_id("K01")
    at.selectbox(key="kinetics_task_category").set_value("order_rate")
    at.number_input(key="kinetics_task_answer").set_value(round(t1.expected_answer, 2))
    at.run()
    at.button(key="kinetics_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["kinetics_task_checked"] is True
    assert at.session_state["kinetics_task_evaluation"].overall_status == "excellent"
    assert at.sidebar.toggle(key="kinetics_task_show_charts").value is True

    # Повтор і випадковий зразок.
    at.button(key="kinetics_task_retry_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["kinetics_task_checked"] is False
    assert at.sidebar.toggle(key="kinetics_task_show_charts").value is False

    at.sidebar.button(key="kinetics_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["kinetics_task_select"] == RANDOM_TASK_OPTION
    assert at.session_state["kinetics_task_random"] is not None
