"""Unit- та інтеграційні тести для модуля «🎈 Газові закони» (ChemBench)."""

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

from core.gas_laws_engine import (
    KELVIN_OFFSET,
    PROCESS_CATALOG,
    R_KPA_L,
    celsius_to_kelvin,
    ideal_gas_pressure,
    ideal_gas_temperature,
    ideal_gas_volume,
    kelvin_to_celsius,
    make_gas_state,
    relative_molecular_speed,
    simulate_gas_process,
    solve_isobaric,
    solve_isochoric,
    solve_isothermal,
)
from core.gas_laws_tasks import (
    GAS_TASK_VARIANTS,
    evaluate_gas_task,
    generate_random_task,
    get_gas_task_by_id,
)
from modules.gas_laws.tab_gas_laws import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    build_gas_csv_bytes,
    render_gas_html,
)
from modules.registry import get_registered_modules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAS_CANVAS_HTML = PROJECT_ROOT / "modules" / "gas_laws" / "gas_canvas.html"


def test_mon_ukraine_gas_law_naming_convention() -> None:
    """Перевірка української традиції МОН України (Гей-Люссака vs Шарля)."""
    assert "Бойля" in PROCESS_CATALOG["isothermal"].law_name_uk
    assert "Гей-Люссака" in PROCESS_CATALOG["isobaric"].law_name_uk
    assert "Шарля" in PROCESS_CATALOG["isochoric"].law_name_uk
    assert PROCESS_CATALOG["isothermal"].chart_type == "PV"
    assert PROCESS_CATALOG["isobaric"].chart_type == "VT"
    assert PROCESS_CATALOG["isochoric"].chart_type == "PT"


def test_ideal_gas_equation_and_all_three_laws() -> None:
    """Точна узгодженість PV = nRT та всіх 3 газових законів."""
    # Переведення °C ↔ К
    t_k = celsius_to_kelvin(25.0)
    assert t_k == pytest.approx(298.15, abs=1e-9)
    assert kelvin_to_celsius(t_k) == pytest.approx(25.0, abs=1e-9)
    assert relative_molecular_speed(298.15) == pytest.approx(1.0, abs=1e-9)
    assert relative_molecular_speed(298.15 * 4.0) == pytest.approx(2.0, abs=1e-9)

    # PV = nRT
    p = ideal_gas_pressure(1.0, 22.414, 273.15)
    assert p == pytest.approx(101.325, abs=0.02)
    assert ideal_gas_volume(1.0, p, 273.15) == pytest.approx(22.414, abs=1e-3)
    assert ideal_gas_temperature(1.0, p, 22.414) == pytest.approx(273.15, abs=1e-3)

    # Ізотермічний (Бойля–Маріотта): P₁V₁ = P₂V₂
    assert solve_isothermal(100.0, 20.0, v2_l=8.0) == pytest.approx(250.0, abs=1e-9)
    assert solve_isothermal(150.0, 12.0, p2_kpa=60.0) == pytest.approx(30.0, abs=1e-9)

    # Ізобарний (Гей-Люссака): V₁ / T₁ = V₂ / T₂
    assert solve_isobaric(15.0, 300.0, t2_k=400.0) == pytest.approx(20.0, abs=1e-9)
    assert solve_isobaric(12.0, 300.0, v2_l=18.0) == pytest.approx(450.0, abs=1e-9)

    # Ізохорний (Шарля): P₁ / T₁ = P₂ / T₂
    assert solve_isochoric(120.0, 300.0, t2_k=450.0) == pytest.approx(180.0, abs=1e-9)
    assert solve_isochoric(100.0, 300.0, p2_kpa=150.0) == pytest.approx(450.0, abs=1e-9)


def test_simulate_gas_process_invariants_and_boundaries() -> None:
    """Перевірка інваріантів P·V, V/T, P/T на всіх точках траєкторії та ValueError."""
    iso = simulate_gas_process("isothermal", 1.0, volume_l=20.0, temp_c=25.0)
    pv = iso.pressures_kpa * iso.volumes_l
    assert np.allclose(pv, iso.current_state.pressure_kpa * iso.current_state.volume_l, rtol=1e-9)

    bar = simulate_gas_process("isobaric", 1.0, pressure_kpa=100.0, temp_c=27.0)
    vt = bar.volumes_l / bar.temps_k
    assert np.allclose(vt, bar.current_state.volume_l / bar.current_state.temp_k, rtol=1e-9)

    chor = simulate_gas_process("isochoric", 1.0, volume_l=15.0, temp_c=27.0)
    pt = chor.pressures_kpa / chor.temps_k
    assert np.allclose(pt, chor.current_state.pressure_kpa / chor.current_state.temp_k, rtol=1e-9)

    # Граничні й некоректні вхідні дані
    with pytest.raises(ValueError):
        celsius_to_kelvin(-273.15)
    with pytest.raises(ValueError):
        celsius_to_kelvin(-300.0)
    with pytest.raises(ValueError):
        kelvin_to_celsius(0.0)
    with pytest.raises(ValueError):
        ideal_gas_pressure(1.0, 0.0, 300.0)
    with pytest.raises(ValueError):
        make_gas_state(1.0, pressure_kpa=100.0, volume_l=10.0, temp_k=300.0)
    with pytest.raises(ValueError):
        solve_isothermal(100.0, 10.0)


def test_all_12_gas_variants_and_random_generator() -> None:
    """12 варіантів (по 4 на кожен закон) та 60 випадкових зразків узгоджені з PV = nRT."""
    assert len(GAS_TASK_VARIANTS) == 12
    assert len({t.id for t in GAS_TASK_VARIANTS}) == 12
    counts = {"isothermal": 0, "isobaric": 0, "isochoric": 0}
    for task in GAS_TASK_VARIANTS:
        counts[task.process_type] += 1
        assert math.isclose(
            task.state1.pressure_kpa * task.state1.volume_l,
            task.n_mol * R_KPA_L * task.state1.temp_k,
            rel_tol=1e-9,
        )
        assert math.isclose(
            task.state2.pressure_kpa * task.state2.volume_l,
            task.n_mol * R_KPA_L * task.state2.temp_k,
            rel_tol=1e-9,
        )
    assert counts == {"isothermal": 4, "isobaric": 4, "isochoric": 4}
    assert get_gas_task_by_id("G05").temp_given_in_celsius is True

    with pytest.raises(KeyError):
        get_gas_task_by_id("G99")

    rng = random.Random(123)
    seen_types: set[str] = set()
    for _ in range(60):
        rnd = generate_random_task(rng=rng)
        seen_types.add(rnd.process_type)
        assert rnd.id.startswith("GRND-")
        assert rnd.state1.temp_k > 0 and rnd.state2.temp_k > 0
        assert rnd.state1.pressure_kpa > 0 and rnd.state2.pressure_kpa > 0
        assert rnd.state1.volume_l > 0 and rnd.state2.volume_l > 0
    assert seen_types == {"isothermal", "isobaric", "isochoric"}


def test_evaluate_gas_task_all_scenarios_and_celsius_trap() -> None:
    """Перевірка ідеальної відповіді, допуску 2–5%, невірного закону і пастки °C / К."""
    # Ідеальна відповідь (G01: P₂ = 250 кПа)
    t1 = get_gas_task_by_id("G01")
    ev_ok = evaluate_gas_task(t1, "isothermal", 250.0)
    assert ev_ok.overall_passed is True
    assert ev_ok.overall_status == "excellent"

    # Допустима похибка 2–5% (3,2%)
    ev_pass = evaluate_gas_task(t1, "isothermal", 258.0)
    assert ev_pass.overall_passed is True
    assert ev_pass.overall_status == "passed"
    assert ev_pass.calculation_criterion.summary_uk == "Зараховано"

    # Невірний закон
    ev_law = evaluate_gas_task(t1, "isobaric", 250.0)
    assert ev_law.overall_passed is False
    assert ev_law.law_criterion.status == "error"

    # Пастка: підставлено °C замість К (G05: V₁=15, t₁=27 °C, t₂=127 °C -> trap ≈ 70,56 л)
    t5 = get_gas_task_by_id("G05")
    assert t5.celsius_trap_answer is not None
    ev_c = evaluate_gas_task(t5, "isobaric", t5.celsius_trap_answer)
    assert ev_c.overall_passed is False
    assert ev_c.detected_celsius_error is True
    assert ev_c.kelvin_criterion.status == "error"
    assert "°C" in ev_c.kelvin_criterion.summary_uk

    # Пастка: знайдено T₂ у К, але не віднято 273,15 (G08: t₂ у °C)
    t8 = get_gas_task_by_id("G08")
    ev_k = evaluate_gas_task(t8, "isobaric", t8.state2.temp_k)
    assert ev_k.overall_passed is False
    assert ev_k.detected_celsius_error is True
    assert "°C" in ev_k.kelvin_criterion.summary_uk
    assert abs(t8.state2.temp_k - t8.expected_answer - KELVIN_OFFSET) < 1e-9


def test_core_gas_laws_no_streamlit_dependency() -> None:
    """core/gas_laws_engine.py і core/gas_laws_tasks.py не імпортують streamlit."""
    for fname in ("gas_laws_engine.py", "gas_laws_tasks.py"):
        path = PROJECT_ROOT / "core" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), fname


def test_gas_canvas_offline_js_and_csv_export() -> None:
    """gas_canvas.html 100% офлайн, проходить node --check; CSV має UTF-8 BOM."""
    raw_html = GAS_CANVAS_HTML.read_text(encoding="utf-8")
    assert "http://" not in raw_html.lower()
    assert "https://" not in raw_html.lower()
    assert "//cdn" not in raw_html.lower()
    assert "devicePixelRatio" in raw_html
    assert "requestAnimationFrame" in raw_html
    assert "window.GAS_LAWS_DATA" in raw_html

    res = simulate_gas_process("isobaric", 1.0, pressure_kpa=100.0, temp_c=25.0)
    csv_bytes = build_gas_csv_bytes(res)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "Тиск P, кПа" in csv_text
    assert len(csv_text.splitlines()) == 121

    task = get_gas_task_by_id("G05")
    node = shutil.which("node")
    checked_js = False
    for mode, show_chart in (("task_blind", False), ("task_blind", True), ("task_review", True), ("task_review", False)):
        html = render_gas_html(mode=mode, show_chart=show_chart, task=task, student_answer=20.0)
        m = re.search(r"window\.GAS_LAWS_DATA = (\{.*?\});", html, flags=re.DOTALL)
        assert m is not None
        payload = json.loads(m.group(1))
        assert payload["mode"] == mode
        assert payload["show_chart"] is show_chart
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


def test_latex_and_ui_standards_compliance() -> None:
    r"""Перевірка відсутності \cdotp / · всередині \text{} та відсутності st.slider у UI."""
    for rel in ("modules/gas_laws/tab_gas_laws.py", "modules/tab_titration.py"):
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert r"\cdotp" not in text, f"Знайдено заборонений \\cdotp у {rel}"
        assert "st.slider(" not in text, f"Знайдено заборонений st.slider у {rel}"
        for match in re.finditer(r"\\text\{([^}]*)\}", text):
            assert "·" not in match.group(1), f"Середня крапка · всередині \\text{{}} у {rel}: {match.group(0)}"


def test_registry_and_streamlit_apptest_gas_laws_full_flow() -> None:
    """gas_laws зареєстрований з order=1; повний сценарій Демо + Задача у AppTest."""
    mods = get_registered_modules()
    assert mods[0].id == "gas_laws"
    assert mods[0].order == 1
    assert mods[0].icon == "🎈"
    assert mods[0].title == "Газові закони"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # У режимі «Демонстрація» налаштування у сайдбарі через number_input (без slider).
    assert len(at.sidebar.slider) == 0
    assert at.sidebar.number_input(key="gas_laws_demo_n_mol").value == pytest.approx(1.0)

    # Перевірка всіх 3 процесів у режимі «Демонстрація».
    for proc in ("isothermal", "isobaric", "isochoric"):
        at.sidebar.selectbox(key="gas_laws_demo_process").set_value(proc)
        at.run()
        assert not at.exception, f"Помилка демо {proc}: {at.exception}"

    # Перехід у режим «📝 Задача».
    at.radio(key="gas_laws_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception
    assert at.sidebar.toggle(key="gas_laws_task_show_chart").value is False

    # Вмикання/вимикання графіка до перевірки не ламає стан.
    at.sidebar.toggle(key="gas_laws_task_show_chart").set_value(True)
    at.run()
    assert not at.exception
    at.sidebar.toggle(key="gas_laws_task_show_chart").set_value(False)
    at.run()
    assert not at.exception

    # Правильна відповідь для G01 (isothermal, P₂ = 250,0 кПа).
    at.selectbox(key="gas_laws_task_selected_law").set_value("isothermal")
    at.number_input(key="gas_laws_task_answer").set_value(250.0)
    at.run()
    at.button(key="gas_laws_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["gas_laws_task_checked"] is True
    assert at.session_state["gas_laws_task_evaluation"].overall_status == "excellent"
    assert at.sidebar.toggle(key="gas_laws_task_show_chart").value is True

    # Приховування графіка після перевірки не скидає перевірку.
    at.sidebar.toggle(key="gas_laws_task_show_chart").set_value(False)
    at.run()
    assert not at.exception
    assert at.session_state["gas_laws_task_checked"] is True

    # Повтор і випадковий зразок.
    at.button(key="gas_laws_task_retry_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["gas_laws_task_checked"] is False
    assert at.sidebar.toggle(key="gas_laws_task_show_chart").value is False

    at.sidebar.button(key="gas_laws_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["gas_laws_task_select"] == RANDOM_TASK_OPTION
    assert at.session_state["gas_laws_task_random"] is not None
