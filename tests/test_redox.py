"""Unit- та інтеграційні тести для модуля «🔋 ОВР і елементи» (ChemBench)."""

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

import pytest
from streamlit.testing.v1 import AppTest

from core.redox_engine import (
    FARADAY_C_MOL,
    HALF_CELL_ORDER_LIST,
    HALF_CELLS,
    R_J_MOL_K,
    generate_emf_concentration_curve,
    get_half_cell,
    nernst_potential,
    simulate_galvanic_cell,
)
from core.redox_tasks import (
    ANODE_SIDE_LABELS_UK,
    REDOX_TASK_VARIANTS,
    evaluate_redox_task,
    generate_random_task,
    get_redox_task_by_id,
)
from modules.redox_galvanic.tab_redox import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    build_redox_csv_bytes,
    render_redox_html,
)
from modules.registry import get_registered_modules

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANVAS_HTML = PROJECT_ROOT / "modules" / "redox_galvanic" / "redox_canvas.html"


def test_half_cells_catalog_and_daniell_jacobi() -> None:
    """Усі 8 напівелементів за МОН/IUPAC та елемент Даніеля–Якобі Zn–Cu при 25 °C."""
    assert len(HALF_CELL_ORDER_LIST) == 8
    assert set(HALF_CELL_ORDER_LIST) == set(HALF_CELLS.keys())
    assert HALF_CELLS["Mg"].e_std_v == pytest.approx(-2.37)
    assert HALF_CELLS["Zn"].e_std_v == pytest.approx(-0.76)
    assert HALF_CELLS["Fe"].e_std_v == pytest.approx(-0.44)
    assert HALF_CELLS["Ni"].e_std_v == pytest.approx(-0.26)
    assert HALF_CELLS["Pb"].e_std_v == pytest.approx(-0.13)
    assert HALF_CELLS["H2"].e_std_v == pytest.approx(0.00)
    assert HALF_CELLS["Cu"].e_std_v == pytest.approx(0.34)
    assert HALF_CELLS["Ag"].e_std_v == pytest.approx(0.80)
    assert HALF_CELLS["Ag"].electrons_z == 1
    assert HALF_CELLS["H2"].ion_stoich == 2

    res = simulate_galvanic_cell("Zn", 1.0, "Cu", 1.0, temp_c=25.0)
    assert res.anode_side == "left"
    assert res.emf_v == pytest.approx(1.10, abs=1e-9)
    assert res.n_electrons == 2
    assert res.delta_g_kj_mol == pytest.approx(-212.268, abs=0.05)
    assert "(−) Zn | Zn²⁺ (1,00 М) || Cu²⁺ (1,00 М) | Cu (+)" == res.cell_notation_iupac
    assert "Zn + Cu²⁺ → Zn²⁺ + Cu" == res.overall_eq_unicode


def test_nernst_concentration_cell_and_hydrogen_electrode() -> None:
    """Поправка Нернста при 0,01 М, концентраційний елемент Cu–Cu і водневий електрод 2H⁺/H₂."""
    # Zn(0,01 М) || Cu(1,0 М) при 25 °C: E(Zn) = -0.76 - 0.05916 ≈ -0.8192 В → ℰ ≈ 1.1592 В
    res_dil = simulate_galvanic_cell("Zn", 0.01, "Cu", 1.0, temp_c=25.0)
    expected_zn = -0.76 + (R_J_MOL_K * 298.15 / (2.0 * FARADAY_C_MOL)) * math.log(0.01)
    assert res_dil.e_anode_v == pytest.approx(expected_zn, rel=1e-9)
    assert res_dil.emf_v == pytest.approx(0.34 - expected_zn, rel=1e-9)

    # Концентраційний елемент Cu(1e-3 М) || Cu(1,0 М)
    res_cc = simulate_galvanic_cell("Cu", 1.0e-3, "Cu", 1.0, temp_c=25.0)
    assert res_cc.is_concentration_cell is True
    assert res_cc.anode_side == "left"
    assert res_cc.emf_v == pytest.approx(0.08874, abs=5e-4)

    # Водневий електрод 2H⁺/H₂: ОБОВ'ЯЗКОВО квадрат [H⁺]² під ln при z = 2 (еквівалентно RT/F · ln[H⁺])
    e_h_001 = nernst_potential(HALF_CELLS["H2"], 0.01, temp_c=25.0)
    expected_h = (R_J_MOL_K * 298.15 / FARADAY_C_MOL) * math.log(0.01)
    assert e_h_001 == pytest.approx(expected_h, rel=1e-12)
    assert e_h_001 == pytest.approx(-0.1183, abs=5e-4)

    # Рівновага: однакові електроди й концентрації → ℰ = 0,000 В
    res_eq = simulate_galvanic_cell("Cu", 0.1, "Cu", 0.1, temp_c=25.0)
    assert res_eq.is_equilibrium is True
    assert res_eq.anode_side == "none"
    assert res_eq.emf_v == 0.0
    assert res_eq.delta_g_kj_mol == 0.0


def test_multivalent_balancing_zn_ag_and_validation() -> None:
    """Балансування різновалентної пари Zn–Ag та валідація меж."""
    res = simulate_galvanic_cell("Zn", 1.0, "Ag", 1.0, temp_c=25.0)
    assert res.n_electrons == 2
    assert res.overall_eq_unicode == "Zn + 2Ag⁺ → Zn²⁺ + 2Ag"
    assert "2Ag⁺ + 2e⁻ → 2Ag" in res.cathode_half_eq_unicode
    assert res.emf_v == pytest.approx(1.56, abs=1e-9)

    res_rev = simulate_galvanic_cell("Ag", 1.0, "Zn", 1.0, temp_c=25.0)
    assert res_rev.anode_side == "right"
    assert res_rev.emf_v == pytest.approx(1.56, abs=1e-9)

    curve = generate_emf_concentration_curve("Zn", 1.0, "Cu", temp_c=25.0, n_points=15)
    assert len(curve) == 15
    assert curve[0]["right_conc_mol_l"] == pytest.approx(1e-4)
    assert curve[-1]["right_conc_mol_l"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        nernst_potential(HALF_CELLS["Cu"], 0.0)
    with pytest.raises(ValueError):
        nernst_potential(HALF_CELLS["Cu"], 1.0, temp_c=-280.0)
    with pytest.raises(KeyError):
        get_half_cell("Au")


def test_all_12_redox_variants_and_diagnostics() -> None:
    """Усі 12 варіантів (6 стандартних + 6 Нернста), генератор і 4 діагностики помилок."""
    assert len(REDOX_TASK_VARIANTS) == 12
    assert len({t.id for t in REDOX_TASK_VARIANTS}) == 12
    assert sum(1 for t in REDOX_TASK_VARIANTS if t.category == "standard") == 6
    assert sum(1 for t in REDOX_TASK_VARIANTS if t.category == "nernst") == 6

    forbidden = ("10^", "E_anode", "E_cathode", "E_std", "delta_G")
    for task in REDOX_TASK_VARIANTS:
        ev = evaluate_redox_task(task, task.expected_anode_side, task.expected_emf_v)
        assert ev.overall_passed is True
        assert ev.overall_status == "excellent"
        for text in (task.title_uk, task.prompt_uk, ev.anode_criterion.detail_uk, ev.emf_criterion.detail_uk):
            for tok in forbidden:
                assert tok not in text, f"Знайдено '{tok}' у {task.id}: {text}"

    # 1) Помилка знаку (від'ємна ЕРС)
    t1 = get_redox_task_by_id("R01")
    ev_sign = evaluate_redox_task(t1, "left", -t1.expected_emf_v)
    assert ev_sign.detected_sign_error is True
    assert ev_sign.overall_passed is False

    # 2) Стандартна ℰ° замість Нернста
    t7 = get_redox_task_by_id("R07")
    ev_std = evaluate_redox_task(t7, t7.expected_anode_side, t7.emf_std_v)
    assert ev_std.detected_standard_instead_of_nernst is True

    # 3) Пропущено ділення на z
    assert t7.missing_z_emf_v is not None
    ev_noz = evaluate_redox_task(t7, t7.expected_anode_side, t7.missing_z_emf_v)
    assert ev_noz.detected_missing_z_error is True

    # 4) Переплутано ln і lg
    t9 = get_redox_task_by_id("R09")
    assert t9.ln_lg_trap_emf_v is not None
    ev_lnlg = evaluate_redox_task(t9, t9.expected_anode_side, t9.ln_lg_trap_emf_v)
    assert ev_lnlg.detected_ln_lg_error is True

    # Допуск 0,015–0,030 В → passed
    ev_tol = evaluate_redox_task(t1, t1.expected_anode_side, t1.expected_emf_v + 0.022)
    assert ev_tol.overall_passed is True
    assert ev_tol.overall_status == "passed"

    rng = random.Random(2026)
    for _ in range(40):
        rnd = generate_random_task(rng=rng)
        assert rnd.id.startswith("RRND-")
        assert rnd.expected_emf_v > 0.0


def test_core_no_streamlit_ui_standards_and_canvas_js() -> None:
    """core/ без streamlit; UI без st.slider / \\cdotp / сирих ^ і _; Canvas 100% офлайн + node --check."""
    for fname in ("redox_engine.py", "redox_tasks.py"):
        path = PROJECT_ROOT / "core" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), fname

    ui_text = (PROJECT_ROOT / "modules" / "redox_galvanic" / "tab_redox.py").read_text(encoding="utf-8")
    assert "st.slider(" not in ui_text
    assert r"\cdotp" not in ui_text
    assert "E_anode" not in ui_text
    assert "10^" not in ui_text
    assert "format_scientific_ua" in ui_text

    raw = CANVAS_HTML.read_text(encoding="utf-8")
    assert "http://" not in raw.lower()
    assert "https://" not in raw.lower()
    assert "//cdn" not in raw.lower()
    assert "10^" not in raw
    assert "E_anode" not in raw
    assert "requestAnimationFrame" in raw
    assert "devicePixelRatio" in raw

    res = simulate_galvanic_cell("Zn", 1.0, "Cu", 1.0)
    csv_bytes = build_redox_csv_bytes(res)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    assert "ЕРС елемента, В" in csv_bytes.decode("utf-8-sig")

    node = shutil.which("node")
    checked = False
    for mode, show in (("demo", True), ("task_blind", False), ("task_review", True)):
        html = render_redox_html(res, mode=mode, show_chart=show)
        m = re.search(r"window\.REDOX_DATA = (\{.*?\});", html, flags=re.DOTALL)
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


def test_registry_and_streamlit_apptest_redox_full_flow() -> None:
    """Перевірка реєстрації order=6 (усі 7 вкладок!) та сценарію UI у Streamlit AppTest."""
    mods = get_registered_modules()
    assert len(mods) == 7
    redox_spec = next(spec for spec in mods if spec.id == "redox_galvanic")
    assert redox_spec.order == 6
    assert redox_spec.title == "ОВР і елементи"
    assert redox_spec.icon == "🔋"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    at.button(key="nav_tab_redox_galvanic").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "redox_galvanic"
    assert len(at.sidebar.slider) == 0

    # Змінюємо на Fe–Ag (різновалентна пара)
    at.sidebar.selectbox(key="redox_galvanic_demo_left_id").set_value("Fe")
    at.sidebar.selectbox(key="redox_galvanic_demo_right_id").set_value("Ag")
    at.run()
    assert not at.exception

    # Перехід у режим «📝 Задача»
    at.radio(key="redox_galvanic_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception
    assert at.session_state["redox_galvanic_task_show_chart"] is False

    # Вмикаємо шкалу потенціалів викладача
    at.sidebar.toggle(key="redox_galvanic_task_show_chart").set_value(True)
    at.run()
    assert not at.exception
    assert at.session_state["redox_galvanic_task_show_chart"] is True

    # Перевірка варіанта R01 (Zn–Cu, лівий анод, 1,100 В)
    t1 = get_redox_task_by_id("R01")
    at.sidebar.selectbox(key="redox_galvanic_task_select").set_value(t1.title_uk)
    at.run()
    at.radio(key="redox_galvanic_task_anode_choice").set_value(ANODE_SIDE_LABELS_UK["left"])
    at.number_input(key="redox_galvanic_task_emf_input").set_value(1.100)
    at.button(key="redox_galvanic_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["redox_galvanic_task_checked"] is True
    ev = at.session_state["redox_galvanic_task_evaluation"]
    assert ev is not None and ev.overall_passed is True

    # Випадковий зразок
    at.sidebar.button(key="redox_galvanic_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["redox_galvanic_task_select"] == RANDOM_TASK_OPTION
