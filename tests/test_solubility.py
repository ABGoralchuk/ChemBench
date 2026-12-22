"""Unit- та інтеграційні тести для модуля «💎 Осадження» (ChemBench)."""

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

from core.formatting import format_scientific_ua
from core.solubility_engine import (
    ELECTROLYTE_ORDER_LIST,
    ELECTROLYTES,
    format_mass_ua,
    get_electrolyte,
    ionic_product,
    min_precipitant_concentration,
    molar_solubility_common_ion,
    molar_solubility_pure,
    simulate_precipitation,
)
from core.solubility_tasks import (
    SOLUBILITY_TASK_VARIANTS,
    evaluate_solubility_task,
    generate_random_task,
    get_solubility_task_by_id,
)
from modules.registry import get_registered_modules
from modules.solubility.tab_solubility import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    build_solubility_csv_bytes,
    render_solubility_html,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANVAS_HTML = PROJECT_ROOT / "modules" / "solubility" / "solubility_canvas.html"


def test_electrolytes_catalog_and_nomenclature() -> None:
    """Усі 6 електролітів відповідають номенклатурі МОН/IUPAC та довіднику."""
    assert len(ELECTROLYTE_ORDER_LIST) == 6
    assert set(ELECTROLYTE_ORDER_LIST) == set(ELECTROLYTES.keys())

    assert ELECTROLYTES["AgCl"].name_uk == "аргентум(I) хлорид"
    assert ELECTROLYTES["AgCl"].ksp_25c == pytest.approx(1.8e-10)
    assert ELECTROLYTES["PbI2"].name_uk == "плюмбум(II) йодид"
    assert ELECTROLYTES["PbI2"].ksp_25c == pytest.approx(8.5e-9)
    assert ELECTROLYTES["BaSO4"].name_uk == "барій сульфат"
    assert ELECTROLYTES["BaSO4"].ksp_25c == pytest.approx(1.1e-10)
    assert ELECTROLYTES["Ag2CrO4"].name_uk == "аргентум(I) хромат"
    assert ELECTROLYTES["Ag2CrO4"].ksp_25c == pytest.approx(1.1e-12)
    assert ELECTROLYTES["CaCO3"].name_uk == "кальцій карбонат"
    assert ELECTROLYTES["CaCO3"].ksp_25c == pytest.approx(3.4e-9)
    assert ELECTROLYTES["CuOH2"].name_uk == "купрум(II) гідроксид"
    assert ELECTROLYTES["CuOH2"].ksp_25c == pytest.approx(2.2e-20)

    for el in ELECTROLYTES.values():
        assert el.molar_mass_g_mol > 0.0
        assert "↓" in el.molecular_eq_unicode
        assert "↓" in el.net_ionic_eq_unicode
        assert "^" not in el.ksp_unit_uk
        assert "_" not in el.name_uk


def test_q_vs_ksp_for_1_1_and_1_2_electrolytes() -> None:
    """Перевірка Q vs ДР для електролітів 1:1 (AgCl) та 1:2 / 2:1 (PbI₂, Ag₂CrO₄, Cu(OH)₂)."""
    # AgCl: 25 мл 2.0e-5 + 25 мл 1.2e-5 → після розбавлення Q = 6.0e-11 < 1.8e-10 (осаду немає)
    res_no = simulate_precipitation("AgCl", 25.0, 2.0e-5, 25.0, 1.2e-5)
    assert res_no.ionic_product_q == pytest.approx(6.0e-11, rel=1e-9)
    assert res_no.will_precipitate is False
    assert res_no.status == "unsaturated"
    assert res_no.precipitate_mass_g == 0.0

    # AgCl: насичений стан Q = ДР
    s_ag = math.sqrt(1.8e-10)
    res_sat = simulate_precipitation("AgCl", 25.0, 2.0 * s_ag, 25.0, 2.0 * s_ag)
    assert res_sat.status == "saturated"
    assert res_sat.will_precipitate is False

    # PbI₂ (1:2): 25 мл 2.0e-3 + 25 мл 2.0e-2 → [Pb²⁺]=1e-3, [I⁻]=1e-2 → Q = 1e-3 * (1e-2)^2 = 1e-7 > 8.5e-9
    res_pbi2 = simulate_precipitation("PbI2", 25.0, 2.0e-3, 25.0, 2.0e-2)
    assert res_pbi2.ionic_product_q == pytest.approx(1.0e-7, rel=1e-9)
    assert res_pbi2.will_precipitate is True
    assert res_pbi2.precipitate_mass_mg > 0.0

    # Ag₂CrO₄ (2:1): 20 мл 4.0e-4 + 20 мл 1.0e-3 → [Ag⁺]=2e-4, [CrO₄²⁻]=5e-4 → Q = (2e-4)^2 * 5e-4 = 2.0e-11 > 1.1e-12
    res_cro4 = simulate_precipitation("Ag2CrO4", 20.0, 4.0e-4, 20.0, 1.0e-3)
    assert res_cro4.ionic_product_q == pytest.approx(2.0e-11, rel=1e-9)
    assert res_cro4.will_precipitate is True

    # Cu(OH)₂ (1:2, ультранизький ДР = 2.2e-20)
    res_cu = simulate_precipitation("CuOH2", 25.0, 1.0e-2, 25.0, 2.0e-2)
    assert res_cu.will_precipitate is True
    assert ionic_product(res_cu.electrolyte, res_cu.c_cation_eq, res_cu.c_anion_eq) == pytest.approx(
        res_cu.ksp, rel=1e-6
    )


def test_mass_balance_and_equilibrium_accuracy_all_electrolytes() -> None:
    """Точне збереження матеріального балансу, рівноваги та маси осаду."""
    cases = [
        ("AgCl", 25.0, 1.0e-2, 25.0, 1.0e-2),
        ("PbI2", 30.0, 8.0e-3, 20.0, 2.5e-2),
        ("BaSO4", 25.0, 5.0e-3, 25.0, 3.0e-3),
        ("Ag2CrO4", 20.0, 6.0e-3, 30.0, 2.0e-3),
        ("CaCO3", 25.0, 1.0e-2, 25.0, 1.0e-2),
        ("CuOH2", 25.0, 2.0e-2, 25.0, 1.0e-2),
    ]
    for el_id, v1, c1, v2, c2 in cases:
        res = simulate_precipitation(el_id, v1, c1, v2, c2)
        spec = res.electrolyte
        assert res.will_precipitate is True

        # Матеріальний баланс у розчині
        assert res.c_cation_eq + spec.cation_stoich * res.extent_mol_l == pytest.approx(
            res.c_cation_initial, rel=1e-9, abs=1e-18
        )
        assert res.c_anion_eq + spec.anion_stoich * res.extent_mol_l == pytest.approx(
            res.c_anion_initial, rel=1e-9, abs=1e-18
        )
        # Рівновага [M]ᵐ · [X]ⁿ = ДР
        q_eq = ionic_product(spec, res.c_cation_eq, res.c_anion_eq)
        assert q_eq == pytest.approx(spec.ksp_25c, rel=1e-6)
        # Маса осаду відповідає молям × M
        assert res.precipitate_mass_g == pytest.approx(
            res.precipitate_moles * spec.molar_mass_g_mol, rel=1e-12
        )
        assert res.precipitate_mass_mg == pytest.approx(res.precipitate_mass_g * 1000.0, rel=1e-12)


def test_common_ion_effect_reduces_solubility() -> None:
    """Ефект спільного йона суттєво зменшує розчинність S і точно задовольняє ДР."""
    for el_id in ELECTROLYTE_ORDER_LIST:
        spec = get_electrolyte(el_id)
        s0 = molar_solubility_pure(spec)
        assert ionic_product(spec, spec.cation_stoich * s0, spec.anion_stoich * s0) == pytest.approx(
            spec.ksp_25c, rel=1e-9
        )

        c_sp = 0.05
        s_an = molar_solubility_common_ion(spec, c_sp, role="anion")
        assert s_an < s0
        assert ionic_product(spec, spec.cation_stoich * s_an, c_sp + spec.anion_stoich * s_an) == pytest.approx(
            spec.ksp_25c, rel=1e-7
        )

        s_cat = molar_solubility_common_ion(spec, c_sp, role="cation")
        assert s_cat < s0
        assert ionic_product(spec, c_sp + spec.cation_stoich * s_cat, spec.anion_stoich * s_cat) == pytest.approx(
            spec.ksp_25c, rel=1e-7
        )

    res = simulate_precipitation("AgCl", 25.0, 1.0e-3, 25.0, 1.0e-3, common_ion_conc_mol_l=0.1, common_ion_role="anion")
    assert res.solubility_reduction_factor > 1e3


def test_validation_and_formatting_helpers() -> None:
    """Некоректні параметри викликають ValueError; format_mass_ua без сирих ^."""
    with pytest.raises(ValueError):
        simulate_precipitation("AgCl", 0.0, 1e-3, 25.0, 1e-3)
    with pytest.raises(ValueError):
        simulate_precipitation("AgCl", 25.0, -1e-3, 25.0, 1e-3)
    with pytest.raises(ValueError):
        molar_solubility_common_ion(ELECTROLYTES["AgCl"], -0.01)
    with pytest.raises(ValueError):
        min_precipitant_concentration(ELECTROLYTES["AgCl"], 0.0)
    with pytest.raises(KeyError):
        get_electrolyte("UnknownSalt")

    assert format_mass_ua(0.0) == "0,00 мг"
    assert "^" not in format_mass_ua(1e-9)
    assert "г" in format_mass_ua(2.5)
    assert "мг" in format_mass_ua(0.05)


def test_all_12_solubility_tasks_and_error_diagnostics() -> None:
    """Усі 12 варіантів (6+4+2), випадковий зразок та діагностика 3 типових помилок."""
    assert len(SOLUBILITY_TASK_VARIANTS) == 12
    assert len({t.id for t in SOLUBILITY_TASK_VARIANTS}) == 12

    n_precip = sum(1 for t in SOLUBILITY_TASK_VARIANTS if t.category == "precipitation_check")
    n_sol = sum(1 for t in SOLUBILITY_TASK_VARIANTS if t.category == "molar_solubility")
    n_min = sum(1 for t in SOLUBILITY_TASK_VARIANTS if t.category == "min_precipitant")
    assert n_precip == 6
    assert n_sol + n_min == 6

    # Ідеальні відповіді для всіх 12 варіантів + відсутність сирих ^ та _ у видимих текстах.
    forbidden = ("10^", "K_sp", "K_c", "c_сп", "V_заг")
    for task in SOLUBILITY_TASK_VARIANTS:
        ev = evaluate_solubility_task(task, task.expected_value, predicted_precipitate=task.expected_precipitate)
        assert ev.overall_passed is True
        assert ev.overall_status == "excellent"
        for text in (
            task.title_uk,
            task.prompt_uk,
            task.target_symbol_uk,
            task.target_unit_uk,
            ev.overall_summary_uk,
            ev.primary_criterion.detail_uk,
            ev.calculation_criterion.detail_uk,
        ):
            for tok in forbidden:
                assert tok not in text, f"Знайдено '{tok}' у {task.id}: {text}"

    # 1) Пастка «забули розбавлення» на S01 (AgCl)
    t1 = get_solubility_task_by_id("S01")
    assert t1.expected_precipitate is False
    assert t1.no_dilution_trap_value is not None
    ev_nodil = evaluate_solubility_task(t1, t1.no_dilution_trap_value, predicted_precipitate=True)
    assert ev_nodil.overall_passed is False
    assert ev_nodil.detected_no_dilution_error is True
    assert "розбавлення" in ev_nodil.calculation_criterion.detail_uk

    # 2) Пастка «забули квадрат/кубічний корінь» на S08 (PbI₂) та S03 (PbI₂)
    t8 = get_solubility_task_by_id("S08")
    assert t8.missing_power_trap_value is not None
    ev_pow = evaluate_solubility_task(t8, t8.missing_power_trap_value)
    assert ev_pow.overall_passed is False
    assert ev_pow.detected_missing_power_error is True

    # 3) Пастка «помилка у степені 10» на S02 (AgCl)
    t2 = get_solubility_task_by_id("S02")
    ev_exp = evaluate_solubility_task(t2, t2.expected_value * 10.0, predicted_precipitate=True)
    assert ev_exp.overall_passed is False
    assert ev_exp.detected_power_of_10_error is True

    # Допуск 3–7% — «passed»
    ev_tol = evaluate_solubility_task(t2, t2.expected_value * 1.05, predicted_precipitate=True)
    assert ev_tol.overall_passed is True
    assert ev_tol.overall_status == "passed"

    # Випадковий генератор
    rng = random.Random(101)
    for _ in range(40):
        rnd = generate_random_task(rng=rng)
        assert rnd.id.startswith("SRND-")
        assert rnd.expected_value > 0.0
        assert "^" not in rnd.prompt_uk


def test_core_no_streamlit_ui_standards_and_canvas_js() -> None:
    """core/ без streamlit; UI без st.slider / \\cdotp / K_sp; Canvas 100% офлайн + node --check."""
    for fname in ("solubility_engine.py", "solubility_tasks.py"):
        path = PROJECT_ROOT / "core" / fname
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), fname
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), fname

    ui_text = (PROJECT_ROOT / "modules" / "solubility" / "tab_solubility.py").read_text(encoding="utf-8")
    assert "st.slider(" not in ui_text
    assert r"\cdotp" not in ui_text
    assert "K_sp" not in ui_text
    assert "10^" not in ui_text
    assert "format_scientific_ua" in ui_text

    raw = CANVAS_HTML.read_text(encoding="utf-8")
    assert "http://" not in raw.lower()
    assert "https://" not in raw.lower()
    assert "//cdn" not in raw.lower()
    assert "10^" not in raw
    assert "K_sp" not in raw
    assert "toSuperscript" in raw
    assert "requestAnimationFrame" in raw
    assert "devicePixelRatio" in raw

    res = simulate_precipitation("PbI2", 25.0, 5.0e-3, 25.0, 1.0e-2)
    csv_bytes = build_solubility_csv_bytes(res)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "Добуток розчинності (ДР, 25 °C)" in csv_text
    assert "Маса осаду" in csv_text

    # Перевірка ін'єкції JSON та JS-синтаксису
    node = shutil.which("node")
    checked = False
    for mode, show in (("demo", True), ("task_blind", False), ("task_review", True)):
        html = render_solubility_html(res, mode=mode, show_chart=show)
        m = re.search(r"window\.SOLUBILITY_DATA = (\{.*?\});", html, flags=re.DOTALL)
        assert m is not None
        payload = json.loads(m.group(1))
        assert payload["mode"] == mode
        assert payload["show_chart"] is show
        assert "^" not in payload["q_formatted_uk"]
        assert "^" not in payload["ksp_formatted_uk"]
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


def test_registry_and_streamlit_apptest_solubility_full_flow() -> None:
    """Перевірка реєстрації order=5 та повного сценарію UI у Streamlit AppTest."""
    mods = get_registered_modules()
    sol_spec = next(spec for spec in mods if spec.id == "solubility")
    assert sol_spec.order == 5
    assert sol_spec.title == "Осадження"
    assert sol_spec.icon == "💎"

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    # Перехід на вкладку «💎 Осадження»
    at.button(key="nav_tab_solubility").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "solubility"

    # Сайдбар ізольований і без slider
    assert len(at.sidebar.slider) == 0
    assert at.sidebar.selectbox(key="solubility_demo_el") is not None

    # Перемикаємо на Ag₂CrO₄ + ефект спільного йона
    at.sidebar.selectbox(key="solubility_demo_el").set_value("Ag2CrO4")
    at.run()
    assert not at.exception

    # Перехід у режим «📝 Задача»
    at.radio(key="solubility_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception
    assert at.session_state["solubility_task_show_chart"] is False

    # Вмикаємо перемикач діаграми викладача
    at.sidebar.toggle(key="solubility_task_show_chart").set_value(True)
    at.run()
    assert not at.exception
    assert at.session_state["solubility_task_show_chart"] is True

    # Перемикаємо на S01 (AgCl, Q = 6.0e-11, осад не випадає), вводимо правильну відповідь і перевіряємо
    t1 = get_solubility_task_by_id("S01")
    at.sidebar.selectbox(key="solubility_task_select").set_value(t1.title_uk)
    at.run()
    assert not at.exception

    at.number_input(key="solubility_task_ans_mant").set_value(6.00)
    at.number_input(key="solubility_task_ans_exp").set_value(-11)
    at.button(key="solubility_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["solubility_task_checked"] is True
    ev = at.session_state["solubility_task_evaluation"]
    assert ev is not None and ev.overall_passed is True

    # Кнопка випадкового зразка
    at.sidebar.button(key="solubility_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["solubility_task_select"] == RANDOM_TASK_OPTION

    # Перевірка форматування
    assert format_scientific_ua(1.8e-10) == "1,80 × 10⁻¹⁰"
