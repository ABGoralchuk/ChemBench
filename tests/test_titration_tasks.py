"""Unit- та інтеграційні тести для режиму «Задача» (titration_tasks) у ChemBench."""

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

from core.reagents import REAGENTS
from core.titration_tasks import (
    STANDARD_TITRANT_CONC_MOL_L,
    TASK_VARIANTS,
    calculate_analyte_concentration,
    evaluate_task_submission,
    generate_random_task,
    get_task_by_id,
    simulate_task_titration,
    stoichiometric_coefficients,
)
from modules.registry import COURSE_MODULE_PLAN, get_registered_modules
from modules.tab_titration import (
    MODE_TASK,
    RANDOM_TASK_OPTION,
    render_titration_html,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_all_15_variants_valid_and_cover_required_types() -> None:
    """Усі 15 варіантів мають V_x у [15, 25] мл, V_eq у [12, 38] мл та всі типи аналітів."""
    assert len(TASK_VARIANTS) == 15
    assert len({t.id for t in TASK_VARIANTS}) == 15
    assert [t.variant_number for t in TASK_VARIANTS] == list(range(1, 16))

    present_analytes = {t.analyte_id for t in TASK_VARIANTS}
    required_analytes = {
        "HCl", "HNO3", "H2SO4", "CH3COOH", "HCOOH", "H2C2O4",
        "NaOH", "KOH", "NH3_H2O", "NaHCO3", "Na2CO3",
    }
    assert required_analytes.issubset(present_analytes)

    forbidden = ("соляна", "азотна", "сірчана", "гідроксид натрію", "гідроксид калію", "аміак")
    for task in TASK_VARIANTS:
        assert 15.0 <= task.analyte_volume_ml <= 25.0
        assert task.true_conc_mol_l > 0.0
        assert task.analyte_label_uk.startswith("Невідомий розчин ")
        lower_label = f"{task.title_uk} {task.analyte_label_uk} {task.instruction_uk}".lower()
        for bad in forbidden:
            assert bad not in lower_label

        res = simulate_task_titration(
            task=task,
            titrant_id=task.recommended_titrant_id,
            titrant_conc_mol_l=STANDARD_TITRANT_CONC_MOL_L,
            indicator_id=task.recommended_indicator_id,
        )
        eq = res.equivalence_points[-1]
        assert 12.0 <= eq.volume_ml <= 38.0, (
            f"{task.id}: V_eq = {eq.volume_ml:.2f} мл поза [12; 38] мл"
        )
        assert eq.volume_ml < 50.0
        assert res.indicator_assessment.status in ("optimal", "acceptable")

    assert get_task_by_id("V03").analyte_id == "H2SO4"
    assert get_task_by_id("V13").analyte_id == "H2C2O4"
    assert get_task_by_id("V14").analyte_id == "NaHCO3"
    assert get_task_by_id("V15").analyte_id == "Na2CO3"
    assert "другої точки еквівалентності" in get_task_by_id("V13").instruction_uk.lower()
    assert "другої точки еквівалентності" in get_task_by_id("V15").instruction_uk.lower()
    with pytest.raises(KeyError):
        get_task_by_id("V99")


def test_evaluate_new_variants_13_14_15_and_indicators() -> None:
    """Перевірка ідеальних відповідей V13–V15 та нових індикаторів у задачах."""
    for task_id in ("V13", "V14", "V15"):
        task = get_task_by_id(task_id)
        analyte = REAGENTS[task.analyte_id]
        v_eq = (
            analyte.total_equivalents * task.true_conc_mol_l * task.analyte_volume_ml
        ) / STANDARD_TITRANT_CONC_MOL_L
        ev = evaluate_task_submission(
            task=task,
            titrant_id=task.recommended_titrant_id,
            titrant_conc_mol_l=STANDARD_TITRANT_CONC_MOL_L,
            indicator_id=task.recommended_indicator_id,
            student_volume_ml=v_eq,
            student_conc_mol_l=task.true_conc_mol_l,
        )
        assert ev.overall_passed is True, f"{task_id}: {ev.overall_summary_uk}"
        assert ev.overall_status == "excellent"

    # V15 (Na₂CO₃): фенолфталеїн фіксує лише 1-шу точку, тому в задачі повного титрування — помилка.
    v15 = get_task_by_id("V15")
    ev_v15_ph = evaluate_task_submission(v15, "HCl", 0.10, "phenolphthalein", 30.0, 0.075)
    assert ev_v15_ph.indicator_criterion.status == "error"
    assert "1-й точці" in ev_v15_ph.indicator_criterion.detail_uk

    # V01 (HCl + NaOH): підходять усі три — фенолфталеїн, бромтимоловий синій, метиловий червоний.
    v01 = get_task_by_id("V01")
    for ind_id in ("phenolphthalein", "bromothymol_blue", "methyl_red"):
        ev = evaluate_task_submission(v01, "NaOH", 0.10, ind_id, 17.0, 0.085)
        assert ev.indicator_criterion.status == "excellent"
        assert ev.overall_passed is True

    # V08 (NH₃·H₂O + HCl): підходять метиловий червоний і метиловий оранжевий, але не бромтимоловий синій.
    v08 = get_task_by_id("V08")
    for ind_id in ("methyl_red", "methyl_orange"):
        ev = evaluate_task_submission(v08, "HCl", 0.10, ind_id, 22.0, 0.088)
        assert ev.indicator_criterion.status == "excellent"
    assert evaluate_task_submission(v08, "HCl", 0.10, "bromothymol_blue", 22.0, 0.088).indicator_criterion.status == "error"

    # V14 (NaHCO₃ + HCl): метиловий оранжевий і метиловий червоний придатні.
    v14 = get_task_by_id("V14")
    for ind_id in ("methyl_orange", "methyl_red"):
        ev = evaluate_task_submission(v14, "HCl", 0.10, ind_id, 24.0, 0.096)
        assert ev.indicator_criterion.status == "excellent"


def test_canvas_two_equivalence_points_payload() -> None:
    """HTML-симулятор передає обидві точки еквівалентності та mid_rgba для нових індикаторів."""
    v15 = get_task_by_id("V15")
    res = simulate_task_titration(v15, "HCl", 0.10, "bromothymol_blue")
    html = render_titration_html(res, mode="demo")
    assert "Т.екв. " in html
    match = re.search(r"window\.TITRATION_DATA = (\{.*?\});", html, flags=re.DOTALL)
    assert match is not None
    payload = json.loads(match.group(1))
    assert len(payload["equivalence_points"]) == 2
    assert payload["equivalence_points"][0]["step"] == 1
    assert payload["equivalence_points"][1]["step"] == 2
    assert payload["v_eq"] == pytest.approx(30.0, abs=1e-6)
    assert payload["indicator"]["mid_rgba"] is not None


def test_random_task_generator_bounds_and_diversity() -> None:
    """Генератор випадкових зразків стабільно тримає V_eq у діапазоні 12–38 мл."""
    rng = random.Random(42)
    seen_analytes: set[str] = set()
    for _ in range(50):
        task = generate_random_task(rng=rng)
        assert task.id.startswith("RND-")
        assert task.variant_number is None
        assert 15.0 <= task.analyte_volume_ml <= 25.0
        analyte = REAGENTS[task.analyte_id]
        v_eq = (
            analyte.total_equivalents * task.true_conc_mol_l * task.analyte_volume_ml
        ) / STANDARD_TITRANT_CONC_MOL_L
        assert 12.0 <= v_eq <= 38.0
        seen_analytes.add(task.analyte_id)
    assert len(seen_analytes) >= 5


def test_stoichiometry_and_concentration_formula() -> None:
    """Стехіометричні коефіцієнти та формула c_x для H₂SO₄, HCl і NaOH."""
    assert stoichiometric_coefficients(REAGENTS["H2SO4"], REAGENTS["NaOH"]) == (1, 2)
    assert stoichiometric_coefficients(REAGENTS["NaOH"], REAGENTS["H2SO4"]) == (2, 1)
    assert stoichiometric_coefficients(REAGENTS["HCl"], REAGENTS["NaOH"]) == (1, 1)
    assert stoichiometric_coefficients(REAGENTS["CH3COOH"], REAGENTS["KOH"]) == (1, 1)

    # Для V03: H₂SO₄, V_x = 20 мл, c_true = 0,065 М, V_eq(0,10 М NaOH) = 26,00 мл.
    c_calc = calculate_analyte_concentration(0.10, 26.00, 20.0, nu_analyte=1, nu_titrant=2)
    assert c_calc == pytest.approx(0.065, abs=1e-9)

    with pytest.raises(ValueError):
        calculate_analyte_concentration(0.10, 20.0, 0.0)


def test_evaluate_ideal_submissions_including_h2so4_and_nh3() -> None:
    """Ідеальні відповіді для HCl, H₂SO₄, CH₃COOH і NH₃·H₂O отримують 'excellent'."""
    for task_id in ("V01", "V03", "V04", "V08"):
        task = get_task_by_id(task_id)
        analyte = REAGENTS[task.analyte_id]
        v_eq = (
            analyte.total_equivalents * task.true_conc_mol_l * task.analyte_volume_ml
        ) / STANDARD_TITRANT_CONC_MOL_L
        ev = evaluate_task_submission(
            task=task,
            titrant_id=task.recommended_titrant_id,
            titrant_conc_mol_l=STANDARD_TITRANT_CONC_MOL_L,
            indicator_id=task.recommended_indicator_id,
            student_volume_ml=v_eq,
            student_conc_mol_l=task.true_conc_mol_l,
        )
        assert ev.overall_passed is True
        assert ev.overall_status == "excellent"
        assert ev.titrant_criterion.status == "excellent"
        assert ev.indicator_criterion.status == "excellent"
        assert ev.titration_criterion.status == "excellent"
        assert ev.calculation_criterion.status == "excellent"


def test_evaluate_acceptable_volume_error_2_to_5_pct() -> None:
    """Відхилення V_титр у межах 2–5% оцінюється як 'Зараховано' ('passed')."""
    task = get_task_by_id("V01")  # HCl: V_eq = 17,00 мл, c_true = 0,085 М
    v_stud = 17.60  # +3,53%
    c_stud = round(calculate_analyte_concentration(0.10, v_stud, 20.0, 1, 1), 3)
    ev = evaluate_task_submission(
        task=task,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=v_stud,
        student_conc_mol_l=c_stud,
    )
    assert ev.overall_passed is True
    assert ev.overall_status == "passed"
    assert ev.titration_criterion.status == "passed"
    assert ev.titration_criterion.summary_uk == "Зараховано"
    assert ev.calculation_criterion.status == "passed"


def test_evaluate_wrong_indicator_detected() -> None:
    """Невідповідний індикатор для CH₃COOH і NH₃·H₂O явно фіксується."""
    task_acid = get_task_by_id("V04")  # CH₃COOH
    ev_acid = evaluate_task_submission(
        task=task_acid,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="methyl_orange",
        student_volume_ml=23.0,
        student_conc_mol_l=0.092,
    )
    assert ev_acid.indicator_criterion.status == "error"
    assert ev_acid.indicator_criterion.summary_uk == "Не підходить"
    assert ev_acid.overall_passed is False

    task_base = get_task_by_id("V08")  # NH₃·H₂O
    ev_base = evaluate_task_submission(
        task=task_base,
        titrant_id="HCl",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=22.0,
        student_conc_mol_l=0.088,
    )
    assert ev_base.indicator_criterion.status == "error"
    assert ev_base.indicator_criterion.summary_uk == "Не підходить"
    assert ev_base.overall_passed is False


def test_evaluate_overtitration_vs_arithmetic_and_stoichiometry_error() -> None:
    """Розбір чітко розрізняє перетитрування, арифметичну помилку та пропуск νₓ/ν_титр."""
    task_hcl = get_task_by_id("V01")  # V_eq = 17,00 мл
    # Перетитрування (+17,6%), але правильна арифметика за власним об'ємом 20,00 мл.
    ev_over = evaluate_task_submission(
        task=task_hcl,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=20.00,
        student_conc_mol_l=0.100,
    )
    assert ev_over.titration_criterion.status == "error"
    assert ev_over.titration_criterion.summary_uk == "Перетитровано"
    assert ev_over.calculation_criterion.status == "warning"
    assert "формула правильна" in ev_over.calculation_criterion.summary_uk.lower()
    assert ev_over.overall_passed is False

    # Недотитрування (-17,6%).
    ev_under = evaluate_task_submission(
        task=task_hcl,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=14.00,
        student_conc_mol_l=0.070,
    )
    assert ev_under.titration_criterion.status == "error"
    assert ev_under.titration_criterion.summary_uk == "Недотитровано"

    # Арифметична помилка при точному V_eq.
    ev_arith = evaluate_task_submission(
        task=task_hcl,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=17.00,
        student_conc_mol_l=0.120,
    )
    assert ev_arith.titration_criterion.status == "excellent"
    assert ev_arith.calculation_criterion.status == "error"
    assert ev_arith.calculation_criterion.summary_uk == "Арифметична помилка"

    # Пропущений стехіометричний множник для H₂SO₄ (V03: c_true = 0,065, без 1/2 буде 0,130).
    task_h2so4 = get_task_by_id("V03")
    ev_stoich = evaluate_task_submission(
        task=task_h2so4,
        titrant_id="NaOH",
        titrant_conc_mol_l=0.10,
        indicator_id="phenolphthalein",
        student_volume_ml=26.00,
        student_conc_mol_l=0.130,
    )
    assert ev_stoich.titration_criterion.status == "excellent"
    assert ev_stoich.calculation_criterion.status == "error"
    assert "стехіометр" in ev_stoich.calculation_criterion.summary_uk.lower()


def test_same_category_titrant_does_not_crash_and_fails_evaluation() -> None:
    """Кислота до кислоти або основа до основи не блокуються під час симуляції."""
    for task_id, wrong_titrant in (("V01", "HNO3"), ("V06", "KOH")):
        task = get_task_by_id(task_id)
        res = simulate_task_titration(task, wrong_titrant, 0.10, "phenolphthalein")
        assert len(res.volumes_ml) == 1001
        assert np.all(np.isfinite(res.ph_values))
        assert res.equivalence_points == []

        ev = evaluate_task_submission(task, wrong_titrant, 0.10, "phenolphthalein", 15.0, 0.075)
        assert ev.titrant_criterion.status == "error"
        assert ev.overall_passed is False


def test_weak_titrant_warning_for_weak_analyte() -> None:
    """Слабкий титрант до слабкого аналіту викликає зауваження щодо титранту."""
    task = get_task_by_id("V04")  # CH₃COOH
    ev = evaluate_task_submission(task, "NH3_H2O", 0.10, "phenolphthalein", 23.0, 0.092)
    assert ev.titrant_criterion.status == "warning"
    assert ev.indicator_criterion.status == "error"
    assert ev.overall_passed is False


def test_core_titration_tasks_no_streamlit() -> None:
    """core/titration_tasks.py не залежить від streamlit."""
    path = PROJECT_ROOT / "core" / "titration_tasks.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("streamlit")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("streamlit")


def test_canvas_html_task_blind_and_review_modes() -> None:
    """Ін'єкція mode=task_blind/task_review, show_chart, storage_key та student_volume_ml валідна."""
    task = get_task_by_id("V04")
    res = simulate_task_titration(task, "NaOH", 0.10, "phenolphthalein")
    node = shutil.which("node")
    expected_key = "chembench_titration_vol::V04::NaOH::0.1000::phenolphthalein::0"

    cases = (
        ("task_blind", None, False),
        ("task_blind", None, True),
        ("task_review", 24.15, True),
        ("task_review", 24.15, False),
    )
    checked_js = False
    for mode, stu_vol, show_chart in cases:
        html = render_titration_html(
            res,
            mode=mode,
            storage_key=expected_key,
            student_volume_ml=stu_vol,
            show_chart=show_chart,
        )
        assert "http://" not in html.lower()
        assert "https://" not in html.lower()
        assert "window.sessionStorage" in html

        match = re.search(r"window\.TITRATION_DATA = (\{.*?\});", html, flags=re.DOTALL)
        assert match is not None
        payload = json.loads(match.group(1))
        assert payload["mode"] == mode
        assert payload["show_chart"] is show_chart
        assert payload["storage_key"] == expected_key
        assert payload["student_volume_ml"] == stu_vol

        if node and not checked_js:
            scripts = re.findall(
                r"<script[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE
            )
            for code in scripts:
                with tempfile.NamedTemporaryFile(
                    "w", suffix=".js", encoding="utf-8", delete=False
                ) as tmp:
                    tmp.write(code)
                    tmp_path = Path(tmp.name)
                try:
                    proc = subprocess.run(
                        [node, "--check", str(tmp_path)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert proc.returncode == 0, proc.stderr
                finally:
                    tmp_path.unlink(missing_ok=True)
            checked_js = True


def test_registry_compact_titles_and_course_order() -> None:
    """Перевірка компактних назв і порядку вкладок курсу в modules/registry.py."""
    assert [int(item["order"]) for item in COURSE_MODULE_PLAN] == [1, 2, 3, 4, 5, 6, 99]
    assert [str(item["title"]) for item in COURSE_MODULE_PLAN] == [
        "Газові закони",
        "Кінетика",
        "Рівновага",
        "Титрування",
        "Осадження",
        "ОВР і елементи",
        "Про програму",
    ]

    modules = {m.id: m for m in get_registered_modules()}
    assert modules["titration"].order == 4
    assert modules["titration"].title == "Титрування"
    assert modules["titration"].icon == "🧪"
    assert modules["placeholder"].order == 99
    assert modules["placeholder"].title == "Про програму"
    assert modules["placeholder"].icon == "📚"


def test_streamlit_apptest_task_mode_full_flow() -> None:
    """Повний AppTest-сценарій режиму «Задача»: перемикач графіка до/після перевірки, рандом, повтор."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Перехід на вкладку «Титрування».
    at.button(key="nav_tab_titration").click()
    at.run()
    assert not at.exception

    # Перемикання на режим «📝 Задача».
    at.radio(key="titration_mode").set_value(MODE_TASK)
    at.run()
    assert not at.exception, f"Помилка при відкритті режиму Задача: {at.exception}"

    # До перевірки графік за замовчуванням прихований.
    assert at.toggle(key="titration_task_show_chart").value is False

    # Введення правильних даних для Варіанта № 1 (HCl, V_eq = 17,00 мл, c = 0,085 М).
    at.number_input(key="titration_task_v_stud").set_value(17.00)
    at.number_input(key="titration_task_c_stud").set_value(0.085)
    at.run()
    assert not at.exception

    # Увімкнення/вимкнення графіка до перевірки не скидає V і run_nonce.
    nonce_initial = at.session_state["titration_task_run_nonce"]
    at.toggle(key="titration_task_show_chart").set_value(True)
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_v_stud"] == pytest.approx(17.00)
    assert at.session_state["titration_task_run_nonce"] == nonce_initial

    at.toggle(key="titration_task_show_chart").set_value(False)
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_v_stud"] == pytest.approx(17.00)
    assert at.session_state["titration_task_run_nonce"] == nonce_initial

    # Увімкнення прапорця викладача «Показати обчислення за підстановкою».
    at.checkbox(key="titration_task_show_calc").set_value(True)
    at.run()
    assert not at.exception

    # Перевірка відповіді: графік автоматично відкривається.
    at.button(key="titration_task_check_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_checked"] is True
    assert at.session_state["titration_task_evaluation"].overall_status == "excellent"
    assert at.toggle(key="titration_task_show_chart").value is True

    # Після перевірки викладач може приховати й знову показати графік без скидання розбору.
    at.toggle(key="titration_task_show_chart").set_value(False)
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_checked"] is True
    assert at.session_state["titration_task_run_nonce"] == nonce_initial

    at.toggle(key="titration_task_show_chart").set_value(True)
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_checked"] is True
    assert at.session_state["titration_task_run_nonce"] == nonce_initial

    # Повторна спроба скидає стан, ховає графік і збільшує run_nonce.
    at.button(key="titration_task_retry_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_checked"] is False
    assert at.toggle(key="titration_task_show_chart").value is False
    assert at.session_state["titration_task_run_nonce"] == nonce_initial + 1

    # Випадковий зразок.
    at.button(key="titration_task_random_btn").click()
    at.run()
    assert not at.exception
    assert at.session_state["titration_task_select"] == RANDOM_TASK_OPTION
    assert at.session_state["titration_task_random"] is not None
