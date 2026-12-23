"""Тести спільної утиліти форматування та глобальних типографічних стандартів."""

from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest

from core import (
    EQUILIBRIUM_TASK_VARIANTS,
    GAS_TASK_VARIANTS,
    KINETICS_TASK_VARIANTS,
    REDOX_TASK_VARIANTS,
    SOLUBILITY_TASK_VARIANTS,
    TASK_VARIANTS,
    evaluate_equilibrium_task,
    evaluate_kinetics_task,
    evaluate_redox_task,
    evaluate_solubility_task,
    evaluate_task_submission,
    format_scientific_ua,
    to_superscript_int,
)
from core.equilibrium_engine import fmt_sci_ua as eq_fmt_sci_ua
from core.kinetics_engine import fmt_sci_ua as kin_fmt_sci_ua

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_formatting_module_has_no_streamlit_import() -> None:
    src = (ROOT / "core" / "formatting.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "streamlit" and not alias.name.startswith("streamlit.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "streamlit" and not node.module.startswith("streamlit.")


def test_to_superscript_int() -> None:
    assert to_superscript_int(-4) == "⁻⁴"
    assert to_superscript_int(8) == "⁸"
    assert to_superscript_int(0) == "⁰"
    assert to_superscript_int(-12) == "⁻¹²"
    assert to_superscript_int(23) == "²³"


@pytest.mark.parametrize(
    ("value", "sig_figs", "expected"),
    [
        (0.000716, 3, "7,16 × 10⁻⁴"),
        (7.24e-4, 3, "7,24 × 10⁻⁴"),
        (1.8e-5, 3, "1,80 × 10⁻⁵"),
        (-2.5e-6, 3, "-2,50 × 10⁻⁶"),
        (3.5e8, 3, "3,50 × 10⁸"),
        (6.022e23, 4, "6,022 × 10²³"),
        (0.0, 3, "0"),
        (0.00592, 3, "0,00592"),
        (0.0009996, 3, "0,00100"),
        (12.34, 3, "12,3"),
        (1234.0, 3, "1234"),
        (12345.0, 3, "1,23 × 10⁴"),
        (float("nan"), 3, "—"),
        (float("inf"), 3, "∞"),
        (float("-inf"), 3, "-∞"),
    ],
)
def test_format_scientific_ua(value: float, sig_figs: int, expected: str) -> None:
    result = format_scientific_ua(value, sig_figs=sig_figs)
    assert result == expected
    assert "^" not in result


def test_format_scientific_ua_invalid_sig_figs() -> None:
    with pytest.raises(ValueError):
        format_scientific_ua(1.0, sig_figs=0)


def test_engine_fmt_sci_ua_delegation() -> None:
    assert eq_fmt_sci_ua(0.000716) == "7,16 × 10⁻⁴"
    assert kin_fmt_sci_ua(0.000716) == "7,16 × 10⁻⁴"
    assert eq_fmt_sci_ua(3.5e8) == "3,50 × 10⁸"
    assert kin_fmt_sci_ua(1.8e-5) == "1,80 × 10⁻⁵"
    assert "^" not in eq_fmt_sci_ua(1e-12)
    assert "^" not in kin_fmt_sci_ua(1e12)


def test_no_raw_10_caret_in_ui_and_canvas_files() -> None:
    html_targets = list((ROOT / "modules").rglob("*.html")) + list((ROOT / "components").rglob("*.html"))
    for path in html_targets:
        text = path.read_text(encoding="utf-8")
        assert "10^" not in text, f"Знайдено сирий запис 10^ у {path}"

    # У чистому Python перевіряємо всі не-LaTeX і не-docstring рядки (у модулях
    # форматування, двигунцях і задачах).
    for path in (ROOT / "core").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstring_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                    if isinstance(node.body[0].value.value, str):
                        docstring_ids.add(id(node.body[0].value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_ids:
                val = node.value
                if "10^" not in val:
                    continue
                # Допускаємо лише LaTeX-вирази з макросами (які рендерить KaTeX).
                is_latex = any(tok in val for tok in ("\\frac", "\\exp", "\\cdot", "\\left", "\\ln", "10^{"))
                assert is_latex, f"Знайдено сирий запис 10^ поза LaTeX у {path}:{node.lineno}: {val!r}"


def test_no_raw_underscores_in_task_visible_fields() -> None:
    forbidden = ("10^", "K_c", "k_кат", "V_титр", "ν_титр")

    for task in EQUILIBRIUM_TASK_VARIANTS:
        for field in (task.title_uk, task.prompt_uk, task.quant_prompt_uk, task.target_symbol_uk, task.target_unit_uk, task.shift_explanation_uk):
            for tok in forbidden:
                assert tok not in field, f"Знайдено '{tok}' у {task.id}: {field}"
        ev = evaluate_equilibrium_task(task, task.expected_shift, task.expected_value)
        for detail in (ev.overall_summary_uk, ev.shift_criterion.detail_uk, ev.calculation_criterion.detail_uk):
            for tok in forbidden:
                assert tok not in detail, f"Знайдено '{tok}' у фідбеку {task.id}: {detail}"

    for task in KINETICS_TASK_VARIANTS:
        for field in (task.title_uk, task.prompt_uk, task.target_symbol_uk, task.target_unit_uk):
            for tok in forbidden:
                assert tok not in field, f"Знайдено '{tok}' у {task.id}: {field}"
        ev = evaluate_kinetics_task(task, task.category, task.expected_answer)
        for detail in (ev.overall_summary_uk, ev.method_criterion.detail_uk, ev.units_criterion.detail_uk, ev.accuracy_criterion.detail_uk):
            for tok in forbidden:
                assert tok not in detail, f"Знайдено '{tok}' у фідбеку {task.id}: {detail}"

    for task in GAS_TASK_VARIANTS:
        for field in (task.title_uk, task.prompt_uk, task.target_symbol_uk, task.target_unit_uk):
            for tok in forbidden:
                assert tok not in field, f"Знайдено '{tok}' у {task.id}: {field}"

    for task in SOLUBILITY_TASK_VARIANTS:
        for field in (task.title_uk, task.prompt_uk, task.target_symbol_uk, task.target_unit_uk):
            for tok in ("10^", "K_sp", "K_c", "k_кат", "V_титр", "ν_титр"):
                assert tok not in field, f"Знайдено '{tok}' у {task.id}: {field}"
        ev = evaluate_solubility_task(task, task.expected_value, predicted_precipitate=task.expected_precipitate)
        for detail in (ev.overall_summary_uk, ev.primary_criterion.detail_uk, ev.calculation_criterion.detail_uk):
            for tok in ("10^", "K_sp", "K_c", "k_кат", "V_титр", "ν_титр"):
                assert tok not in detail, f"Знайдено '{tok}' у фідбеку {task.id}: {detail}"

    for task in REDOX_TASK_VARIANTS:
        for field in (task.title_uk, task.prompt_uk):
            for tok in ("10^", "E_anode", "E_cathode", "K_sp", "K_c"):
                assert tok not in field, f"Знайдено '{tok}' у {task.id}: {field}"
        ev = evaluate_redox_task(task, task.expected_anode_side, task.expected_emf_v)
        for detail in (ev.overall_summary_uk, ev.anode_criterion.detail_uk, ev.emf_criterion.detail_uk):
            for tok in ("10^", "E_anode", "E_cathode", "K_sp", "K_c"):
                assert tok not in detail, f"Знайдено '{tok}' у фідбеку {task.id}: {detail}"

    from core.reagents import REAGENTS as _REAGENTS

    for task in TASK_VARIANTS:
        for tok in forbidden:
            assert tok not in task.instruction_uk, f"Знайдено '{tok}' в інструкції {task.id}: {task.instruction_uk}"
        analyte = _REAGENTS[task.analyte_id]
        titrant = "NaOH" if analyte.category == "acid" else "HCl"
        # Перевіряємо фідбек з відсутнім об'ємом, неправильним стехіометричним множником і арифметичною помилкою.
        ev_zero = evaluate_task_submission(
            task=task,
            titrant_id=titrant,
            titrant_conc_mol_l=0.10,
            indicator_id="phenolphthalein",
            student_volume_ml=0.0,
            student_conc_mol_l=0.10,
        )
        v_eq = (analyte.total_equivalents * task.true_conc_mol_l * task.analyte_volume_ml) / 0.10
        ev_err = evaluate_task_submission(
            task=task,
            titrant_id=titrant,
            titrant_conc_mol_l=0.10,
            indicator_id="phenolphthalein",
            student_volume_ml=v_eq,
            student_conc_mol_l=(0.10 * v_eq) / task.analyte_volume_ml,
        )
        for ev in (ev_zero, ev_err):
            for crit in (ev.titrant_criterion, ev.indicator_criterion, ev.titration_criterion, ev.calculation_criterion):
                for tok in forbidden:
                    assert tok not in crit.detail_uk, f"Знайдено '{tok}' у фідбеку {task.id}: {crit.detail_uk}"


def test_app_css_header_toolbar_metrics_and_katex() -> None:
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")

    # Великий бренд і підзаголовок
    brand_match = re.search(r"\.chembench-brand\s*\{[^}]*font-size:\s*([0-9.]+)rem", app_src)
    assert brand_match is not None
    assert float(brand_match.group(1)) >= 1.75
    assert "font-weight: 800;" in app_src

    sub_match = re.search(r"\.chembench-sub\s*\{[^}]*font-size:\s*([0-9.]+)rem", app_src)
    assert sub_match is not None
    assert float(sub_match.group(1)) >= 1.0

    # Приховування Deploy / тулбару, збереження кнопки сайдбара
    for selector in (
        '[data-testid="stDeployButton"]',
        '[data-testid="stAppDeployButton"]',
        '[data-testid="stToolbarActions"]',
        '[data-testid="stMainMenu"]',
        '#MainMenu',
    ):
        assert selector in app_src

    assert '[data-testid="stSidebarCollapsedControl"]' in app_src

    # Глобальні стилі метрик і LaTeX
    metric_val_match = re.search(r'\[data-testid="stMetricValue"\][^{]*\{[^}]*font-size:\s*(\d+)px', app_src)
    assert metric_val_match is not None
    assert 20 <= int(metric_val_match.group(1)) <= 22

    assert '[data-testid="stMetricLabel"]' in app_src
    assert ".katex-display" in app_src
    assert "font-size: 0.95em" in app_src


def test_equilibrium_tab_and_canvas_polish() -> None:
    tab_src = (ROOT / "modules" / "equilibrium" / "tab_equilibrium.py").read_text(encoding="utf-8")
    assert "K_c (" not in tab_src
    assert "Константа K (початкова)" in tab_src
    assert "Константа K (після впливу)" in tab_src

    canvas_src = (ROOT / "modules" / "equilibrium" / "equilibrium_canvas.html").read_text(encoding="utf-8")
    assert "toSuperscript" in canvas_src
    assert "10^" not in canvas_src

    if shutil.which("node"):
        script_match = re.search(r"<script>(.*)</script>", canvas_src, flags=re.S)
        assert script_match is not None
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(script_match.group(1))
            js_path = tf.name
        try:
            proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"Помилка JS у equilibrium_canvas.html: {proc.stderr}"
        finally:
            pathlib.Path(js_path).unlink(missing_ok=True)
