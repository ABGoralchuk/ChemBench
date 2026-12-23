"""Unit-тести для точного хімічного ядра та реєстру модулів ChemBench."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from core.reagents import ACIDS, BASES, INDICATORS, KW_25C, REAGENTS
from core.titration_engine import (
    calculate_indicator_color,
    charge_balance_residual,
    ph_at_volume,
    simulate_titration,
    solve_ph,
)
from modules.registry import get_registered_modules

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_strong_acid_strong_base_hcl_naoh() -> None:
    """25 мл 0,1 M HCl + 0,1 M NaOH: V_eq = 25,0 мл, pH_eq = 7,00 (±0,02)."""
    result = simulate_titration("HCl", 25.0, 0.1, "NaOH", 0.1, "phenolphthalein")
    eq = result.equivalence_points[0]

    assert eq.volume_ml == pytest.approx(25.0, abs=1e-9)
    assert eq.ph == pytest.approx(7.00, abs=0.02)
    assert result.initial_ph == pytest.approx(1.00, abs=0.01)
    assert eq.in_range is True
    assert result.indicator_assessment.status == "optimal"


def test_weak_acid_strong_base_ch3cooh_naoh() -> None:
    """25 мл 0,1 M CH₃COOH + 0,1 M NaOH: V_eq = 25,0 мл, pH_eq ≈ 8,72, pH₀ ≈ 2,88."""
    result = simulate_titration("CH3COOH", 25.0, 0.1, "NaOH", 0.1, "phenolphthalein")
    eq = result.equivalence_points[0]

    assert eq.volume_ml == pytest.approx(25.0, abs=1e-9)
    assert eq.ph == pytest.approx(8.72, abs=0.05)
    assert result.initial_ph == pytest.approx(2.88, abs=0.02)

    # У точці напівеквівалентності (12,5 мл) pH ≈ pKa = 4,76.
    ph_half = ph_at_volume(
        ACIDS["CH3COOH"], 25.0, 0.1, BASES["NaOH"], 0.1, 12.5
    )
    assert ph_half == pytest.approx(4.76, abs=0.05)


def test_weak_base_strong_acid_nh3_hcl() -> None:
    """25 мл 0,1 M NH₃·H₂O + 0,1 M HCl: V_eq = 25,0 мл, pH_eq ≈ 5,28."""
    result = simulate_titration("NH3_H2O", 25.0, 0.1, "HCl", 0.1, "methyl_orange")
    eq = result.equivalence_points[0]

    assert eq.volume_ml == pytest.approx(25.0, abs=1e-9)
    assert eq.ph == pytest.approx(5.28, abs=0.05)
    assert result.initial_ph == pytest.approx(11.13, abs=0.05)
    assert result.indicator_assessment.status in ("optimal", "acceptable")


def test_weak_acid_weak_base_smooth_curve_and_warning() -> None:
    """Слабка кислота + слабка основа: плавна крива без розривів і NaN."""
    result = simulate_titration("CH3COOH", 25.0, 0.1, "NH3_H2O", 0.1, "phenolphthalein")

    assert len(result.volumes_ml) == 1001
    assert result.volumes_ml[0] == pytest.approx(0.0, abs=1e-9)
    assert result.volumes_ml[-1] == pytest.approx(50.0, abs=1e-9)
    assert np.all(np.isfinite(result.ph_values))

    diffs = np.diff(result.ph_values)
    assert np.all(diffs > 0.0)
    assert float(np.max(np.abs(diffs))) < 0.25

    assert result.indicator_assessment.status == "unsuitable"
    assert "слабкої" in result.indicator_assessment.message_uk.lower()


def test_sulfuric_acid_second_dissociation_exact() -> None:
    """Для H₂SO₄ враховується сильний 1-й ступінь і pKa2 = 1,99 (не грубе 2·c)."""
    result = simulate_titration("H2SO4", 12.5, 0.1, "NaOH", 0.1, "phenolphthalein")
    eq = result.equivalence_points[0]

    assert eq.volume_ml == pytest.approx(25.0, abs=1e-9)
    # У точці еквівалентності утворюється ≈0,0333 M Na₂SO₄; через слабкий гідроліз
    # SO₄²⁻ (pKb = 14,00 - 1,99 = 12,01) точний pH ≈ 7,31 (слабколужне середовище).
    assert eq.ph == pytest.approx(7.31, abs=0.02)

    # Для 0,1 M H₂SO₄ при Ka2 = 10^(-1,99) = 0,010233:
    # [H⁺] = 0,1 + x, x(0,1 + x)/(0,1 - x) = Ka2 ⇒ [H⁺] ≈ 0,10861 M, pH ≈ 0,964
    # (а не спрощене -log10(0,2) ≈ 0,70 і не -log10(0,1) = 1,00).
    ph_initial = solve_ph(ACIDS["H2SO4"], 0.1, BASES["NaOH"], 0.0)
    assert ph_initial == pytest.approx(0.964, abs=0.01)


def test_all_four_combinations_and_both_directions() -> None:
    """Перевірка всіх 4 комбінацій сили та обох напрямків титрування."""
    cases = [
        ("HCl", "NaOH", True),
        ("CH3COOH", "KOH", True),
        ("HNO3", "NH3_H2O", True),
        ("HCOOH", "CH3NH2", True),
        ("NaOH", "HCl", False),
        ("NH3_H2O", "HNO3", False),
        ("KOH", "HF", False),
        ("C5H5N", "C6H5COOH", False),
    ]
    for analyte_id, titrant_id, increasing in cases:
        result = simulate_titration(
            analyte_id, 25.0, 0.1, titrant_id, 0.1, "phenolphthalein"
        )
        assert np.all(np.isfinite(result.ph_values))
        diffs = np.diff(result.ph_values)
        if increasing:
            assert np.all(diffs >= -1e-9)
        else:
            assert np.all(diffs <= 1e-9)

        # Перевірка нев'язки зарядового балансу у точці еквівалентності.
        eq = result.equivalence_points[0]
        v_total = 25.0 + eq.volume_ml
        c_an = 0.1 * 25.0 / v_total
        c_ti = 0.1 * eq.volume_ml / v_total
        analyte = REAGENTS[analyte_id]
        titrant = REAGENTS[titrant_id]
        if analyte.category == "acid":
            res = charge_balance_residual(eq.ph, analyte, c_an, titrant, c_ti, KW_25C)
        else:
            res = charge_balance_residual(eq.ph, titrant, c_ti, analyte, c_an, KW_25C)
        assert abs(res) < 1e-10


def test_indicator_colors_realistic() -> None:
    """Перевірка фізично коректних RGBA-кольорів фенолфталеїну та метилоранжу."""
    ph_ind = INDICATORS["phenolphthalein"]
    mo_ind = INDICATORS["methyl_orange"]

    # Фенолфталеїн: прозорий у кислому/нейтральному, рожевий при 8,4, малиновий при 10,0+.
    c_acid = calculate_indicator_color(5.0, ph_ind)
    c_faint = calculate_indicator_color(8.4, ph_ind)
    c_strong = calculate_indicator_color(10.5, ph_ind)

    assert c_acid.a < 0.20
    assert c_acid.a < c_faint.a < c_strong.a
    assert c_strong.r > 180 and c_strong.b > 80 and c_strong.g < 80

    # Метиловий оранжевий: червоний → оранжевий → жовтий.
    mo_acid = calculate_indicator_color(2.0, mo_ind)
    mo_mid = calculate_indicator_color(3.7, mo_ind)
    mo_base = calculate_indicator_color(6.0, mo_ind)

    assert mo_acid.r > 200 and mo_acid.g < 60
    assert mo_mid.r > 200 and 90 < mo_mid.g < 160
    assert mo_base.r > 220 and mo_base.g > 180


def test_indicator_assessment_recommendations() -> None:
    """Оцінка придатності індикаторів відповідає теорії титрування."""
    # CH₃COOH + NaOH: фенолфталеїн підходить, метиловий оранжевий — ні.
    res_ph = simulate_titration("CH3COOH", 25.0, 0.1, "NaOH", 0.1, "phenolphthalein")
    res_mo = simulate_titration("CH3COOH", 25.0, 0.1, "NaOH", 0.1, "methyl_orange")
    assert res_ph.indicator_assessment.status in ("optimal", "acceptable")
    assert res_mo.indicator_assessment.status == "unsuitable"

    # NH₃·H₂O + HCl: метиловий оранжевий підходить, фенолфталеїн — ні.
    res_nh3_mo = simulate_titration("NH3_H2O", 25.0, 0.1, "HCl", 0.1, "methyl_orange")
    res_nh3_ph = simulate_titration("NH3_H2O", 25.0, 0.1, "HCl", 0.1, "phenolphthalein")
    assert res_nh3_mo.indicator_assessment.status in ("optimal", "acceptable")
    assert res_nh3_ph.indicator_assessment.status == "unsuitable"


def test_validation_errors() -> None:
    """Некоректні комбінації та від'ємні параметри викликають ValueError."""
    with pytest.raises(ValueError):
        simulate_titration("HCl", 25.0, 0.1, "HNO3", 0.1, "phenolphthalein")
    with pytest.raises(ValueError):
        simulate_titration("NaOH", 25.0, 0.1, "KOH", 0.1, "phenolphthalein")
    with pytest.raises(ValueError):
        simulate_titration("HCl", -10.0, 0.1, "NaOH", 0.1, "phenolphthalein")
    with pytest.raises(ValueError):
        simulate_titration("HCl", 25.0, 0.0, "NaOH", 0.1, "phenolphthalein")
    with pytest.raises(ValueError):
        simulate_titration("HCl", 25.0, 0.1, "NaOH", -0.1, "phenolphthalein")


def test_core_has_no_streamlit_dependency() -> None:
    """Модулі в core/ не повинні імпортувати streamlit."""
    for path in (PROJECT_ROOT / "core").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), path.name


def test_ukrainian_nomenclature_and_registry() -> None:
    """Перевірка відсутності заборонених кальок і коректності реєстру модулів."""
    forbidden = ("соляна", "азотна", "сірчана", "гідроксид натрію", "гідроксид калію", "аміак")
    for reagent in REAGENTS.values():
        lower_text = f"{reagent.name_uk} {reagent.description_uk}".lower()
        for bad in forbidden:
            assert bad not in lower_text, f"Знайдено '{bad}' у {reagent.id}"

    modules = get_registered_modules()
    assert len(modules) >= 2
    assert "titration" in {m.id for m in modules}
    assert [m.order for m in modules] == sorted(m.order for m in modules)
    assert len({m.id for m in modules}) == len(modules)


def test_oxalic_acid_two_equivalence_points() -> None:
    """20 мл 0,05 М H₂C₂O₄ + 0,10 М NaOH: V_екв1 = 10,0, V_екв2 = 20,0, pH_екв2 ≈ 8,4 (±0,15)."""
    result = simulate_titration("H2C2O4", 20.0, 0.05, "NaOH", 0.10, "phenolphthalein")

    assert len(result.equivalence_points) == 2
    eq1, eq2 = result.equivalence_points
    assert eq1.step == 1 and eq1.volume_ml == pytest.approx(10.0, abs=1e-9)
    assert eq2.step == 2 and eq2.volume_ml == pytest.approx(20.0, abs=1e-9)
    assert eq2.ph == pytest.approx(8.4, abs=0.15)
    assert result.v_eq == pytest.approx(20.0, abs=1e-9)
    assert result.ph_eq == pytest.approx(eq2.ph, abs=1e-9)
    assert result.indicator_assessment.status == "optimal"

    # Перевірка зарядового балансу в обох точках еквівалентності.
    for eq in result.equivalence_points:
        vt = 20.0 + eq.volume_ml
        res = charge_balance_residual(
            eq.ph, ACIDS["H2C2O4"], 0.05 * 20.0 / vt, BASES["NaOH"], 0.10 * eq.volume_ml / vt, KW_25C
        )
        assert abs(res) < 1e-10


def test_sodium_carbonate_two_equivalence_points() -> None:
    """20 мл 0,05 М Na₂CO₃ + 0,10 М HCl: pH₀ ≈ 11,5, V₁ = 10,0 (8,34), V₂ = 20,0 (3,9)."""
    res_mo = simulate_titration("Na2CO3", 20.0, 0.05, "HCl", 0.10, "methyl_orange")
    assert res_mo.initial_ph == pytest.approx(11.5, abs=0.10)
    assert len(res_mo.equivalence_points) == 2
    eq1, eq2 = res_mo.equivalence_points
    assert eq1.volume_ml == pytest.approx(10.0, abs=1e-9)
    assert eq1.ph == pytest.approx(8.34, abs=0.10)
    assert eq2.volume_ml == pytest.approx(20.0, abs=1e-9)
    assert eq2.ph == pytest.approx(3.9, abs=0.15)
    assert res_mo.indicator_assessment.status == "optimal"
    assert "2-гу" in res_mo.indicator_assessment.message_uk

    res_ph = simulate_titration("Na2CO3", 20.0, 0.05, "HCl", 0.10, "phenolphthalein")
    assert res_ph.indicator_assessment.status == "acceptable"
    assert "1-шу" in res_ph.indicator_assessment.message_uk

    res_mr = simulate_titration("Na2CO3", 20.0, 0.05, "HCl", 0.10, "methyl_red")
    res_btb = simulate_titration("Na2CO3", 20.0, 0.05, "HCl", 0.10, "bromothymol_blue")
    assert res_mr.indicator_assessment.status == "unsuitable"
    assert res_btb.indicator_assessment.status == "unsuitable"

    for eq in res_mo.equivalence_points:
        vt = 20.0 + eq.volume_ml
        res = charge_balance_residual(
            eq.ph, ACIDS["HCl"], 0.10 * eq.volume_ml / vt, BASES["Na2CO3"], 0.05 * 20.0 / vt, KW_25C
        )
        assert abs(res) < 1e-10


def test_sodium_bicarbonate_exact_curve() -> None:
    """25 мл 0,10 М NaHCO₃ + 0,10 М HCl: pH₀ ≈ 8,34 (±0,10), V_екв = 25,0 (pH ≈ 3,83 ±0,15)."""
    result = simulate_titration("NaHCO3", 25.0, 0.10, "HCl", 0.10, "methyl_orange")
    assert result.initial_ph == pytest.approx(8.34, abs=0.10)
    assert len(result.equivalence_points) == 1
    eq = result.equivalence_points[0]
    assert eq.volume_ml == pytest.approx(25.0, abs=1e-9)
    assert eq.ph == pytest.approx(3.83, abs=0.15)
    assert result.indicator_assessment.status == "optimal"

    vt = 25.0 + eq.volume_ml
    res = charge_balance_residual(
        eq.ph, ACIDS["HCl"], 0.10 * eq.volume_ml / vt, BASES["NaHCO3"], 0.10 * 25.0 / vt, KW_25C
    )
    assert abs(res) < 1e-10

    assert simulate_titration("NaHCO3", 25.0, 0.10, "HCl", 0.10, "methyl_red").indicator_assessment.status == "acceptable"
    assert simulate_titration("NaHCO3", 25.0, 0.10, "HCl", 0.10, "phenolphthalein").indicator_assessment.status == "unsuitable"


def test_new_indicators_three_point_colors() -> None:
    """Бромтимоловий синій: жовтий (5,0) → зелений (7,0) → синій (9,0); метиловий червоний."""
    btb = INDICATORS["bromothymol_blue"]
    c_acid = calculate_indicator_color(5.0, btb)
    c_neutral = calculate_indicator_color(7.0, btb)
    c_base = calculate_indicator_color(9.0, btb)

    assert c_acid.r > 200 and c_acid.g > 180 and c_acid.b < 60
    assert c_neutral.g > c_neutral.r and c_neutral.g > c_neutral.b
    assert c_base.b > 180 and c_base.b > c_base.g and c_base.g > c_base.r

    mr = INDICATORS["methyl_red"]
    mr_acid = calculate_indicator_color(3.0, mr)
    mr_mid = calculate_indicator_color(5.1, mr)
    mr_base = calculate_indicator_color(7.5, mr)

    assert mr_acid.r > 200 and mr_acid.g < 70
    assert mr_mid.r > 220 and 110 < mr_mid.g < 160
    assert mr_base.r > 220 and mr_base.g > 185 and mr_base.b < 60


def test_new_indicators_assessments() -> None:
    """Бромтимоловий синій для HCl+NaOH та метиловий червоний для NH₃·H₂O+HCl."""
    res_strong = simulate_titration("HCl", 25.0, 0.10, "NaOH", 0.10, "bromothymol_blue")
    assert res_strong.indicator_assessment.status == "optimal"
    assert "бромтимоловий синій" in res_strong.indicator_assessment.message_uk.lower()

    res_nh3_mr = simulate_titration("NH3_H2O", 25.0, 0.10, "HCl", 0.10, "methyl_red")
    assert res_nh3_mr.indicator_assessment.status == "optimal"
    assert "метиловий червоний" in res_nh3_mr.indicator_assessment.message_uk.lower()

    res_nh3_btb = simulate_titration("NH3_H2O", 25.0, 0.10, "HCl", 0.10, "bromothymol_blue")
    assert res_nh3_btb.indicator_assessment.status == "unsuitable"
