"""Інтеграційні тести оболонки Streamlit, генератора іконок та CSV-експорту ChemBench."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from core.reagents import ACIDS, BASES, INDICATORS
from core.titration_engine import simulate_titration
from modules.registry import get_registered_modules
from modules.tab_titration import (
    DIRECTION_ACID_IN_FLASK,
    DIRECTION_BASE_IN_FLASK,
    PAIR_TYPES,
    build_balanced_reaction,
    build_csv_bytes,
    render_titration_html,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
EXPECTED_ICO_SIZES = {(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}


def test_icon_assets_complete() -> None:
    """Перевірка наявності SVG, PNG та багаторозмірного Windows ICO (6 розмірів)."""
    svg_path = ASSETS_DIR / "chembench_icon.svg"
    png_path = ASSETS_DIR / "chembench_icon.png"
    ico_path = ASSETS_DIR / "chembench.ico"

    assert svg_path.is_file()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "viewBox=\"0 0 512 512\"" in svg_text

    assert png_path.is_file()
    with Image.open(png_path) as png_img:
        assert png_img.width >= 256 and png_img.height >= 256

    assert ico_path.is_file()
    with Image.open(ico_path) as ico_img:
        sizes = set(ico_img.info.get("sizes", set()))
        assert EXPECTED_ICO_SIZES.issubset(sizes), f"Відсутні розміри в ICO: {sizes}"


def test_all_balanced_reactions_valid_and_clean() -> None:
    """Усі 56 комбінацій кислот та основ мають валідне збалансоване рівняння."""
    forbidden = ("соляна", "азотна", "сірчана", "гідроксид натрію", "аміак")
    count = 0
    for acid in ACIDS.values():
        for base in BASES.values():
            eq = build_balanced_reaction(acid, base)
            assert ("→" in eq) or ("⇌" in eq)
            assert acid.formula_unicode in eq
            assert base.formula_unicode in eq
            if acid.total_equivalents == 2 and base.total_equivalents == 1:
                assert f"2{base.formula_unicode}" in eq
            if acid.total_equivalents == 1 and base.total_equivalents == 2:
                assert f"2{acid.formula_unicode}" in eq
            for bad in forbidden:
                assert bad not in eq.lower()
            count += 1
    assert count == 56


def test_html_injection_all_pairs_indicators_directions() -> None:
    """Ін'єкція window.TITRATION_DATA працює для всіх 4 типів пар, індикаторів і напрямків."""
    sample_acids = {"strong": "HCl", "weak": "CH3COOH"}
    sample_bases = {"strong": "NaOH", "weak": "NH3_H2O"}
    checked_js = False
    node = shutil.which("node")

    for acid_str, base_str in PAIR_TYPES.values():
        acid_id = sample_acids[acid_str]
        base_id = sample_bases[base_str]
        for ind_id in INDICATORS:
            for acid_in_flask in (True, False):
                analyte_id, titrant_id = (
                    (acid_id, base_id) if acid_in_flask else (base_id, acid_id)
                )
                result = simulate_titration(
                    analyte_id, 25.0, 0.10, titrant_id, 0.10, ind_id
                )
                html = render_titration_html(result)

                assert "http://" not in html.lower()
                assert "https://" not in html.lower()
                assert "window.TITRATION_DATA = {" in html

                match = re.search(
                    r"window\.TITRATION_DATA = (\{.*?\});", html, flags=re.DOTALL
                )
                assert match is not None
                data = json.loads(match.group(1))
                assert len(data["volumes"]) == 1001
                assert len(data["ph"]) == 1001
                assert len(data["rgba"]) == 1001
                assert data["indicator"]["id"] == ind_id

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


def test_csv_export_utf8_bom_and_ukrainian_headers() -> None:
    """CSV-експорт має UTF-8 BOM, українські заголовки та 1001 рядок даних."""
    result = simulate_titration("HCl", 25.0, 0.10, "NaOH", 0.10, "phenolphthalein")
    raw = build_csv_bytes(result)
    assert raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 1002
    assert "Об'єм титранту, мл" in lines[0]
    assert "pH розчину" in lines[0]
    assert "0.00," in lines[1]


def test_streamlit_apptest_all_pairs_and_directions() -> None:
    """Повний smoke-тест app.py: навігація на «Титрування», 4 типи пар, напрямки та індикатори."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Виняток при старті: {at.exception}"

    # Усі зареєстровані модулі мають кнопки навігації.
    modules = get_registered_modules()
    for spec in modules:
        assert at.button(key=f"nav_tab_{spec.id}") is not None

    # Перехід на вкладку «Титрування».
    at.button(key="nav_tab_titration").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "titration"

    for pair_label in PAIR_TYPES:
        for direction in (DIRECTION_ACID_IN_FLASK, DIRECTION_BASE_IN_FLASK):
            for ind_id in INDICATORS:
                at.selectbox(key="titration_pair_type").set_value(pair_label)
                at.radio(key="titration_direction").set_value(direction)
                at.selectbox(key="titration_indicator").set_value(ind_id)
                at.run()
                assert not at.exception, (
                    f"Помилка для ({pair_label}, {direction}, {ind_id}): {at.exception}"
                )


def test_sidebar_isolation_between_modules() -> None:
    """st.sidebar завжди показує ТІЛЬКИ налаштування активного модуля."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # 1. «Газові закони» (типова активна тема)
    assert at.session_state["active_module_id"] == "gas_laws"
    sb_gas = [el.key for el in at.sidebar.selectbox] + [el.key for el in at.sidebar.number_input]
    assert "gas_laws_demo_process" in sb_gas
    assert "gas_laws_demo_n_mol" in sb_gas
    assert not any(k and k.startswith("titration_") for k in sb_gas)
    assert len(at.sidebar.slider) == 0

    # 2. Перехід на «Титрування»
    at.button(key="nav_tab_titration").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "titration"
    sb_tit = [el.key for el in at.sidebar.selectbox] + [el.key for el in at.sidebar.number_input]
    assert "titration_pair_type" in sb_tit
    assert not any(k and k.startswith("gas_laws_") for k in sb_tit)

    # 3. Перехід на «Про програму»
    at.button(key="nav_tab_placeholder").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_module_id"] == "placeholder"
    assert len(at.sidebar.selectbox) == 0
    assert len(at.sidebar.number_input) == 0
    assert len(at.sidebar.slider) == 0
    assert any("ChemBench" in md.value for md in at.sidebar.markdown)
