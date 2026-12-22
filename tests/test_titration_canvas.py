"""Тести для автономного HTML5 Canvas симулятора титрування."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANVAS_HTML = PROJECT_ROOT / "components" / "titration_canvas.html"


def _read_html() -> str:
    assert CANVAS_HTML.is_file(), f"Файл не знайдено: {CANVAS_HTML}"
    content = CANVAS_HTML.read_text(encoding="utf-8")
    assert len(content) > 5000, "Файл titration_canvas.html виглядає неповним."
    return content


def test_offline_no_external_urls() -> None:
    """Компонент має бути 100% офлайн без зовнішніх CDN або URL."""
    html = _read_html()
    assert "http://" not in html.lower()
    assert "https://" not in html.lower()
    assert "//cdn" not in html.lower()


def test_data_injection_contract_and_hidpi_animation() -> None:
    """Перевірка контракту window.TITRATION_DATA, HiDPI та 60 FPS requestAnimationFrame."""
    html = _read_html()
    assert "window.TITRATION_DATA" in html
    assert "devicePixelRatio" in html
    assert "requestAnimationFrame" in html
    assert "ResizeObserver" in html


def test_required_ukrainian_ui_controls() -> None:
    """Перевірка наявності всіх обов'язкових елементів керування українською мовою."""
    html = _read_html()
    required_labels = [
        "Закрито (Пауза)",
        "Повільно (краплі)",
        "Середньо",
        "Швидко (струмінь)",
        "+1 крапля (0,05 мл)",
        "+1,0 мл",
        "Швидкість мішалки",
        "Скинути експеримент",
        "Показати pH-метр",
        "Показати точку еквівалентності",
        "Об'єм титранту, мл",
    ]
    for label in required_labels:
        assert label in html, f"Відсутній обов'язковий елемент інтерфейсу: {label!r}"


def test_no_forbidden_russian_calques() -> None:
    """У HTML-симуляторі не повинно бути заборонених кальок у номенклатурі."""
    lower_html = _read_html().lower()
    forbidden = (
        "соляна",
        "азотна",
        "сірчана",
        "гідроксид натрію",
        "гідроксид калію",
        "аміак",
    )
    for word in forbidden:
        assert word not in lower_html, f"Знайдено заборонене слово: {word!r}"


def test_javascript_syntax_with_node() -> None:
    """Усі <script>-блоки повинні проходити синтаксичну перевірку node --check."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js не знайдено у системі.")

    html = _read_html()
    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    assert len(scripts) >= 2, "Очікуються щонайменше 2 блоки <script> (слот даних і логіка)."

    for idx, code in enumerate(scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [node, "--check", str(tmp_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"Помилка JS у script[{idx}]:\n{proc.stderr}"
        finally:
            tmp_path.unlink(missing_ok=True)
