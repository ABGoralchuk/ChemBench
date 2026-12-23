"""Тести фіналізації релізу 1.0.0, скриптів packaging/, workflow та README."""

from __future__ import annotations

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGING_DIR = PROJECT_ROOT / "packaging"
WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "build_portable_windows.yml"
README_PATH = PROJECT_ROOT / "README.md"
EXPECTED_ICO_SIZES = {(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}


def _read_bat(name: str) -> tuple[bytes, str]:
    path = PACKAGING_DIR / name
    assert path.is_file(), f"Відсутній файл {path}"
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"{name} не повинен містити UTF-8 BOM"
    assert b"\n" not in raw.replace(b"\r\n", b""), f"{name} має містити лише CRLF"
    text = raw.decode("utf-8")
    return raw, text


def _check_bat_structure(name: str, text: str) -> None:
    lines = text.splitlines()
    assert lines[0].strip().lower() == "@echo off", f"{name}: перший рядок має бути @echo off"
    assert "chcp 65001 >nul" in text, f"{name}: відсутній chcp 65001 >nul"
    assert 'set "PYTHONUTF8=1"' in text, f"{name}: відсутній set \"PYTHONUTF8=1\""
    assert 'set "BASE_DIR=%~dp0"' in text, f"{name}: відсутній BASE_DIR=%~dp0"

    # Перевірка, що всі цільові мітки goto/call :label існують.
    defined_labels = {
        m.group(1).lower()
        for line in lines
        if (m := re.match(r"^\s*:([A-Za-z0-9_]+)\s*$", line))
    }
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.upper().startswith("REM "):
            continue
        for m in re.finditer(r"\b(?:goto|call)\s+:([A-Za-z0-9_]+)", stripped, flags=re.I):
            target = m.group(1).lower()
            assert target in defined_labels, (
                f"{name}:{lineno}: невизначена мітка :{m.group(1)}"
            )


def test_version_and_changelog_release_110() -> None:
    version = (PROJECT_ROOT / "version.txt").read_text(encoding="utf-8").strip()
    assert version == "1.1.0"

    changelog = (PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.1.0] — 2026-12-23" in changelog
    assert "## [1.0.0] — 2026-12-22" in changelog
    assert "packaging/Start_ChemBench.bat" in changelog
    assert "build_portable_windows.yml" in changelog


def test_icons_valid_for_release() -> None:
    png_path = PROJECT_ROOT / "assets" / "chembench_icon.png"
    ico_path = PROJECT_ROOT / "assets" / "chembench.ico"

    with Image.open(png_path) as png:
        assert png.format == "PNG"
        assert png.width >= 256 and png.height >= 256
    with Image.open(ico_path) as ico:
        assert ico.format == "ICO"
        sizes = set(ico.info.get("sizes", set()))
        assert EXPECTED_ICO_SIZES.issubset(sizes)


def test_about_tab_release_100_content() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    at.button(key="nav_tab_placeholder").click()
    at.run()
    assert not at.exception

    # Ізольований сайдбар без інпутів.
    assert len(at.sidebar.selectbox) == 0
    assert len(at.sidebar.number_input) == 0
    assert len(at.sidebar.slider) == 0
    assert any("1.1.0" in md.value and "ChemBench" in md.value for md in at.sidebar.markdown)

    full_text = "\n".join(
        [el.value for el in at.subheader]
        + [el.value for el in at.markdown]
        + [el.value for el in at.success]
        + [el.value for el in at.info]
    )
    assert "ChemBench v1.1.0" in full_text

    # Порядок усіх 6 реалізованих модулів.
    expected_order = [
        "Газові закони",
        "Кінетика",
        "Рівновага",
        "Титрування",
        "Осадження",
        "ОВР і елементи",
    ]
    positions = [full_text.index(name) for name in expected_order]
    assert positions == sorted(positions), f"Порушено порядок модулів: {positions}"

    assert "🔬 Демонстрація" in full_text
    assert "📝 Задача" in full_text
    assert "Автоматичні оновлення" in full_text
    assert "офлайн" in full_text.lower()
    assert "Перемикачі приховування графіків" in full_text

    # Відсутність сирих ^ і _ у видимих текстах (поза бектиками для шляхів/файлів).
    no_code = re.sub(r"`[^`]*`", "", full_text)
    assert "^" not in no_code
    assert "_" not in no_code


def test_create_shortcut_bat() -> None:
    _, text = _read_bat("Create_Shortcut.bat")
    _check_bat_structure("Create_Shortcut.bat", text)
    assert "[Environment]::GetFolderPath('Desktop')" in text
    assert "ChemBench.lnk" in text
    assert "Start_ChemBench.bat" in text
    assert "chembench.ico,0" in text
    assert "WindowStyle = 7" in text
    assert "ChemBench — Інтерактивна хімічна лабораторія" in text
    assert "--silent" in text
    assert "успішно створено" in text


def test_update_chembench_bat() -> None:
    _, text = _read_bat("Update_ChemBench.bat")
    _check_bat_structure("Update_ChemBench.bat", text)
    assert 'set "PYTHONIOENCODING=utf-8"' in text
    assert r"%BASE_DIR%\mingit\cmd\git.exe" in text
    assert "System.Net.Sockets.TcpClient" in text
    assert "github.com" in text and "443" in text and "3000" in text
    assert "Офлайн-режим: перевірку оновлень пропущено" in text
    assert "http.lowSpeedLimit=1000" in text
    assert "http.lowSpeedTime=5" in text
    assert "fetch origin main" in text
    assert "rev-list --count HEAD..origin/main" in text
    assert "pull --ff-only origin main" in text
    assert "Get-FileHash -Algorithm SHA256" in text
    assert "pip install --no-warn-script-location -r" in text
    assert "У вас встановлена найновіша версія ChemBench" in text
    assert "Оновлено до версії" in text
    assert "$env:CB_SILENT -eq '0'" in text
    assert "--silent" in text


def test_start_chembench_bat_and_port_finder() -> None:
    _, text = _read_bat("Start_ChemBench.bat")
    _check_bat_structure("Start_ChemBench.bat", text)
    assert 'set "PYTHONIOENCODING=utf-8"' in text
    assert ".first_run_done" in text
    assert 'call "%BASE_DIR%\\Create_Shortcut.bat" --silent' in text
    assert 'call "%BASE_DIR%\\Update_ChemBench.bat" --silent' in text
    assert "--no-update" in text
    assert r"%BASE_DIR%\python_embed\python.exe" in text
    assert "--server.headless" in text
    assert "--browser.gatherUsageStats" in text
    assert "--server.fileWatcherType" in text
    assert "_stcore/health" in text
    assert "msedge.exe" in text
    assert "chrome.exe" in text
    assert "--app=" in text
    assert "chembench.log" in text
    assert "Start-Process" in text and "-WindowStyle Hidden" in text

    # Перевірка реального виконання однорядника пошуку вільного порту.
    m = re.search(r'"%PY_EXE%" -c "([^"]+)" > "%PORT_TMP%"', text)
    assert m is not None, "Не знайдено Python-скрипт пошуку порту"
    snippet = m.group(1)
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    port = int(proc.stdout.strip())
    assert 8501 <= port < 8601


def test_instruction_txt_utf8_bom_crlf() -> None:
    path = PACKAGING_DIR / "ІНСТРУКЦІЯ.txt"
    assert path.is_file()
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "ІНСТРУКЦІЯ.txt має бути у UTF-8 з BOM"
    assert b"\n" not in raw.replace(b"\r\n", b""), "ІНСТРУКЦІЯ.txt має містити CRLF"
    text = raw.decode("utf-8-sig")
    assert "1.0.0" in text
    assert "Start_ChemBench.bat" in text
    assert "Робочому столі" in text
    assert "офлайн" in text.lower()
    for step in ("1)", "2)", "3)"):
        assert step in text


def test_github_actions_workflow_valid() -> None:
    assert WORKFLOW_PATH.is_file()
    raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    assert isinstance(data, dict)

    # PyYAML 1.1 може парсити ключ "on" як True.
    triggers = data.get("on", data.get(True))
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["tags"] == ["v*"]
    assert data["permissions"]["contents"] == "write"

    job = data["jobs"]["build-portable-windows"]
    assert job["runs-on"] == "windows-latest"
    assert job["env"]["PYTHONUTF8"] == "1"
    assert job["env"]["PYTHONIOENCODING"] == "utf-8"
    steps_text = "\n".join(str(step.get("run", "")) for step in job["steps"])

    for expected in (
        "python-embed.zip",
        "embed-amd64.zip",
        "import site",
        "get-pip.py",
        "requirements.txt",
        "--no-warn-script-location",
        "MinGit",
        "remote set-url origin",
        "extraheader",
        "x-access-token",
        "Start_ChemBench.bat",
        "Update_ChemBench.bat",
        "Create_Shortcut.bat",
        "ІНСТРУКЦІЯ.txt",
        "ChemBench_Portable_Win64.zip",
        "gh release create",
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8",
        "$OutputEncoding = [System.Text.Encoding]::UTF8",
        "& $pyExe -X utf8 -c $smokeCode",
        "& $pyExe -X utf8 -c $zipCode",
        'sys.stdout.reconfigure(encoding="utf-8", errors="replace")',
        "zipfile.ZipFile",
    ):
        assert expected in steps_text, f"У workflow відсутній елемент: {expected}"

    assert "Compress-Archive" not in steps_text

    uses_list = [step.get("uses") for step in job["steps"] if "uses" in step]
    assert "actions/upload-artifact@v4" in uses_list


def test_readme_ukrainian_complete() -> None:
    assert README_PATH.is_file()
    text = README_PATH.read_text(encoding="utf-8")
    assert "ChemBench" in text
    assert "1.0.0" in text
    assert "docs/MODULE_CONTRACT.md" in text
    assert "build_portable_windows.yml" in text
    for name in ("Газові закони", "Кінетика", "Рівновага", "Титрування", "Осадження", "ОВР і елементи"):
        assert name in text
    assert "pytest" in text


def test_all_core_and_module_imports_clean() -> None:
    modules_to_check = [
        "app",
        "core",
        "core.formatting",
        "core.reagents",
        "core.titration_engine",
        "core.titration_tasks",
        "core.gas_laws_engine",
        "core.gas_laws_tasks",
        "core.kinetics_engine",
        "core.kinetics_tasks",
        "core.equilibrium_engine",
        "core.equilibrium_tasks",
        "core.solubility_engine",
        "core.solubility_tasks",
        "core.redox_engine",
        "core.redox_tasks",
        "modules.registry",
        "modules.tab_placeholder",
    ]
    for mod in modules_to_check:
        importlib.import_module(mod)
