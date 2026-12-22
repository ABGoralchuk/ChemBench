#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "Помилка: не знайдено Python (.venv/bin/python або python3)."
  read -r -p "Натисніть Enter, щоб закрити вікно..." _
  exit 1
fi

echo "============================================================"
echo "  ChemBench — запуск локального тестування (macOS)"
echo "============================================================"
echo "Інтерпретатор: $PYTHON_BIN"

if ! "$PYTHON_BIN" -c "import streamlit" >/dev/null 2>&1; then
  echo "Помилка: пакет streamlit не знайдено для $PYTHON_BIN."
  echo "Установіть залежності командою: $PYTHON_BIN -m pip install -r requirements.txt"
  read -r -p "Натисніть Enter, щоб закрити вікно..." _
  exit 1
fi

echo "Запускаємо застосунок ChemBench у браузері..."
echo "Щоб зупинити програму, натисніть Ctrl+C у цьому вікні."
echo ""

"$PYTHON_BIN" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
EXIT_CODE=$?

if [ "$EXIT_CODE" -ne 0 ] && [ "$EXIT_CODE" -ne 130 ]; then
  echo ""
  echo "Помилка: ChemBench завершився з кодом $EXIT_CODE."
  read -r -p "Натисніть Enter, щоб закрити вікно..." _
fi

exit "$EXIT_CODE"
