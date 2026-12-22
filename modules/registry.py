"""Єдиний реєстр навчальних модулів (вкладок) платформи ChemBench.

Кожна демонстраційна тема реєструється тут як екземпляр ModuleSpec.
app.py читає лише цей реєстр і не залежить від внутрішньої реалізації тем.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from modules import equilibrium, gas_laws, kinetics, redox_galvanic, solubility, tab_placeholder, tab_titration


@dataclass(frozen=True)
class ModuleSpec:
    """Опис навчального модуля для автоматичної побудови вкладок у ChemBench."""

    id: str
    title: str
    icon: str
    order: int
    description: str
    render_fn: Callable[[], None]


# Затверджений порядок модулів курсу хімії (усі 7 компактних вкладок в 1 рядок на 1366×768).
COURSE_MODULE_PLAN: tuple[dict[str, object], ...] = (
    {"order": 1, "icon": "🎈", "title": "Газові закони", "id": "gas_laws"},
    {"order": 2, "icon": "⚡", "title": "Кінетика", "id": "kinetics"},
    {"order": 3, "icon": "⚖️", "title": "Рівновага", "id": "equilibrium"},
    {"order": 4, "icon": "🧪", "title": "Титрування", "id": "titration"},
    {"order": 5, "icon": "💎", "title": "Осадження", "id": "solubility"},
    {"order": 6, "icon": "🔋", "title": "ОВР і елементи", "id": "redox_galvanic"},
    {"order": 99, "icon": "📚", "title": "Про програму", "id": "placeholder"},
)


_MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        id="gas_laws",
        title="Газові закони",
        icon="🎈",
        order=1,
        description=(
            "Інтерактивний циліндр із поршнем і молекулами ідеального газу: "
            "закони Бойля–Маріотта, Гей-Люссака та Шарля (МОН України)."
        ),
        render_fn=gas_laws.render,
    ),
    ModuleSpec(
        id="kinetics",
        title="Кінетика",
        icon="⚡",
        order=2,
        description=(
            "Теорія зіткнень, рівняння Арреніуса, енергетичний профіль із каталізатором "
            "та кінетичні криві 0-го, 1-го і 2-го порядків."
        ),
        render_fn=kinetics.render,
    ),
    ModuleSpec(
        id="equilibrium",
        title="Рівновага",
        icon="⚖️",
        order=3,
        description=(
            "Динамічна хімічна рівновага, принцип Ле Шательє, рівняння Вант-Гоффа "
            "та порівняння Q із K для газових і водних систем."
        ),
        render_fn=equilibrium.render,
    ),
    ModuleSpec(
        id="titration",
        title="Титрування",
        icon="🧪",
        order=4,
        description=(
            "Інтерактивний лабораторний симулятор кислотно-основного титрування: "
            "точне розв'язання рівняння електронейтральності, колір індикатора, "
            "демонстрація та режим задач."
        ),
        render_fn=tab_titration.render,
    ),
    ModuleSpec(
        id="solubility",
        title="Осадження",
        icon="💎",
        order=5,
        description=(
            "Добуток розчинності (ДР), умови утворення осаду при змішуванні розчинів, "
            "ефект спільного йона та реалістична візуалізація осадження."
        ),
        render_fn=solubility.render,
    ),
    ModuleSpec(
        id="redox_galvanic",
        title="ОВР і елементи",
        icon="🔋",
        order=6,
        description=(
            "Гальванічні елементи, стандартні електродні потенціали, "
            "рівняння Нернста, сольовий місток та розрахунок енергії Гіббса."
        ),
        render_fn=redox_galvanic.render,
    ),
    ModuleSpec(
        id="placeholder",
        title="Про програму",
        icon="📚",
        order=99,
        description="Версія ChemBench, інструкція для викладача та план майбутніх модулів.",
        render_fn=tab_placeholder.render,
    ),
)


def get_registered_modules() -> list[ModuleSpec]:
    """Повертає відсортований список зареєстрованих модулів з перевіркою унікальності id."""
    seen_ids: set[str] = set()
    for spec in _MODULES:
        if spec.id in seen_ids:
            raise ValueError(f"Виявлено дублікат ідентифікатора модуля: {spec.id!r}")
        seen_ids.add(spec.id)

    return sorted(_MODULES, key=lambda spec: (spec.order, spec.id))
