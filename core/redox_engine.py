"""Електрохімічне ядро модуля «🔋 ОВР і елементи» для ChemBench.

Модель базується на точному рівнянні Нернста та термодинамічному зв'язку
між ЕРС гальванічного елемента й зміною енергії Гіббса:

    E = E° + (R · T / (z · F)) · ln(a(окиснена форма) / a(відновлена форма))
    ℰ = E(катода) − E(анода) ≥ 0
    ΔG = −n · F · ℰ / 1000

Усі стандартні електродні потенціали E° наведено при 298,15 К (25,0 °C)
та активностях 1,00 моль/л (p(H₂) = 1 бар) із посиланням на
CRC Handbook of Chemistry and Physics (104th ed.) та рекомендації IUPAC.
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from core.formatting import format_scientific_ua

# Фізичні сталі (точне визначення SI 2019 / CODATA 2018 / IUPAC Green Book).
R_J_MOL_K: float = 8.314462618      # Дж/(моль·К)
FARADAY_C_MOL: float = 96485.33212  # Кл/моль
KELVIN_OFFSET: float = 273.15
T_STD_K: float = 298.15             # 25,00 °C

AnodeSide = Literal["left", "right", "none"]


@dataclass(frozen=True)
class HalfCellSpec:
    """Довідниковий опис електродної пари (напівелемента) при 25 °C."""

    id: str
    couple_unicode: str
    name_uk: str
    metal_formula: str
    ion_formula: str
    e_std_v: float          # E° при 298,15 К (В)
    electrons_z: int        # z у напівреакції відновлення
    ion_stoich: int         # показник степеня концентрації йона під ln (2 для H⁺!)
    is_hydrogen: bool
    metal_hex: str
    metal_highlight_hex: str
    solution_rgb: tuple[int, int, int]
    solution_max_alpha: float
    solution_desc_uk: str
    metal_desc_uk: str
    reduction_latex: str
    iupac_left_formula: str
    iupac_right_formula: str


# Довідникова таблиця 8 напівелементів при 298,15 К (25 °C).
# Джерела: CRC Handbook of Chemistry and Physics (104th ed.), IUPAC Gold Book.
HALF_CELLS: dict[str, HalfCellSpec] = {
    "Mg": HalfCellSpec(
        id="Mg",
        couple_unicode="Mg²⁺ / Mg",
        name_uk="магній",
        metal_formula="Mg",
        ion_formula="Mg²⁺",
        e_std_v=-2.37,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#cbd5e1",
        metal_highlight_hex="#f1f5f9",
        solution_rgb=(215, 232, 248),
        solution_max_alpha=0.45,
        solution_desc_uk="безбарвний розчин",
        metal_desc_uk="сріблясто-сірий метал",
        reduction_latex=r"\text{Mg}^{2+} + 2e^- \rightleftharpoons \text{Mg}",
        iupac_left_formula="Mg | Mg²⁺",
        iupac_right_formula="Mg²⁺ | Mg",
    ),
    "Zn": HalfCellSpec(
        id="Zn",
        couple_unicode="Zn²⁺ / Zn",
        name_uk="цинк",
        metal_formula="Zn",
        ion_formula="Zn²⁺",
        e_std_v=-0.76,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#8ea0b2",
        metal_highlight_hex="#cbd5e1",
        solution_rgb=(214, 231, 247),
        solution_max_alpha=0.46,
        solution_desc_uk="безбарвний розчин",
        metal_desc_uk="сіро-блакитний метал",
        reduction_latex=r"\text{Zn}^{2+} + 2e^- \rightleftharpoons \text{Zn}",
        iupac_left_formula="Zn | Zn²⁺",
        iupac_right_formula="Zn²⁺ | Zn",
    ),
    "Fe": HalfCellSpec(
        id="Fe",
        couple_unicode="Fe²⁺ / Fe",
        name_uk="ферум(II)",
        metal_formula="Fe",
        ion_formula="Fe²⁺",
        e_std_v=-0.44,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#64748b",
        metal_highlight_hex="#94a3b8",
        solution_rgb=(134, 239, 172),
        solution_max_alpha=0.58,
        solution_desc_uk="блідо-зелений розчин",
        metal_desc_uk="темно-сірий метал",
        reduction_latex=r"\text{Fe}^{2+} + 2e^- \rightleftharpoons \text{Fe}",
        iupac_left_formula="Fe | Fe²⁺",
        iupac_right_formula="Fe²⁺ | Fe",
    ),
    "Ni": HalfCellSpec(
        id="Ni",
        couple_unicode="Ni²⁺ / Ni",
        name_uk="нікель(II)",
        metal_formula="Ni",
        ion_formula="Ni²⁺",
        e_std_v=-0.26,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#b4bcc4",
        metal_highlight_hex="#e2e8f0",
        solution_rgb=(16, 185, 129),
        solution_max_alpha=0.62,
        solution_desc_uk="смарагдово-зелений розчин",
        metal_desc_uk="сріблястий метал",
        reduction_latex=r"\text{Ni}^{2+} + 2e^- \rightleftharpoons \text{Ni}",
        iupac_left_formula="Ni | Ni²⁺",
        iupac_right_formula="Ni²⁺ | Ni",
    ),
    "Pb": HalfCellSpec(
        id="Pb",
        couple_unicode="Pb²⁺ / Pb",
        name_uk="плюмбум(II)",
        metal_formula="Pb",
        ion_formula="Pb²⁺",
        e_std_v=-0.13,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#596573",
        metal_highlight_hex="#8b97a6",
        solution_rgb=(218, 232, 246),
        solution_max_alpha=0.46,
        solution_desc_uk="безбарвний розчин",
        metal_desc_uk="свинцево-сірий метал",
        reduction_latex=r"\text{Pb}^{2+} + 2e^- \rightleftharpoons \text{Pb}",
        iupac_left_formula="Pb | Pb²⁺",
        iupac_right_formula="Pb²⁺ | Pb",
    ),
    "H2": HalfCellSpec(
        id="H2",
        couple_unicode="2H⁺ / H₂ (Pt)",
        name_uk="стандартний водневий електрод",
        metal_formula="Pt",
        ion_formula="H⁺",
        e_std_v=0.00,  # 25 °C, визначення IUPAC (p(H₂) = 1 бар)
        electrons_z=2,
        ion_stoich=2,
        is_hydrogen=True,
        metal_hex="#d4dbe3",
        metal_highlight_hex="#ffffff",
        solution_rgb=(214, 233, 249),
        solution_max_alpha=0.44,
        solution_desc_uk="безбарвний розчин кислоти",
        metal_desc_uk="платиновий електрод у потоці H₂ (1 бар)",
        reduction_latex=r"2\text{H}^+ + 2e^- \rightleftharpoons \text{H}_2\uparrow",
        iupac_left_formula="Pt, H₂ (1 бар) | H⁺",
        iupac_right_formula="H⁺ | H₂ (1 бар), Pt",
    ),
    "Cu": HalfCellSpec(
        id="Cu",
        couple_unicode="Cu²⁺ / Cu",
        name_uk="купрум(II)",
        metal_formula="Cu",
        ion_formula="Cu²⁺",
        e_std_v=0.34,  # 25 °C, CRC Handbook
        electrons_z=2,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#b45309",
        metal_highlight_hex="#ea8c41",
        solution_rgb=(29, 134, 224),
        solution_max_alpha=0.72,
        solution_desc_uk="блакитно-синій розчин",
        metal_desc_uk="мідно-рудий метал",
        reduction_latex=r"\text{Cu}^{2+} + 2e^- \rightleftharpoons \text{Cu}",
        iupac_left_formula="Cu | Cu²⁺",
        iupac_right_formula="Cu²⁺ | Cu",
    ),
    "Ag": HalfCellSpec(
        id="Ag",
        couple_unicode="Ag⁺ / Ag",
        name_uk="аргентум(I)",
        metal_formula="Ag",
        ion_formula="Ag⁺",
        e_std_v=0.80,  # 25 °C, CRC Handbook
        electrons_z=1,
        ion_stoich=1,
        is_hydrogen=False,
        metal_hex="#d6dde5",
        metal_highlight_hex="#ffffff",
        solution_rgb=(218, 234, 248),
        solution_max_alpha=0.45,
        solution_desc_uk="безбарвний розчин",
        metal_desc_uk="яскраво-сріблястий метал",
        reduction_latex=r"\text{Ag}^+ + e^- \rightleftharpoons \text{Ag}",
        iupac_left_formula="Ag | Ag⁺",
        iupac_right_formula="Ag⁺ | Ag",
    ),
}

HALF_CELL_ORDER_LIST: tuple[str, ...] = ("Mg", "Zn", "Fe", "Ni", "Pb", "H2", "Cu", "Ag")


@dataclass(frozen=True)
class GalvanicCellResult:
    """Повний розрахунок гальванічного елемента за рівнянням Нернста."""

    left_cell: HalfCellSpec
    left_conc_mol_l: float
    left_e_v: float
    right_cell: HalfCellSpec
    right_conc_mol_l: float
    right_e_v: float
    temp_c: float
    temp_k: float
    anode_side: AnodeSide
    anode_cell: HalfCellSpec
    anode_conc_mol_l: float
    e_anode_v: float
    cathode_cell: HalfCellSpec
    cathode_conc_mol_l: float
    e_cathode_v: float
    emf_v: float
    emf_std_v: float
    n_electrons: int
    delta_g_kj_mol: float
    is_equilibrium: bool
    is_concentration_cell: bool
    anode_half_eq_unicode: str
    cathode_half_eq_unicode: str
    overall_eq_unicode: str
    cell_notation_iupac: str


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для українського інтерфейсу."""
    text = f"{value:.{digits}f}".replace(".", ",")
    if value < 0 and not text.startswith("−"):
        text = "−" + text[1:]
    return text


def fmt_signed_v(value: float, digits: int = 2) -> str:
    """Форматує електродний потенціал зі знаком (+ / −) та десятковою комою."""
    if abs(value) < 0.5 * (10.0 ** (-digits)):
        return fmt_ua(0.0, digits) + " В"
    sign = "+" if value > 0 else "−"
    return f"{sign}{abs(value):.{digits}f}".replace(".", ",") + " В"


def get_half_cell(cell_id: str) -> HalfCellSpec:
    """Повертає специфікацію напівелемента за ідентифікатором."""
    if cell_id not in HALF_CELLS:
        raise KeyError(f"Невідомий напівелемент: {cell_id!r}")
    return HALF_CELLS[cell_id]


def celsius_to_kelvin(temp_c: float) -> float:
    """Переводить температуру зі шкали Цельсія у Кельвіни."""
    t_k = float(temp_c) + KELVIN_OFFSET
    if not math.isfinite(t_k) or t_k <= 0.0:
        raise ValueError("Температура не може бути нижчою за −273,15 °C (0 К).")
    return t_k


def nernst_potential(
    spec: HalfCellSpec,
    ion_conc_mol_l: float,
    temp_c: float = 25.0,
) -> float:
    """Точний електродний потенціал E (В) за рівнянням Нернста.

    - Для металевого електрода M^(z+) / M (ion_stoich = 1):
        E = E° + (R · T / (z · F)) · ln([M^(z+)])
    - Для водневого електрода 2H⁺ + 2e⁻ ⇌ H₂ (p(H₂) = 1 бар, z = 2, ion_stoich = 2):
        E = E° + (R · T / (2 · F)) · ln([H⁺]²) = (R · T / F) · ln([H⁺])
    """
    c = float(ion_conc_mol_l)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError("Концентрація йонів має бути додатною скінченною величиною (моль/л).")
    t_k = celsius_to_kelvin(temp_c)
    activity_term = c ** spec.ion_stoich
    return spec.e_std_v + (R_J_MOL_K * t_k / (spec.electrons_z * FARADAY_C_MOL)) * math.log(activity_term)


def _coeff_str(k: int) -> str:
    return "" if k == 1 else str(k)


def _build_equations(
    anode: HalfCellSpec,
    anode_conc: float,
    cathode: HalfCellSpec,
    cathode_conc: float,
    is_concentration_cell: bool,
) -> tuple[str, str, str, int]:
    """Складає збалансовані напівреакції (анод, катод) та сумарне рівняння ОВР."""
    n_e = math.lcm(anode.electrons_z, cathode.electrons_z)
    ma = n_e // anode.electrons_z
    mc = n_e // cathode.electrons_z

    if anode.is_hydrogen:
        an_lhs = f"{_coeff_str(ma)}H₂"
        an_rhs = f"{_coeff_str(2 * ma)}H⁺"
        an_half = f"Анод (−): {an_lhs} → {an_rhs} + {_coeff_str(n_e)}e⁻"
    else:
        an_lhs = f"{_coeff_str(ma)}{anode.metal_formula}"
        an_rhs = f"{_coeff_str(ma)}{anode.ion_formula}"
        an_half = f"Анод (−): {an_lhs} → {an_rhs} + {_coeff_str(n_e)}e⁻"

    if cathode.is_hydrogen:
        cat_lhs = f"{_coeff_str(2 * mc)}H⁺"
        cat_rhs = f"{_coeff_str(mc)}H₂↑"
        cat_half = f"Катод (+): {cat_lhs} + {_coeff_str(n_e)}e⁻ → {cat_rhs}"
    else:
        cat_lhs = f"{_coeff_str(mc)}{cathode.ion_formula}"
        cat_rhs = f"{_coeff_str(mc)}{cathode.metal_formula}"
        cat_half = f"Катод (+): {cat_lhs} + {_coeff_str(n_e)}e⁻ → {cat_rhs}"

    if is_concentration_cell:
        c_lo = format_scientific_ua(anode_conc)
        c_hi = format_scientific_ua(cathode_conc)
        if anode.is_hydrogen:
            overall = f"H₂ + 2H⁺ ({c_hi} М) → 2H⁺ ({c_lo} М) + H₂"
        else:
            overall = (
                f"{anode.metal_formula} + {cathode.ion_formula} ({c_hi} М) → "
                f"{anode.ion_formula} ({c_lo} М) + {cathode.metal_formula}"
            )
    else:
        overall = f"{an_lhs} + {cat_lhs} → {an_rhs} + {cat_rhs}"

    return an_half, cat_half, overall, n_e


def simulate_galvanic_cell(
    left_id: str,
    left_conc_mol_l: float,
    right_id: str,
    right_conc_mol_l: float,
    temp_c: float = 25.0,
) -> GalvanicCellResult:
    """Обчислює всі параметри гальванічного елемента за рівнянням Нернста."""
    left = get_half_cell(left_id)
    right = get_half_cell(right_id)
    t_k = celsius_to_kelvin(temp_c)

    e_left = nernst_potential(left, left_conc_mol_l, temp_c=temp_c)
    e_right = nernst_potential(right, right_conc_mol_l, temp_c=temp_c)
    is_conc_cell = left.id == right.id

    diff = e_right - e_left
    if abs(diff) <= 1e-6:
        is_eq = True
        anode_side: AnodeSide = "none"
        anode_cell, anode_conc, e_anode = left, float(left_conc_mol_l), e_left
        cathode_cell, cathode_conc, e_cathode = right, float(right_conc_mol_l), e_right
        emf_v = 0.0
    elif diff > 0.0:
        is_eq = False
        anode_side = "left"
        anode_cell, anode_conc, e_anode = left, float(left_conc_mol_l), e_left
        cathode_cell, cathode_conc, e_cathode = right, float(right_conc_mol_l), e_right
        emf_v = e_right - e_left
    else:
        is_eq = False
        anode_side = "right"
        anode_cell, anode_conc, e_anode = right, float(right_conc_mol_l), e_right
        cathode_cell, cathode_conc, e_cathode = left, float(left_conc_mol_l), e_left
        emf_v = e_left - e_right

    emf_std_v = abs(cathode_cell.e_std_v - anode_cell.e_std_v)
    an_half, cat_half, overall, n_e = _build_equations(
        anode_cell, anode_conc, cathode_cell, cathode_conc, is_conc_cell
    )

    if is_eq:
        an_half = "Рівновага: окиснення і відновлення відбуваються з однаковою швидкістю"
        cat_half = "Різниця потенціалів відсутня (ℰ = 0,000 В, струм не тече)"
        overall = "Система перебуває в електрохімічній рівновазі"
        delta_g = 0.0
    else:
        delta_g = -float(n_e) * FARADAY_C_MOL * emf_v / 1000.0

    an_c_txt = format_scientific_ua(anode_conc)
    cat_c_txt = format_scientific_ua(cathode_conc)
    if is_eq:
        notation = (
            f"{anode_cell.iupac_left_formula} ({an_c_txt} М) || "
            f"{cathode_cell.iupac_right_formula.replace('|', f'({cat_c_txt} М) |')}"
        )
    else:
        an_part = f"{anode_cell.iupac_left_formula} ({an_c_txt} М)"
        if cathode_cell.is_hydrogen:
            cat_part = f"H⁺ ({cat_c_txt} М) | H₂ (1 бар), Pt"
        else:
            cat_part = f"{cathode_cell.ion_formula} ({cat_c_txt} М) | {cathode_cell.metal_formula}"
        notation = f"(−) {an_part} || {cat_part} (+)"

    return GalvanicCellResult(
        left_cell=left,
        left_conc_mol_l=float(left_conc_mol_l),
        left_e_v=e_left,
        right_cell=right,
        right_conc_mol_l=float(right_conc_mol_l),
        right_e_v=e_right,
        temp_c=float(temp_c),
        temp_k=t_k,
        anode_side=anode_side,
        anode_cell=anode_cell,
        anode_conc_mol_l=anode_conc,
        e_anode_v=e_anode,
        cathode_cell=cathode_cell,
        cathode_conc_mol_l=cathode_conc,
        e_cathode_v=e_cathode,
        emf_v=emf_v,
        emf_std_v=emf_std_v,
        n_electrons=n_e,
        delta_g_kj_mol=delta_g,
        is_equilibrium=is_eq,
        is_concentration_cell=is_conc_cell,
        anode_half_eq_unicode=an_half,
        cathode_half_eq_unicode=cat_half,
        overall_eq_unicode=overall,
        cell_notation_iupac=notation,
    )


def generate_emf_concentration_curve(
    left_id: str,
    left_conc_mol_l: float,
    right_id: str,
    temp_c: float = 25.0,
    n_points: int = 25,
) -> list[dict[str, float | str]]:
    """Генерує таблицю залежності ℰ і ΔG від концентрації правого йона (10⁻⁴ – 1,0 М)."""
    if n_points < 2:
        raise ValueError("Кількість точок n_points має бути не меншою за 2.")
    rows: list[dict[str, float | str]] = []
    for i in range(n_points):
        exp = -4.0 + (4.0 * i) / (n_points - 1)
        c_right = 10.0**exp
        res = simulate_galvanic_cell(left_id, left_conc_mol_l, right_id, c_right, temp_c=temp_c)
        rows.append(
            {
                "right_conc_mol_l": c_right,
                "e_left_v": res.left_e_v,
                "e_right_v": res.right_e_v,
                "emf_v": res.emf_v,
                "delta_g_kj_mol": res.delta_g_kj_mol,
                "anode_couple": res.anode_cell.couple_unicode if not res.is_equilibrium else "Рівновага",
            }
        )
    return rows
