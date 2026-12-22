"""Хіміко-кінетичне ядро модуля «⚡ Кінетика» для ChemBench.

Модель базується на точному рівнянні Арреніуса, розподілі активних зіткнень
Максвелла–Больцмана та аналітичних інтегральних рівняннях для реакцій
0-го, 1-го і 2-го порядків.

Усі константи та параметри реакцій задокументовано з посиланням на SI /
CODATA 2018 / IUPAC Green Book / NIST Chemical Kinetics Database /
P. Atkins, *Physical Chemistry*. Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from core.formatting import format_scientific_ua

# Універсальна газова стала R, Дж/(моль·К).
# Джерело: точне визначення SI (2019), CODATA 2018 / IUPAC Green Book.
R_J_MOL_K: float = 8.314462618

# Точний зсув між шкалою Цельсія (°C) і шкалою Кельвіна (К).
KELVIN_OFFSET: float = 273.15

# Опорна температура 25,00 °C (298,15 К) для нормування швидкості частинок.
T_REF_K: float = 298.15

ReactionOrder = Literal[0, 1, 2]


@dataclass(frozen=True)
class ReactionSpec:
    """Опис навчальної хімічної реакції та її кінетичних параметрів."""

    id: str
    name_uk: str
    equation_unicode: str
    reactant_label_uk: str
    product_label_uk: str
    order: ReactionOrder
    pre_exp_a: float
    ea_uncat_kj_mol: float
    ea_cat_kj_mol: float
    delta_h_kj_mol: float
    catalyst_name_uk: str
    default_temp_c: float
    temp_min_c: float
    temp_max_c: float
    k_unit_uk: str
    k_unit_latex: str
    description_uk: str


@dataclass(frozen=True)
class EnergyProfile:
    """Профіль потенціальної енергії вздовж координати реакції (ξ ∈ [0; 1])."""

    coord: np.ndarray
    energy_uncat_kj: np.ndarray
    energy_cat_kj: np.ndarray
    e_reactants_kj: float
    e_products_kj: float
    ea_uncat_kj: float
    ea_cat_kj: float
    delta_h_kj: float


@dataclass(frozen=True)
class KineticsResult:
    """Повний результат розрахунку кінетики реакції для Canvas і CSV."""

    reaction: ReactionSpec
    c0_mol_l: float
    temp_c: float
    temp_k: float
    use_catalyst: bool
    k_uncat: float
    k_cat: float
    k_active: float
    rate_speedup: float
    t_half_s: float
    active_fraction_uncat: float
    active_fraction_cat: float
    active_fraction: float
    times_s: np.ndarray
    reactant_conc: np.ndarray
    product_conc: np.ndarray
    energy_profile: EnergyProfile


# Оцінювальні та літературні параметри навчальних реакцій (Atkins; NIST; Laidler).
# Для наочної демонстрації 2H₂O₂ при 25 °C підібрано навчальний передекспоненціальний
# множник A так, щоб характерний час перетворення відповідав лабораторному досліду.
REACTIONS: dict[str, ReactionSpec] = {
    "h2o2_decomp": ReactionSpec(
        id="h2o2_decomp",
        name_uk="Розклад гідроген пероксиду",
        equation_unicode="2H₂O₂ → 2H₂O + O₂↑",
        reactant_label_uk="H₂O₂",
        product_label_uk="H₂O / O₂",
        order=1,
        # Джерело Ea і ΔH: Atkins' Physical Chemistry; CRC Handbook (MnO₂ знижує Ea до ≈49 кДж/моль).
        pre_exp_a=5.0e10,
        ea_uncat_kj_mol=75.0,
        ea_cat_kj_mol=49.0,
        delta_h_kj_mol=-98.0,
        catalyst_name_uk="MnO₂ (манган(IV) оксид)",
        default_temp_c=25.0,
        temp_min_c=5.0,
        temp_max_c=95.0,
        k_unit_uk="с⁻¹",
        k_unit_latex=r"\text{с}^{-1}",
        description_uk=(
            "Класична екзотермічна реакція 1-го порядку. Манган(IV) оксид (MnO₂) "
            "знижує енергію активації з 75 до 49 кДж/моль, залишаючи ΔH незмінним (−98 кДж/моль)."
        ),
    ),
    "n2o5_decomp": ReactionSpec(
        id="n2o5_decomp",
        name_uk="Розклад нітроген(V) оксиду",
        equation_unicode="2N₂O₅ → 4NO₂ + O₂",
        reactant_label_uk="N₂O₅",
        product_label_uk="NO₂ / O₂",
        order=1,
        # Джерело: NIST Chemical Kinetics Database; Laidler (Ea ≈ 103 кДж/моль, ΔH ≈ +55 кДж/моль N₂O₅).
        pre_exp_a=4.9e13,
        ea_uncat_kj_mol=103.0,
        ea_cat_kj_mol=78.0,
        delta_h_kj_mol=55.0,
        catalyst_name_uk="Каталітична поверхня (модель)",
        default_temp_c=45.0,
        temp_min_c=15.0,
        temp_max_c=120.0,
        k_unit_uk="с⁻¹",
        k_unit_latex=r"\text{с}^{-1}",
        description_uk=(
            "Модельна газофазна реакція 1-го порядку (Ea = 103 кДж/моль, ΔH = +55 кДж/моль N₂O₅). "
            "Швидкість прямо пропорційна концентрації N₂O₅, а час напівперетворення не залежить від c₀."
        ),
    ),
    "no2_decomp": ReactionSpec(
        id="no2_decomp",
        name_uk="Розклад нітроген(IV) оксиду",
        equation_unicode="2NO₂ → 2NO + O₂",
        reactant_label_uk="NO₂",
        product_label_uk="NO / O₂",
        order=2,
        # Джерело: NIST Chemical Kinetics Database (Ea ≈ 111 кДж/моль, ΔH ≈ +57 кДж/моль NO₂).
        pre_exp_a=2.0e9,
        ea_uncat_kj_mol=111.0,
        ea_cat_kj_mol=82.0,
        delta_h_kj_mol=57.0,
        catalyst_name_uk="Платиновий каталізатор (Pt)",
        default_temp_c=300.0,
        temp_min_c=150.0,
        temp_max_c=500.0,
        k_unit_uk="л/(моль·с)",
        k_unit_latex=r"\text{л}/(\text{моль} \cdot \text{с})",
        description_uk=(
            "Класична реакція 2-го порядку (Ea = 111 кДж/моль, ΔH = +57 кДж/моль NO₂). "
            "Час напівперетворення t₁/₂ = 1 / (k · c₀) обернено пропорційний початковій концентрації."
        ),
    ),
    "nh3_decomp_w": ReactionSpec(
        id="nh3_decomp_w",
        name_uk="Розклад амоніаку на вольфрамі",
        equation_unicode="2NH₃ → N₂ + 3H₂ (на W)",
        reactant_label_uk="NH₃",
        product_label_uk="N₂ / H₂",
        order=0,
        # Джерело: Atkins' Physical Chemistry (гетерогенний каталіз на W, Ea ≈ 163 кДж/моль, ΔH ≈ +46 кДж/моль NH₃).
        pre_exp_a=1.5e7,
        ea_uncat_kj_mol=163.0,
        ea_cat_kj_mol=128.0,
        delta_h_kj_mol=46.0,
        catalyst_name_uk="Активована поверхня W/Ru",
        default_temp_c=750.0,
        temp_min_c=500.0,
        temp_max_c=1000.0,
        k_unit_uk="моль/(л·с)",
        k_unit_latex=r"\text{моль}/(\text{л} \cdot \text{с})",
        description_uk=(
            "Модельна реакція 0-го порядку в умовах насичення поверхні вольфраму: "
            "швидкість стала v = k, а концентрація реагенту спадає лінійно."
        ),
    ),
}

REACTION_ORDER_LIST: tuple[str, ...] = (
    "h2o2_decomp",
    "n2o5_decomp",
    "no2_decomp",
    "nh3_decomp_w",
)


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для українського інтерфейсу."""
    return f"{value:.{digits}f}".replace(".", ",")


def fmt_sci_ua(value: float, digits: int = 2) -> str:
    """Форматує малі або великі числа у науковому вигляді з десятковою комою."""
    return format_scientific_ua(value, sig_figs=max(1, digits + 1))


def celsius_to_kelvin(temp_c: float) -> float:
    """Переводить температуру зі шкали Цельсія у Кельвіни."""
    t_k = float(temp_c) + KELVIN_OFFSET
    if t_k <= 0.0:
        raise ValueError("Температура не може бути нижчою за −273,15 °C (0 К).")
    return t_k


def kelvin_to_celsius(temp_k: float) -> float:
    """Переводить температуру з Кельвінів у градуси Цельсія."""
    t_k = float(temp_k)
    if t_k <= 0.0:
        raise ValueError("Абсолютна температура T має бути більшою за 0 К.")
    return t_k - KELVIN_OFFSET


def _validate_positive(name: str, value: float, unit: str) -> float:
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} має бути додатним скінченним числом ({unit}).")
    return v


def arrhenius_k(pre_exp_a: float, ea_kj_mol: float, temp_k: float) -> float:
    """Точне рівняння Арреніуса: k(T) = A · exp(-Ea · 1000 / (R · T))."""
    a_val = _validate_positive("Передекспоненціальний множник A", pre_exp_a, "од.")
    ea = float(ea_kj_mol)
    if not math.isfinite(ea) or ea < 0.0:
        raise ValueError("Енергія активації Ea не може бути від'ємною.")
    t = _validate_positive("Абсолютна температура T", temp_k, "К")
    exponent = -(ea * 1000.0) / (R_J_MOL_K * t)
    exponent = max(-700.0, min(700.0, exponent))
    return a_val * math.exp(exponent)


def arrhenius_ea_from_two_points(
    k1: float, t1_k: float, k2: float, t2_k: float
) -> float:
    """Визначає Ea (кДж/моль) за двома значеннями k₁(T₁) та k₂(T₂)."""
    k1_v = _validate_positive("Константа швидкості k₁", k1, "од.")
    k2_v = _validate_positive("Константа швидкості k₂", k2, "од.")
    t1_v = _validate_positive("Температура T₁", t1_k, "К")
    t2_v = _validate_positive("Температура T₂", t2_k, "К")
    inv_diff = (1.0 / t1_v) - (1.0 / t2_v)
    if abs(inv_diff) < 1e-12:
        raise ValueError("Температури T₁ і T₂ повинні відрізнятися.")
    ea_j = (R_J_MOL_K * math.log(k2_v / k1_v)) / inv_diff
    return ea_j / 1000.0


def catalytic_rate_factor(delta_ea_kj_mol: float, temp_k: float) -> float:
    """У скільки разів зростає k при зниженні Ea на ΔEa (кДж/моль) за сталої T."""
    t = _validate_positive("Абсолютна температура T", temp_k, "К")
    exponent = (float(delta_ea_kj_mol) * 1000.0) / (R_J_MOL_K * t)
    return math.exp(max(-700.0, min(700.0, exponent)))


def temperature_rate_factor(ea_kj_mol: float, t1_k: float, t2_k: float) -> float:
    """Відношення k₂ / k₁ при зміні температури від T₁ до T₂ (К)."""
    ea = float(ea_kj_mol)
    if ea < 0.0:
        raise ValueError("Енергія активації Ea не може бути від'ємною.")
    t1_v = _validate_positive("Температура T₁", t1_k, "К")
    t2_v = _validate_positive("Температура T₂", t2_k, "К")
    exponent = (ea * 1000.0 / R_J_MOL_K) * ((1.0 / t1_v) - (1.0 / t2_v))
    return math.exp(max(-700.0, min(700.0, exponent)))


def active_collision_fraction(ea_kj_mol: float, temp_k: float) -> float:
    """Частка активних зіткнень f = exp(-Ea / (RT)) за розподілом Максвелла–Больцмана."""
    ea = float(ea_kj_mol)
    if ea < 0.0:
        raise ValueError("Енергія активації Ea не може бути від'ємною.")
    t = _validate_positive("Абсолютна температура T", temp_k, "К")
    exponent = -(ea * 1000.0) / (R_J_MOL_K * t)
    return math.exp(max(-700.0, min(0.0, exponent)))


def half_life(order: ReactionOrder, k: float, c0_mol_l: float) -> float:
    """Точний час напівперетворення t₁/₂ (с) для 0-го, 1-го та 2-го порядків."""
    k_v = _validate_positive("Константа швидкості k", k, "од.")
    c0 = _validate_positive("Початкова концентрація c₀", c0_mol_l, "моль/л")
    if order == 0:
        return c0 / (2.0 * k_v)
    if order == 1:
        return math.log(2.0) / k_v
    if order == 2:
        return 1.0 / (k_v * c0)
    raise ValueError(f"Непідтримуваний порядок реакції: {order!r}")


def concentration_at_time(
    order: ReactionOrder, c0_mol_l: float, k: float, t_s: float
) -> float:
    """Точна аналітична концентрація реагенту c(t) для 0-го, 1-го та 2-го порядків."""
    c0 = _validate_positive("Початкова концентрація c₀", c0_mol_l, "моль/л")
    k_v = _validate_positive("Константа швидкості k", k, "од.")
    t = float(t_s)
    if t < 0.0:
        raise ValueError("Час t не може бути від'ємним.")
    if order == 0:
        return max(0.0, c0 - k_v * t)
    if order == 1:
        return c0 * math.exp(-min(700.0, k_v * t))
    if order == 2:
        return c0 / (1.0 + k_v * c0 * t)
    raise ValueError(f"Непідтримуваний порядок реакції: {order!r}")


def build_energy_profile(
    ea_uncat_kj: float,
    ea_cat_kj: float,
    delta_h_kj: float,
    n_points: int = 121,
) -> EnergyProfile:
    """Формує гладкий профіль потенціальної енергії без і з каталізатором.

    Енергія реагентів обирається так, щоб усі рівні залишалися невід'ємними.
    Різниця ΔH = E(продукти) − E(реагенти) СТРОГО однакова для обох кривих!
    """
    if n_points < 21:
        raise ValueError("Кількість точок профілю має бути не меншою за 21.")
    if ea_uncat_kj <= 0.0 or ea_cat_kj <= 0.0:
        raise ValueError("Енергії активації мають бути додатними.")

    e_reactants = max(0.0, -delta_h_kj) + 25.0
    e_products = e_reactants + delta_h_kj

    xi = np.linspace(0.0, 1.0, n_points, dtype=float)
    bump = np.sin(np.pi * xi) ** 2

    def _curve_with_barrier(ea: float) -> np.ndarray:
        # C¹-гладкий двопівхвильовий профіль:
        # точно e_reactants при ξ=0, точно e_reactants + ea (максимум!) при ξ=0,5,
        # точно e_products при ξ=1, з нульовою похідною в усіх трьох вузлах.
        e_peak = e_reactants + ea
        left = e_reactants + (e_peak - e_reactants) * bump
        right = e_products + (e_peak - e_products) * bump
        return np.where(xi <= 0.5, left, right)

    return EnergyProfile(
        coord=xi,
        energy_uncat_kj=_curve_with_barrier(ea_uncat_kj),
        energy_cat_kj=_curve_with_barrier(ea_cat_kj),
        e_reactants_kj=float(e_reactants),
        e_products_kj=float(e_products),
        ea_uncat_kj=float(ea_uncat_kj),
        ea_cat_kj=float(ea_cat_kj),
        delta_h_kj=float(delta_h_kj),
    )


def simulate_kinetics(
    reaction_id: str,
    c0_mol_l: float,
    temp_c: float,
    use_catalyst: bool = False,
    n_points: int = 121,
) -> KineticsResult:
    """Розраховує повний кінетичний профіль, константи та енергетичну діаграму."""
    if reaction_id not in REACTIONS:
        raise KeyError(f"Невідома реакція: {reaction_id!r}")
    c0 = _validate_positive("Початкова концентрація c₀", c0_mol_l, "моль/л")
    if n_points < 21:
        raise ValueError("Кількість точок графіка має бути не меншою за 21.")

    spec = REACTIONS[reaction_id]
    temp_k = celsius_to_kelvin(temp_c)

    k_uncat = arrhenius_k(spec.pre_exp_a, spec.ea_uncat_kj_mol, temp_k)
    k_cat = arrhenius_k(spec.pre_exp_a, spec.ea_cat_kj_mol, temp_k)
    k_active = k_cat if use_catalyst else k_uncat
    speedup = k_cat / k_uncat if k_uncat > 0.0 else 1.0

    t_half = half_life(spec.order, k_active, c0)
    t_end = (2.15 * t_half) if spec.order == 0 else (4.5 * t_half)
    times = np.linspace(0.0, t_end, n_points, dtype=float)
    reactant = np.asarray(
        [concentration_at_time(spec.order, c0, k_active, float(t)) for t in times],
        dtype=float,
    )
    product = np.maximum(0.0, c0 - reactant)

    f_uncat = active_collision_fraction(spec.ea_uncat_kj_mol, temp_k)
    f_cat = active_collision_fraction(spec.ea_cat_kj_mol, temp_k)
    profile = build_energy_profile(
        spec.ea_uncat_kj_mol,
        spec.ea_cat_kj_mol,
        spec.delta_h_kj_mol,
        n_points=n_points,
    )

    return KineticsResult(
        reaction=spec,
        c0_mol_l=c0,
        temp_c=float(temp_c),
        temp_k=temp_k,
        use_catalyst=bool(use_catalyst),
        k_uncat=k_uncat,
        k_cat=k_cat,
        k_active=k_active,
        rate_speedup=float(speedup),
        t_half_s=float(t_half),
        active_fraction_uncat=float(f_uncat),
        active_fraction_cat=float(f_cat),
        active_fraction=float(f_cat if use_catalyst else f_uncat),
        times_s=times,
        reactant_conc=reactant,
        product_conc=product,
        energy_profile=profile,
    )
