"""Термодинамічне ядро модуля «⚖️ Рівновага» для ChemBench.

Модель базується на точному чисельному розв'язанні рівняння діючих мас Q(ξ) = K_c(T)
методом Брента (`scipy.optimize.brentq`) та рівнянні ізобари Вант-Гоффа:

    ln(K(T) / K₂₉₈) = -(ΔH° · 1000 / R) · (1 / T - 1 / 298,15)

Усі табличні значення ΔH° та K_c(25 °C) задокументовано з посиланням на
NIST-JANAF / CRC Handbook of Chemistry and Physics / D. A. Skoog.
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from core.formatting import format_scientific_ua

# Універсальна газова стала R, Дж/(моль·К). SI (2019) / CODATA 2018.
R_J_MOL_K: float = 8.314462618
KELVIN_OFFSET: float = 273.15
T_STD_K: float = 298.15  # 25,00 °C

DisturbanceType = Literal[
    "none",
    "add_reactant",
    "add_product",
    "compress",
    "expand",
    "heat",
    "cool",
    "catalyst",
]
ShiftDirection = Literal["right", "left", "none"]
SystemPhase = Literal["gas", "aqueous"]


@dataclass(frozen=True)
class SpeciesSpec:
    """Опис учасника оборотної реакції."""

    key: str
    formula_unicode: str
    name_uk: str
    coeff: int  # від'ємний для реагентів, додатний для продуктів
    color_hex: str


@dataclass(frozen=True)
class EquilibriumSystemSpec:
    """Опис оборотної хімічної системи."""

    id: str
    name_uk: str
    equation_unicode: str
    phase: SystemPhase
    delta_h_kj_mol: float
    delta_n: int
    k_c_298: float
    k_unit_uk: str
    default_temp_c: float
    temp_min_c: float
    temp_max_c: float
    default_volume_l: float
    initial_moles: dict[str, float]
    species: tuple[SpeciesSpec, ...]
    heat_step_c: float
    add_reactant_mol: float
    add_product_mol: float
    description_uk: str


@dataclass(frozen=True)
class EquilibriumState:
    """Рівноважний стан системи за заданих T, V і сумарних кількостей речовини."""

    system_id: str
    temp_k: float
    temp_c: float
    volume_l: float
    k_c: float
    extent_mol: float
    moles: dict[str, float]
    concentrations: dict[str, float]
    q_c: float


@dataclass(frozen=True)
class EquilibriumRelaxationResult:
    """Часова траєкторія релаксації системи після зовнішнього збурення (t ∈ [0; 20] с)."""

    system: EquilibriumSystemSpec
    disturbance: DisturbanceType
    disturbance_label_uk: str
    disturbance_time_s: float
    shift_direction: ShiftDirection
    shift_explanation_uk: str
    pre_state: EquilibriumState
    post_state: EquilibriumState
    times_s: np.ndarray
    concentrations: dict[str, np.ndarray]
    volumes_l: np.ndarray
    temps_c: np.ndarray
    q_values: np.ndarray
    k_values: np.ndarray
    v_forward: np.ndarray
    v_reverse: np.ndarray
    catalyst_active: bool


EQUILIBRIUM_SYSTEMS: dict[str, EquilibriumSystemSpec] = {
    "n2o4_no2": EquilibriumSystemSpec(
        id="n2o4_no2",
        name_uk="Дисоціація динітроген тетраоксиду",
        equation_unicode="N₂O₄(г) ⇌ 2NO₂(г)",
        phase="gas",
        # Джерело: NIST-JANAF Thermochemical Tables (25 °C: ΔH° = +57,2 кДж/моль, Kc ≈ 0,00592 моль/л).
        delta_h_kj_mol=57.2,
        delta_n=1,
        k_c_298=0.00592,
        k_unit_uk="моль/л",
        default_temp_c=25.0,
        temp_min_c=0.0,
        temp_max_c=95.0,
        default_volume_l=1.0,
        initial_moles={"N2O4": 0.050, "NO2": 0.0},
        species=(
            SpeciesSpec("N2O4", "N₂O₄", "Динітроген тетраоксид (безбарвний)", -1, "#94a3b8"),
            SpeciesSpec("NO2", "NO₂", "Нітроген(IV) оксид (бурий)", 2, "#b45309"),
        ),
        heat_step_c=30.0,
        add_reactant_mol=0.030,
        add_product_mol=0.020,
        description_uk=(
            "Класична ендотермічна газова рівновага (ΔH° = +57,2 кДж/моль, Δn = +1). "
            "Нагрівання й розширення зміщують рівновагу вправо (буріння NO₂); "
            "охолодження і стиснення — вліво (знебарвлення N₂O₄)."
        ),
    ),
    "fe_scn": EquilibriumSystemSpec(
        id="fe_scn",
        name_uk="Тіоціанатний комплекс феруму(III)",
        equation_unicode="Fe³⁺ + SCN⁻ ⇌ [Fe(SCN)]²⁺",
        phase="aqueous",
        # Джерело: CRC Handbook; D. A. Skoog et al. (25 °C: ΔH° ≈ -6,7 кДж/моль, Kf ≈ 138 л/моль).
        delta_h_kj_mol=-6.7,
        delta_n=0,
        k_c_298=138.0,
        k_unit_uk="л/моль",
        default_temp_c=25.0,
        temp_min_c=5.0,
        temp_max_c=85.0,
        default_volume_l=1.0,
        initial_moles={"Fe3+": 0.0040, "SCN-": 0.0040, "FeSCN2+": 0.0},
        species=(
            SpeciesSpec("Fe3+", "Fe³⁺", "Іон феруму(III) (блідо-жовтий)", -1, "#eab308"),
            SpeciesSpec("SCN-", "SCN⁻", "Тіоціанат-іон (безбарвний)", -1, "#94a3b8"),
            SpeciesSpec("FeSCN2+", "[Fe(SCN)]²⁺", "Комплекс (криваво-червоний)", 1, "#b91c1c"),
        ),
        heat_step_c=35.0,
        add_reactant_mol=0.0030,
        add_product_mol=0.0020,
        description_uk=(
            "Слабко екзотермічна рівновага у водному розчині (ΔH° = −6,7 кДж/моль). "
            "Додавання Fe³⁺ або SCN⁻ інтенсифікує криваво-червоне забарвлення [Fe(SCN)]²⁺; "
            "розбавлення водою зміщує рівновагу вліво."
        ),
    ),
    "haber_nh3": EquilibriumSystemSpec(
        id="haber_nh3",
        name_uk="Синтез амоніаку (процес Габера)",
        equation_unicode="N₂(г) + 3H₂(г) ⇌ 2NH₃(г)",
        phase="gas",
        # Джерело: NIST-JANAF (25 °C: ΔH° = -92,4 кДж/моль, Δn = -2, Kc ≈ 3,5e8 (л/моль)²).
        delta_h_kj_mol=-92.4,
        delta_n=-2,
        k_c_298=3.5e8,
        k_unit_uk="(л/моль)²",
        default_temp_c=400.0,
        temp_min_c=250.0,
        temp_max_c=600.0,
        default_volume_l=1.0,
        initial_moles={"N2": 1.0, "H2": 3.0, "NH3": 0.0},
        species=(
            SpeciesSpec("N2", "N₂", "Нітроген (азот)", -1, "#2563eb"),
            SpeciesSpec("H2", "H₂", "Гідроген (водень)", -3, "#64748b"),
            SpeciesSpec("NH3", "NH₃", "Амоніак", 2, "#10b981"),
        ),
        heat_step_c=80.0,
        add_reactant_mol=0.80,
        add_product_mol=0.50,
        description_uk=(
            "Екзотермічна газова рівновага зі зменшенням кількості моль газу "
            "(ΔH° = −92,4 кДж/моль, Δn = −2). Підвищення тиску та охолодження "
            "зміщують рівновагу вправо до NH₃; залізний каталізатор рівновагу не зміщує."
        ),
    ),
}

SYSTEM_ORDER_LIST: tuple[str, ...] = ("n2o4_no2", "fe_scn", "haber_nh3")

DISTURBANCE_LABELS_UK: dict[DisturbanceType, str] = {
    "none": "Стан рівноваги (без збурення)",
    "add_reactant": "Додавання реагенту",
    "add_product": "Додавання продукту",
    "compress": "↑ Тиск / стиснення (V ÷ 2)",
    "expand": "↓ Тиск / розширення (V × 2)",
    "heat": "🔥 Нагрівання системи",
    "cool": "❄️ Охолодження системи",
    "catalyst": "⚡ Додавання каталізатора",
}


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для українського інтерфейсу."""
    return f"{value:.{digits}f}".replace(".", ",")


def fmt_sci_ua(value: float, digits: int = 2) -> str:
    """Форматує малі й великі числа у науковому вигляді з десятковою комою."""
    return format_scientific_ua(value, sig_figs=max(1, digits + 1))


def celsius_to_kelvin(temp_c: float) -> float:
    t_k = float(temp_c) + KELVIN_OFFSET
    if t_k <= 0.0:
        raise ValueError("Температура не може бути нижчою за −273,15 °C.")
    return t_k


def vant_hoff_k(k_298: float, delta_h_kj_mol: float, temp_k: float) -> float:
    """Рівняння ізобари Вант-Гоффа: ln(K(T)/K₂₉₈) = -(ΔH°/R)·(1/T - 1/298,15)."""
    if k_298 <= 0.0:
        raise ValueError("Константа рівноваги K₂₉₈ має бути додатною.")
    if temp_k <= 0.0:
        raise ValueError("Абсолютна температура T має бути більшою за 0 К.")
    delta_ln_k = -(delta_h_kj_mol * 1000.0 / R_J_MOL_K) * ((1.0 / temp_k) - (1.0 / T_STD_K))
    ln_k = max(-650.0, min(650.0, math.log(k_298) + delta_ln_k))
    return math.exp(ln_k)


def reaction_quotient(
    system: EquilibriumSystemSpec, concentrations: dict[str, float]
) -> float:
    """Обчислює коефіцієнт реакції Q = Π[P]^ν / Π[R]^ν."""
    log_q = 0.0
    for sp in system.species:
        c = concentrations.get(sp.key, 0.0)
        if c <= 0.0:
            if sp.coeff > 0:
                return 0.0
            return float("inf")
        log_q += sp.coeff * math.log(c)
    return math.exp(max(-650.0, min(650.0, log_q)))


def _log_reaction_quotient(
    system: EquilibriumSystemSpec, moles_at_xi: dict[str, float], volume_l: float
) -> float:
    log_q = 0.0
    for sp in system.species:
        c = moles_at_xi[sp.key] / volume_l
        log_q += sp.coeff * math.log(c)
    return log_q


def solve_equilibrium(
    system: EquilibriumSystemSpec,
    initial_moles: dict[str, float],
    volume_l: float,
    temp_k: float,
) -> EquilibriumState:
    """Знаходить точний рівноважний стан методом Брента (brentq) зі збереженням балансу."""
    if volume_l <= 0.0:
        raise ValueError("Об'єм системи має бути більшим за 0 л.")
    if temp_k <= 0.0:
        raise ValueError("Абсолютна температура має бути більшою за 0 К.")

    k_c = vant_hoff_k(system.k_c_298, system.delta_h_kj_mol, temp_k)
    ln_k = math.log(k_c)

    # Строгі межі ступеня протікання ξ (усі моль > 0 всередині інтервалу).
    xi_min = -math.inf
    xi_max = math.inf
    for sp in system.species:
        n0 = float(initial_moles.get(sp.key, 0.0))
        if n0 < 0.0:
            raise ValueError(f"Кількість речовини {sp.key} не може бути від'ємною.")
        if sp.coeff > 0:
            xi_min = max(xi_min, -n0 / sp.coeff)
        else:
            xi_max = min(xi_max, n0 / (-sp.coeff))

    span = xi_max - xi_min
    if span <= 0.0 or not math.isfinite(span):
        raise ValueError("Недостатньо реагентів для встановлення рівноваги.")

    eps = max(1e-13, span * 1e-12)
    lo = xi_min + eps
    hi = xi_max - eps

    def residual(xi: float) -> float:
        m = {sp.key: float(initial_moles.get(sp.key, 0.0)) + sp.coeff * xi for sp in system.species}
        return _log_reaction_quotient(system, m, volume_l) - ln_k

    f_lo = residual(lo)
    f_hi = residual(hi)
    if f_lo >= 0.0:
        xi_eq = lo
    elif f_hi <= 0.0:
        xi_eq = hi
    else:
        xi_eq = float(brentq(residual, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=250))

    moles_eq = {
        sp.key: max(0.0, float(initial_moles.get(sp.key, 0.0)) + sp.coeff * xi_eq)
        for sp in system.species
    }
    concs_eq = {k: v / volume_l for k, v in moles_eq.items()}
    return EquilibriumState(
        system_id=system.id,
        temp_k=temp_k,
        temp_c=temp_k - KELVIN_OFFSET,
        volume_l=volume_l,
        k_c=k_c,
        extent_mol=xi_eq,
        moles=moles_eq,
        concentrations=concs_eq,
        q_c=reaction_quotient(system, concs_eq),
    )


def _classify_shift(
    system: EquilibriumSystemSpec,
    disturbance: DisturbanceType,
    pre: EquilibriumState,
    post: EquilibriumState,
) -> tuple[ShiftDirection, str]:
    """Визначає напрям зміщення рівноваги за принципом Ле Шательє та пояснення."""
    if disturbance == "catalyst":
        return (
            "none",
            "Каталізатор прискорює і пряму, і зворотну реакції однаково: "
            "рівновага досягається швидше, але константа K і склад суміші НЕ змінюються.",
        )
    if disturbance == "none":
        return ("none", "Система перебуває у стані динамічної рівноваги: Q = K, v пряма = v зворотна.")

    # post.extent_mol розраховано ВІД збуреного стану moles_perturbed,
    # тому саме він дорівнює зміщенню δξ після збурення (> 0 — управо, < 0 — уліво).
    delta_xi = post.extent_mol
    ref_scale = max(1e-9, sum(pre.moles.values()))
    if abs(delta_xi) / ref_scale < 1e-4:
        return (
            "none",
            "За цієї зміни тиску/об'єму (Δn = 0) або незначного впливу положення рівноваги не змінюється.",
        )
    if delta_xi > 0:
        direction: ShiftDirection = "right"
        base = "Рівновага зміщується **управо (до продуктів)**"
    else:
        direction = "left"
        base = "Рівновага зміщується **уліво (до реагентів)**"

    if disturbance == "heat":
        therm = "ендотермічна (ΔH° > 0)" if system.delta_h_kj_mol > 0 else "екзотермічна (ΔH° < 0)"
        return (direction, f"{base}: пряма реакція {therm}, тому нагрівання сприяє ендотермічному напрямку.")
    if disturbance == "cool":
        therm = "ендотермічна (ΔH° > 0)" if system.delta_h_kj_mol > 0 else "екзотермічна (ΔH° < 0)"
        return (direction, f"{base}: пряма реакція {therm}, тому охолодження сприяє екзотермічному напрямку.")
    if disturbance == "compress":
        if system.phase == "aqueous":
            return (direction, f"{base}: зменшення об'єму розчину підвищує концентрації всіх частинок (Q ≠ K).")
        return (direction, f"{base}: підвищення тиску зміщує газову рівновагу в бік меншої кількості моль газу (Δn = {system.delta_n:+d}).")
    if disturbance == "expand":
        if system.phase == "aqueous":
            return (direction, f"{base}: розбавлення водою зміщує рівновагу в бік більшої кількості розчинених частинок.")
        return (direction, f"{base}: зменшення тиску зміщує газову рівновагу в бік більшої кількості моль газу (Δn = {system.delta_n:+d}).")
    if disturbance == "add_reactant":
        return (direction, f"{base}: надлишок реагенту зменшує Q нижче K, прискорюючи пряму реакцію.")
    return (direction, f"{base}: надлишок продукту піднімає Q вище K, прискорюючи зворотну реакцію.")


def simulate_disturbance(
    system_id: str,
    base_temp_c: float,
    base_volume_l: float,
    disturbance: DisturbanceType = "none",
    n_points: int = 121,
) -> EquilibriumRelaxationResult:
    """Симулює початкову рівновагу, збурення при t = 5,0 с та релаксацію до нової рівноваги."""
    if system_id not in EQUILIBRIUM_SYSTEMS:
        raise KeyError(f"Невідома система рівноваги: {system_id!r}")
    if base_volume_l <= 0.0:
        raise ValueError("Об'єм системи має бути більшим за 0 л.")
    if n_points < 41:
        raise ValueError("Кількість точок траєкторії має бути не меншою за 41.")

    system = EQUILIBRIUM_SYSTEMS[system_id]
    t_pre_k = celsius_to_kelvin(base_temp_c)
    pre_state = solve_equilibrium(system, system.initial_moles, base_volume_l, t_pre_k)

    # Формуємо збурений початковий стан (момент t = 5,0 с).
    moles_perturbed = dict(pre_state.moles)
    v_post = float(base_volume_l)
    t_post_c = float(base_temp_c)
    cat_active = False

    if disturbance == "add_reactant":
        first_reagent = next(sp.key for sp in system.species if sp.coeff < 0)
        moles_perturbed[first_reagent] += system.add_reactant_mol
    elif disturbance == "add_product":
        first_product = next(sp.key for sp in system.species if sp.coeff > 0)
        moles_perturbed[first_product] += system.add_product_mol
    elif disturbance == "compress":
        v_post = max(0.25, base_volume_l * 0.5)
    elif disturbance == "expand":
        v_post = min(4.0, base_volume_l * 2.0)
    elif disturbance == "heat":
        t_post_c = min(system.temp_max_c, base_temp_c + system.heat_step_c)
    elif disturbance == "cool":
        t_post_c = max(system.temp_min_c, base_temp_c - system.heat_step_c)
    elif disturbance == "catalyst":
        cat_active = True

    t_post_k = celsius_to_kelvin(t_post_c)
    if disturbance == "catalyst" or disturbance == "none":
        post_state = pre_state
    else:
        post_state = solve_equilibrium(system, moles_perturbed, v_post, t_post_k)

    direction, explanation = _classify_shift(system, disturbance, pre_state, post_state)

    # Часова вісь t ∈ [0; 20] с; момент збурення t_dist = 5,0 с.
    t_dist = 5.0
    t_end = 20.0
    times = np.linspace(0.0, t_end, n_points, dtype=float)
    tau = 2.6

    conc_hist: dict[str, np.ndarray] = {sp.key: np.zeros(n_points, dtype=float) for sp in system.species}
    vols = np.zeros(n_points, dtype=float)
    temps = np.zeros(n_points, dtype=float)
    q_vals = np.zeros(n_points, dtype=float)
    k_vals = np.zeros(n_points, dtype=float)
    v_fwd = np.zeros(n_points, dtype=float)
    v_rev = np.zeros(n_points, dtype=float)

    base_rate = 1.0
    rate_scale = 3.0 if cat_active else (1.45 if disturbance == "heat" else (0.72 if disturbance == "cool" else 1.0))

    for i, t in enumerate(times):
        if t < t_dist:
            for sp in system.species:
                conc_hist[sp.key][i] = pre_state.concentrations[sp.key]
            vols[i] = base_volume_l
            temps[i] = base_temp_c
            q_vals[i] = pre_state.q_c
            k_vals[i] = pre_state.k_c
            v_fwd[i] = base_rate
            v_rev[i] = base_rate
        else:
            frac = 1.0 - math.exp(-(float(t) - t_dist) / tau)
            cur_concs: dict[str, float] = {}
            for sp in system.species:
                c_jump = moles_perturbed[sp.key] / v_post
                c_val = c_jump + (post_state.concentrations[sp.key] - c_jump) * frac
                cur_concs[sp.key] = max(0.0, c_val)
                conc_hist[sp.key][i] = cur_concs[sp.key]
            vols[i] = v_post
            temps[i] = t_post_c
            q_now = reaction_quotient(system, cur_concs)
            k_now = post_state.k_c
            q_vals[i] = q_now
            k_vals[i] = k_now

            if cat_active or disturbance == "none":
                v_fwd[i] = base_rate * rate_scale
                v_rev[i] = base_rate * rate_scale
            else:
                # Візуально точні відносні швидкості: v_пряма > v_зворотна при Q < K і навпаки.
                log_ratio = 0.0
                if q_now > 0.0 and k_now > 0.0 and math.isfinite(q_now):
                    log_ratio = max(-1.8, min(1.8, math.log(k_now / q_now)))
                imbalance = 0.55 * math.tanh(0.8 * log_ratio)
                v_fwd[i] = base_rate * rate_scale * (1.0 + max(-0.55, imbalance))
                v_rev[i] = base_rate * rate_scale * (1.0 - min(0.55, imbalance))

    return EquilibriumRelaxationResult(
        system=system,
        disturbance=disturbance,
        disturbance_label_uk=DISTURBANCE_LABELS_UK[disturbance],
        disturbance_time_s=t_dist,
        shift_direction=direction,
        shift_explanation_uk=explanation,
        pre_state=pre_state,
        post_state=post_state,
        times_s=times,
        concentrations=conc_hist,
        volumes_l=vols,
        temps_c=temps,
        q_values=q_vals,
        k_values=k_vals,
        v_forward=v_fwd,
        v_reverse=v_rev,
        catalyst_active=cat_active,
    )
