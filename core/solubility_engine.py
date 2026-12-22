"""Розрахункове ядро модуля «💎 Осадження» для ChemBench.

Модель базується на точному чисельному розв'язанні рівняння добутку
розчинності (ДР) у логарифмічному просторі методом Брента
(`scipy.optimize.brentq`), що гарантує машинну точність навіть для
сполук на кшталт купрум(II) гідроксиду (ДР = 2,2 × 10⁻²⁰).

Усі табличні значення добутку розчинності (25 °C / 298,15 К) та молярних
мас наведено з посиланням на CRC Handbook of Chemistry and Physics,
IUPAC Solubility Data Series та довідник Ю. Ю. Лурьє.
Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy.optimize import brentq

from core.formatting import format_scientific_ua, to_superscript_int

CommonIonRole = Literal["cation", "anion"]
PrecipitationStatus = Literal["precipitate", "saturated", "unsaturated"]


@dataclass(frozen=True)
class ElectrolyteSpec:
    """Довідниковий опис малорозчинного електроліту MₘXₙ при 25 °C."""

    id: str
    formula_unicode: str
    name_uk: str
    cation_formula: str
    anion_formula: str
    cation_stoich: int  # m
    anion_stoich: int   # n
    ksp_25c: float      # ДР при 25 °C (298,15 К)
    molar_mass_g_mol: float
    source1_formula: str
    source1_name_uk: str
    source2_formula: str
    source2_name_uk: str
    spectator_product_formula: str
    solution1_rgba: str
    solution2_rgba: str
    precipitate_hex: str
    precipitate_texture: str
    precipitate_desc_uk: str
    molecular_eq_unicode: str
    net_ionic_eq_unicode: str
    ksp_formula_latex: str
    q_formula_latex: str
    solubility_formula_latex: str
    default_c1_mant: float
    default_c1_exp: int
    default_c2_mant: float
    default_c2_exp: int

    @property
    def ksp_unit_uk(self) -> str:
        """Розмірність ДР у позначеннях молярної концентрації."""
        power = self.cation_stoich + self.anion_stoich
        if power == 2:
            return "(моль/л)²"
        if power == 3:
            return "(моль/л)³"
        return f"(моль/л){to_superscript_int(power)}"


# Довідникові константи ДР (K_sp) при 25 °C (298,15 К).
# Джерела: CRC Handbook of Chemistry and Physics (104th ed.),
# IUPAC Solubility Data Series, Ю. Ю. Лурьє «Довідник з аналітичної хімії».
ELECTROLYTES: dict[str, ElectrolyteSpec] = {
    "AgCl": ElectrolyteSpec(
        id="AgCl",
        formula_unicode="AgCl",
        name_uk="аргентум(I) хлорид",
        cation_formula="Ag⁺",
        anion_formula="Cl⁻",
        cation_stoich=1,
        anion_stoich=1,
        ksp_25c=1.8e-10,  # 25 °C, CRC Handbook / Лурьє
        molar_mass_g_mol=143.32,  # IUPAC (Ag 107.8682 + Cl 35.45)
        source1_formula="AgNO₃",
        source1_name_uk="аргентум(I) нітрат",
        source2_formula="NaCl",
        source2_name_uk="натрій хлорид",
        spectator_product_formula="NaNO₃",
        solution1_rgba="rgba(226, 238, 250, 0.55)",
        solution2_rgba="rgba(224, 240, 246, 0.52)",
        precipitate_hex="#f1f5f9",
        precipitate_texture="curdy",
        precipitate_desc_uk="білий сирнистий осад",
        molecular_eq_unicode="AgNO₃ + NaCl → AgCl↓ + NaNO₃",
        net_ionic_eq_unicode="Ag⁺ + Cl⁻ → AgCl↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{AgCl}) = [\text{Ag}^+] \cdot [\text{Cl}^-]",
        q_formula_latex=r"Q = [\text{Ag}^+] \cdot [\text{Cl}^-]",
        solubility_formula_latex=r"S = \sqrt{K_{\text{sp}}}",
        default_c1_mant=1.0,
        default_c1_exp=-3,
        default_c2_mant=1.0,
        default_c2_exp=-3,
    ),
    "PbI2": ElectrolyteSpec(
        id="PbI2",
        formula_unicode="PbI₂",
        name_uk="плюмбум(II) йодид",
        cation_formula="Pb²⁺",
        anion_formula="I⁻",
        cation_stoich=1,
        anion_stoich=2,
        ksp_25c=8.5e-9,  # 25 °C, CRC Handbook
        molar_mass_g_mol=461.01,  # IUPAC (Pb 207.2 + 2 × I 126.9045)
        source1_formula="Pb(NO₃)₂",
        source1_name_uk="плюмбум(II) нітрат",
        source2_formula="KI",
        source2_name_uk="калій йодид",
        spectator_product_formula="2KNO₃",
        solution1_rgba="rgba(228, 238, 248, 0.55)",
        solution2_rgba="rgba(232, 242, 246, 0.52)",
        precipitate_hex="#eab308",
        precipitate_texture="golden_crystals",
        precipitate_desc_uk="яскраво-жовтий кристалічний осад («золотий дощ»)",
        molecular_eq_unicode="Pb(NO₃)₂ + 2KI → PbI₂↓ + 2KNO₃",
        net_ionic_eq_unicode="Pb²⁺ + 2I⁻ → PbI₂↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{PbI}_2) = [\text{Pb}^{2+}] \cdot [\text{I}^-]^2",
        q_formula_latex=r"Q = [\text{Pb}^{2+}] \cdot [\text{I}^-]^2",
        solubility_formula_latex=r"S = \sqrt[3]{\frac{K_{\text{sp}}}{4}}",
        default_c1_mant=5.0,
        default_c1_exp=-3,
        default_c2_mant=1.0,
        default_c2_exp=-2,
    ),
    "BaSO4": ElectrolyteSpec(
        id="BaSO4",
        formula_unicode="BaSO₄",
        name_uk="барій сульфат",
        cation_formula="Ba²⁺",
        anion_formula="SO₄²⁻",
        cation_stoich=1,
        anion_stoich=1,
        ksp_25c=1.1e-10,  # 25 °C, CRC Handbook / Лурьє
        molar_mass_g_mol=233.39,  # IUPAC (Ba 137.327 + S 32.06 + 4 × O 15.999)
        source1_formula="BaCl₂",
        source1_name_uk="барій хлорид",
        source2_formula="Na₂SO₄",
        source2_name_uk="натрій сульфат",
        spectator_product_formula="2NaCl",
        solution1_rgba="rgba(226, 238, 250, 0.54)",
        solution2_rgba="rgba(226, 240, 248, 0.54)",
        precipitate_hex="#f8fafc",
        precipitate_texture="fine_crystalline",
        precipitate_desc_uk="білий дрібнокристалічний осад",
        molecular_eq_unicode="BaCl₂ + Na₂SO₄ → BaSO₄↓ + 2NaCl",
        net_ionic_eq_unicode="Ba²⁺ + SO₄²⁻ → BaSO₄↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{BaSO}_4) = [\text{Ba}^{2+}] \cdot [\text{SO}_4^{2-}]",
        q_formula_latex=r"Q = [\text{Ba}^{2+}] \cdot [\text{SO}_4^{2-}]",
        solubility_formula_latex=r"S = \sqrt{K_{\text{sp}}}",
        default_c1_mant=2.0,
        default_c1_exp=-3,
        default_c2_mant=2.0,
        default_c2_exp=-3,
    ),
    "Ag2CrO4": ElectrolyteSpec(
        id="Ag2CrO4",
        formula_unicode="Ag₂CrO₄",
        name_uk="аргентум(I) хромат",
        cation_formula="Ag⁺",
        anion_formula="CrO₄²⁻",
        cation_stoich=2,
        anion_stoich=1,
        ksp_25c=1.1e-12,  # 25 °C, CRC Handbook
        molar_mass_g_mol=331.73,  # IUPAC (2 × Ag 107.8682 + Cr 51.9961 + 4 × O 15.999)
        source1_formula="AgNO₃",
        source1_name_uk="аргентум(I) нітрат",
        source2_formula="K₂CrO₄",
        source2_name_uk="калій хромат",
        spectator_product_formula="2KNO₃",
        solution1_rgba="rgba(226, 238, 250, 0.55)",
        solution2_rgba="rgba(250, 224, 71, 0.72)",
        precipitate_hex="#b91c1c",
        precipitate_texture="brick_red",
        precipitate_desc_uk="цегляно-червоний осад",
        molecular_eq_unicode="2AgNO₃ + K₂CrO₄ → Ag₂CrO₄↓ + 2KNO₃",
        net_ionic_eq_unicode="2Ag⁺ + CrO₄²⁻ → Ag₂CrO₄↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{Ag}_2\text{CrO}_4) = [\text{Ag}^+]^2 \cdot [\text{CrO}_4^{2-}]",
        q_formula_latex=r"Q = [\text{Ag}^+]^2 \cdot [\text{CrO}_4^{2-}]",
        solubility_formula_latex=r"S = \sqrt[3]{\frac{K_{\text{sp}}}{4}}",
        default_c1_mant=2.0,
        default_c1_exp=-3,
        default_c2_mant=1.0,
        default_c2_exp=-3,
    ),
    "CaCO3": ElectrolyteSpec(
        id="CaCO3",
        formula_unicode="CaCO₃",
        name_uk="кальцій карбонат",
        cation_formula="Ca²⁺",
        anion_formula="CO₃²⁻",
        cation_stoich=1,
        anion_stoich=1,
        ksp_25c=3.4e-9,  # 25 °C, CRC Handbook (кальцит)
        molar_mass_g_mol=100.09,  # IUPAC (Ca 40.078 + C 12.011 + 3 × O 15.999)
        source1_formula="CaCl₂",
        source1_name_uk="кальцій хлорид",
        source2_formula="Na₂CO₃",
        source2_name_uk="натрій карбонат",
        spectator_product_formula="2NaCl",
        solution1_rgba="rgba(226, 238, 250, 0.54)",
        solution2_rgba="rgba(228, 240, 248, 0.54)",
        precipitate_hex="#f8fafc",
        precipitate_texture="white_powder",
        precipitate_desc_uk="білий кристалічний осад",
        molecular_eq_unicode="CaCl₂ + Na₂CO₃ → CaCO₃↓ + 2NaCl",
        net_ionic_eq_unicode="Ca²⁺ + CO₃²⁻ → CaCO₃↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{CaCO}_3) = [\text{Ca}^{2+}] \cdot [\text{CO}_3^{2-}]",
        q_formula_latex=r"Q = [\text{Ca}^{2+}] \cdot [\text{CO}_3^{2-}]",
        solubility_formula_latex=r"S = \sqrt{K_{\text{sp}}}",
        default_c1_mant=5.0,
        default_c1_exp=-3,
        default_c2_mant=5.0,
        default_c2_exp=-3,
    ),
    "CuOH2": ElectrolyteSpec(
        id="CuOH2",
        formula_unicode="Cu(OH)₂",
        name_uk="купрум(II) гідроксид",
        cation_formula="Cu²⁺",
        anion_formula="OH⁻",
        cation_stoich=1,
        anion_stoich=2,
        ksp_25c=2.2e-20,  # 25 °C, CRC Handbook / Лурьє
        molar_mass_g_mol=97.56,  # IUPAC (Cu 63.546 + 2 × O 15.999 + 2 × H 1.008)
        source1_formula="CuSO₄",
        source1_name_uk="купрум(II) сульфат",
        source2_formula="NaOH",
        source2_name_uk="натрій гідроксид",
        spectator_product_formula="Na₂SO₄",
        solution1_rgba="rgba(125, 211, 252, 0.68)",
        solution2_rgba="rgba(226, 238, 248, 0.54)",
        precipitate_hex="#0284c7",
        precipitate_texture="gelatinous",
        precipitate_desc_uk="блакитний драглистий осад",
        molecular_eq_unicode="CuSO₄ + 2NaOH → Cu(OH)₂↓ + Na₂SO₄",
        net_ionic_eq_unicode="Cu²⁺ + 2OH⁻ → Cu(OH)₂↓",
        ksp_formula_latex=r"K_{\text{sp}}(\text{Cu(OH)}_2) = [\text{Cu}^{2+}] \cdot [\text{OH}^-]^2",
        q_formula_latex=r"Q = [\text{Cu}^{2+}] \cdot [\text{OH}^-]^2",
        solubility_formula_latex=r"S = \sqrt[3]{\frac{K_{\text{sp}}}{4}}",
        default_c1_mant=1.0,
        default_c1_exp=-2,
        default_c2_mant=2.0,
        default_c2_exp=-2,
    ),
}

ELECTROLYTE_ORDER_LIST: tuple[str, ...] = (
    "AgCl",
    "PbI2",
    "BaSO4",
    "Ag2CrO4",
    "CaCO3",
    "CuOH2",
)


@dataclass(frozen=True)
class SolubilityMixResult:
    """Повний результат змішування розчинів і розрахунку осадження."""

    electrolyte: ElectrolyteSpec
    v1_ml: float
    c1_mol_l: float
    v2_ml: float
    c2_mol_l: float
    v_total_ml: float
    common_ion_conc_mol_l: float
    common_ion_role: CommonIonRole
    c_cation_initial: float
    c_anion_initial: float
    ionic_product_q: float
    ksp: float
    status: PrecipitationStatus
    will_precipitate: bool
    status_label_uk: str
    extent_mol_l: float
    precipitate_moles: float
    precipitate_mass_g: float
    precipitate_mass_mg: float
    c_cation_eq: float
    c_anion_eq: float
    molar_solubility_pure_mol_l: float
    molar_solubility_common_mol_l: float
    molar_solubility_active_mol_l: float
    solubility_reduction_factor: float


def fmt_ua(value: float, digits: int = 2) -> str:
    """Форматує число з десятковою комою для українського інтерфейсу."""
    return f"{value:.{digits}f}".replace(".", ",")


def get_electrolyte(electrolyte_id: str) -> ElectrolyteSpec:
    """Повертає специфікацію малорозчинної сполуки за ідентифікатором."""
    if electrolyte_id not in ELECTROLYTES:
        raise KeyError(f"Невідома малорозчинна сполука: {electrolyte_id!r}")
    return ELECTROLYTES[electrolyte_id]


def ionic_product(spec: ElectrolyteSpec, c_cation: float, c_anion: float) -> float:
    """Обчислює йонний добуток Q = [M]ᵐ · [X]ⁿ."""
    if c_cation < 0.0 or c_anion < 0.0:
        raise ValueError("Концентрації йонів не можуть бути від'ємними.")
    if c_cation == 0.0 or c_anion == 0.0:
        return 0.0
    return (float(c_cation) ** spec.cation_stoich) * (float(c_anion) ** spec.anion_stoich)


def molar_solubility_pure(spec: ElectrolyteSpec) -> float:
    """Точна молярна розчинність S₀ (моль/л) у чистій воді при 25 °C."""
    m = spec.cation_stoich
    n = spec.anion_stoich
    denom = float((m**m) * (n**n))
    return (spec.ksp_25c / denom) ** (1.0 / float(m + n))


def molar_solubility_common_ion(
    spec: ElectrolyteSpec,
    common_conc_mol_l: float,
    role: CommonIonRole = "anion",
) -> float:
    """Точна молярна розчинність S (моль/л) у присутності спільного йона.

    Розв'язується у логарифмічному просторі u = ln(S) методом Брента:
    - role == "anion":  (m·S)ᵐ · (c_сп + n·S)ⁿ = ДР
    - role == "cation": (c_сп + m·S)ᵐ · (n·S)ⁿ = ДР
    """
    c_sp = float(common_conc_mol_l)
    if not math.isfinite(c_sp) or c_sp < 0.0:
        raise ValueError("Концентрація спільного йона не може бути від'ємною.")
    if c_sp == 0.0:
        return molar_solubility_pure(spec)

    m = float(spec.cation_stoich)
    n = float(spec.anion_stoich)
    ln_ksp = math.log(spec.ksp_25c)

    def residual(u: float) -> float:
        s = math.exp(u)
        if role == "cation":
            c_m = c_sp + m * s
            c_x = n * s
        else:
            c_m = m * s
            c_x = c_sp + n * s
        return m * math.log(c_m) + n * math.log(c_x) - ln_ksp

    s0 = molar_solubility_pure(spec)
    u_hi = math.log(s0) + 1.0
    u_lo = u_hi - 5.0
    while residual(u_lo) > 0.0:
        u_lo -= 5.0
        if u_lo < -200.0:
            return math.exp(u_lo)

    u_root = brentq(residual, u_lo, u_hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    return math.exp(u_root)


def min_precipitant_concentration(
    spec: ElectrolyteSpec,
    known_ion_conc_mol_l: float,
    target_role: CommonIonRole = "anion",
) -> float:
    """Мінімальна концентрація осаджувача (моль/л) для початку утворення осаду."""
    c_known = float(known_ion_conc_mol_l)
    if not math.isfinite(c_known) or c_known <= 0.0:
        raise ValueError("Відома концентрація йона має бути додатною.")

    m = float(spec.cation_stoich)
    n = float(spec.anion_stoich)
    if target_role == "anion":
        return (spec.ksp_25c / (c_known**m)) ** (1.0 / n)
    return (spec.ksp_25c / (c_known**n)) ** (1.0 / m)


def _solve_precipitation_extent(
    spec: ElectrolyteSpec,
    c_m0: float,
    c_x0: float,
) -> float:
    """Точний розв'язок x (моль/л) для (c_M0 − m·x)ᵐ · (c_X0 − n·x)ⁿ = ДР.

    Використовує заміну r = x_max − x > 0 у логарифмічному просторі u = ln(r),
    щоб уникнути втрати значущих цифр біля повного вичерпання лімітуючого йона.
    """
    m = float(spec.cation_stoich)
    n = float(spec.anion_stoich)
    x_max = min(c_m0 / m, c_x0 / n)
    if x_max <= 0.0:
        return 0.0

    delta_m = max(0.0, c_m0 - m * x_max)
    delta_x = max(0.0, c_x0 - n * x_max)
    ln_ksp = math.log(spec.ksp_25c)

    def residual(u: float) -> float:
        r = math.exp(u)
        c_m = delta_m + m * r
        c_x = delta_x + n * r
        return m * math.log(c_m) + n * math.log(c_x) - ln_ksp

    u_hi = math.log(x_max)
    if residual(u_hi) <= 0.0:
        return 0.0

    u_lo = u_hi - 5.0
    while residual(u_lo) > 0.0:
        u_lo -= 5.0
        if u_lo < -220.0:
            return x_max

    u_root = brentq(residual, u_lo, u_hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    r_root = math.exp(u_root)
    return max(0.0, min(x_max, x_max - r_root))


def simulate_precipitation(
    electrolyte_id: str,
    v1_ml: float,
    c1_mol_l: float,
    v2_ml: float,
    c2_mol_l: float,
    common_ion_conc_mol_l: float = 0.0,
    common_ion_role: CommonIonRole = "anion",
) -> SolubilityMixResult:
    """Розраховує стан системи після змішування двох розчинів при 25 °C."""
    spec = get_electrolyte(electrolyte_id)
    v1 = float(v1_ml)
    v2 = float(v2_ml)
    c1 = float(c1_mol_l)
    c2 = float(c2_mol_l)
    c_sp = float(common_ion_conc_mol_l)

    if not math.isfinite(v1) or v1 <= 0.0:
        raise ValueError("Об'єм розчину 1 (V₁) має бути більшим за 0 мл.")
    if not math.isfinite(v2) or v2 <= 0.0:
        raise ValueError("Об'єм розчину 2 (V₂) має бути більшим за 0 мл.")
    if not math.isfinite(c1) or c1 < 0.0:
        raise ValueError("Концентрація розчину 1 (c₁) не може бути від'ємною.")
    if not math.isfinite(c2) or c2 < 0.0:
        raise ValueError("Концентрація розчину 2 (c₂) не може бути від'ємною.")
    if not math.isfinite(c_sp) or c_sp < 0.0:
        raise ValueError("Концентрація спільного йона не може бути від'ємною.")

    v_total_ml = v1 + v2
    v_total_l = v_total_ml / 1000.0

    # Початкові концентрації йонів після змішування та розбавлення.
    c_m0 = (c1 * v1) / v_total_ml
    c_x0 = (c2 * v2) / v_total_ml
    if c_sp > 0.0:
        if common_ion_role == "cation":
            c_m0 += c_sp
        else:
            c_x0 += c_sp

    q_val = ionic_product(spec, c_m0, c_x0)
    ksp = spec.ksp_25c

    if q_val > ksp * (1.0 + 1e-6):
        status: PrecipitationStatus = "precipitate"
        will_precipitate = True
        status_label_uk = f"Q > ДР — утворюється {spec.precipitate_desc_uk}"
        extent = _solve_precipitation_extent(spec, c_m0, c_x0)
    elif q_val >= ksp * (1.0 - 1e-6) and q_val > 0.0:
        status = "saturated"
        will_precipitate = False
        status_label_uk = "Q = ДР — насичений розчин (на межі осадження)"
        extent = 0.0
    else:
        status = "unsaturated"
        will_precipitate = False
        status_label_uk = "Q < ДР — ненасичений розчин, осад не утворюється"
        extent = 0.0

    m = float(spec.cation_stoich)
    n = float(spec.anion_stoich)
    c_m_eq = max(0.0, c_m0 - m * extent)
    c_x_eq = max(0.0, c_x0 - n * extent)
    precip_moles = extent * v_total_l
    precip_mass_g = precip_moles * spec.molar_mass_g_mol
    precip_mass_mg = precip_mass_g * 1000.0

    s_pure = molar_solubility_pure(spec)
    s_common = molar_solubility_common_ion(spec, c_sp, role=common_ion_role) if c_sp > 0.0 else s_pure
    s_active = s_common if c_sp > 0.0 else s_pure
    reduction = (s_pure / s_active) if s_active > 0.0 else 1.0

    return SolubilityMixResult(
        electrolyte=spec,
        v1_ml=v1,
        c1_mol_l=c1,
        v2_ml=v2,
        c2_mol_l=c2,
        v_total_ml=v_total_ml,
        common_ion_conc_mol_l=c_sp,
        common_ion_role=common_ion_role,
        c_cation_initial=c_m0,
        c_anion_initial=c_x0,
        ionic_product_q=q_val,
        ksp=ksp,
        status=status,
        will_precipitate=will_precipitate,
        status_label_uk=status_label_uk,
        extent_mol_l=extent,
        precipitate_moles=precip_moles,
        precipitate_mass_g=precip_mass_g,
        precipitate_mass_mg=precip_mass_mg,
        c_cation_eq=c_m_eq,
        c_anion_eq=c_x_eq,
        molar_solubility_pure_mol_l=s_pure,
        molar_solubility_common_mol_l=s_common,
        molar_solubility_active_mol_l=s_active,
        solubility_reduction_factor=reduction,
    )


def format_mass_ua(mass_g: float) -> str:
    """Форматує масу осаду в мг або г із десятковою комою (без сирих ^)."""
    if mass_g <= 0.0:
        return "0,00 мг"
    mass_mg = mass_g * 1000.0
    if mass_mg < 0.01:
        return f"{format_scientific_ua(mass_mg)} мг"
    if mass_mg < 1000.0:
        return f"{fmt_ua(mass_mg, 2)} мг"
    return f"{fmt_ua(mass_g, 3)} г"
