"""База реагентів та кислотно-основних індикаторів для ChemBench.

Усі константи наведено для стандартної температури 25 °C (298,15 K).
Модуль містить виключно чисті структури даних без залежності від Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# Іонний добуток води K_w при 25 °C (298,15 K), моль²/л².
# Джерело: IUPAC Green Book; CRC Handbook of Chemistry and Physics, 104th ed.
KW_25C: float = 1.0e-14


@dataclass(frozen=True)
class Reagent:
    """Опис кислоти або основи для розрахунків рівноваг у водних розчинах."""

    id: str
    name_uk: str
    formula_unicode: str
    formula_html: str
    category: Literal["acid", "base"]
    strength: Literal["strong", "weak"]
    strong_equivalents: int
    weak_pk_values: tuple[float, ...]
    description_uk: str
    # Константи pKa спряженої поліпротонної системи (наприклад, H₂CO₃/HCO₃⁻/CO₃²⁻)
    # для точного розрахунку балансу зарядів через частки форм α₀, α₁, α₂.
    species_pka_values: tuple[float, ...] = ()
    # Кількість зарядів протиіонів на 1 моль солі-основи (NaHCO₃ → 1, Na₂CO₃ → 2).
    counter_cation_equivalents: int = 0

    @property
    def total_equivalents(self) -> int:
        """Повна стехіометрична кількість еквівалентів на 1 моль речовини."""
        return self.strong_equivalents + len(self.weak_pk_values)

    @property
    def display_label(self) -> str:
        """Позначення реагенту для елементів інтерфейсу."""
        return f"{self.formula_unicode} — {self.name_uk}"


@dataclass(frozen=True)
class Indicator:
    """Опис кислотно-основного індикатора для візуалізації та оцінки титрування."""

    id: str
    name_uk: str
    pk_in: float
    ph_min: float
    ph_max: float
    color_transition_uk: str
    acid_rgba: tuple[int, int, int, float]
    base_rgba: tuple[int, int, int, float]
    colorless_acid_form: bool
    description_uk: str
    # Проміжний колір при частці основної форми f = 0,5 для триточкової інтерполяції.
    mid_rgba: tuple[int, int, int, float] | None = None

    @property
    def display_label(self) -> str:
        """Позначення індикатора для елементів інтерфейсу."""
        ph_min_str = f"{self.ph_min:.1f}".replace(".", ",")
        ph_max_str = f"{self.ph_max:.1f}".replace(".", ",")
        return f"{self.name_uk} (pH {ph_min_str}–{ph_max_str})"


# Табличні значення pKa кислот при 25 °C (298,15 K).
# Джерело: CRC Handbook of Chemistry and Physics (Dissociation Constants of Inorganic
# and Organic Acids and Bases in Aqueous Solution); рекомендації IUPAC.
ACIDS: dict[str, Reagent] = {
    "HCl": Reagent(
        id="HCl",
        name_uk="Хлоридна кислота",
        formula_unicode="HCl",
        formula_html="HCl",
        category="acid",
        strength="strong",
        strong_equivalents=1,
        weak_pk_values=(),
        description_uk="Сильна одноосновна кислота (повна дисоціація у водному розчині при 25 °C).",
    ),
    "HNO3": Reagent(
        id="HNO3",
        name_uk="Нітратна кислота",
        formula_unicode="HNO₃",
        formula_html="HNO<sub>3</sub>",
        category="acid",
        strength="strong",
        strong_equivalents=1,
        weak_pk_values=(),
        description_uk="Сильна одноосновна кислота (повна дисоціація у водному розчині при 25 °C).",
    ),
    "H2SO4": Reagent(
        id="H2SO4",
        name_uk="Сульфатна кислота",
        formula_unicode="H₂SO₄",
        formula_html="H<sub>2</sub>SO<sub>4</sub>",
        category="acid",
        strength="strong",
        strong_equivalents=1,
        # Другий ступінь дисоціації HSO₄⁻ ⇌ H⁺ + SO₄²⁻: pKa2 = 1,99 при 25 °C.
        # Джерело: CRC Handbook of Chemistry and Physics; NIST.
        weak_pk_values=(1.99,),
        description_uk=(
            "Двохосновна кислота: перший ступінь дисоціації сильний, "
            "другий — слабкий (показник константи дисоціації другого ступеня 1,99 при 25 °C)."
        ),
    ),
    "CH3COOH": Reagent(
        id="CH3COOH",
        name_uk="Етанова (оцтова) кислота",
        formula_unicode="CH₃COOH",
        formula_html="CH<sub>3</sub>COOH",
        category="acid",
        strength="weak",
        strong_equivalents=0,
        # pKa = 4,76 при 25 °C. Джерело: CRC Handbook of Chemistry and Physics; IUPAC.
        weak_pk_values=(4.76,),
        description_uk="Слабка одноосновна карбонова кислота (pKₐ = 4,76 при 25 °C).",
    ),
    "HCOOH": Reagent(
        id="HCOOH",
        name_uk="Метанова (мурашина) кислота",
        formula_unicode="HCOOH",
        formula_html="HCOOH",
        category="acid",
        strength="weak",
        strong_equivalents=0,
        # pKa = 3,75 при 25 °C. Джерело: CRC Handbook of Chemistry and Physics; IUPAC.
        weak_pk_values=(3.75,),
        description_uk="Слабка одноосновна карбонова кислота (pKₐ = 3,75 при 25 °C).",
    ),
    "HF": Reagent(
        id="HF",
        name_uk="Флуоридна кислота",
        formula_unicode="HF",
        formula_html="HF",
        category="acid",
        strength="weak",
        strong_equivalents=0,
        # pKa = 3,17 при 25 °C. Джерело: CRC Handbook of Chemistry and Physics; IUPAC.
        weak_pk_values=(3.17,),
        description_uk="Слабка одноосновна безоксигенова кислота (pKₐ = 3,17 при 25 °C).",
    ),
    "C6H5COOH": Reagent(
        id="C6H5COOH",
        name_uk="Бензойна кислота",
        formula_unicode="C₆H₅COOH",
        formula_html="C<sub>6</sub>H<sub>5</sub>COOH",
        category="acid",
        strength="weak",
        strong_equivalents=0,
        # pKa = 4,20 при 25 °C. Джерело: CRC Handbook of Chemistry and Physics; IUPAC.
        weak_pk_values=(4.20,),
        description_uk="Слабка ароматична карбонова кислота (pKₐ = 4,20 при 25 °C).",
    ),
    "H2C2O4": Reagent(
        id="H2C2O4",
        name_uk="Щавлева (етандіова) кислота",
        formula_unicode="H₂C₂O₄",
        formula_html="H<sub>2</sub>C<sub>2</sub>O<sub>4</sub>",
        category="acid",
        strength="weak",
        strong_equivalents=0,
        # pKa1 = 1,25; pKa2 = 4,27 при 25 °C. Джерело: CRC Handbook of Chemistry and Physics; IUPAC.
        weak_pk_values=(1.25, 4.27),
        description_uk=(
            "Двохосновна слабка карбонова кислота "
            "(pKₐ₁ = 1,25; pKₐ₂ = 4,27 при 25 °C)."
        ),
    ),
}

# Табличні значення pKb основ при 25 °C (298,15 K).
# Джерело: CRC Handbook of Chemistry and Physics; рекомендації IUPAC.
BASES: dict[str, Reagent] = {
    "NaOH": Reagent(
        id="NaOH",
        name_uk="Натрій гідроксид",
        formula_unicode="NaOH",
        formula_html="NaOH",
        category="base",
        strength="strong",
        strong_equivalents=1,
        weak_pk_values=(),
        description_uk="Сильна однокислотна основа (повна дисоціація у водному розчині при 25 °C).",
    ),
    "KOH": Reagent(
        id="KOH",
        name_uk="Калій гідроксид",
        formula_unicode="KOH",
        formula_html="KOH",
        category="base",
        strength="strong",
        strong_equivalents=1,
        weak_pk_values=(),
        description_uk="Сильна однокислотна основа (повна дисоціація у водному розчині при 25 °C).",
    ),
    "NH3_H2O": Reagent(
        id="NH3_H2O",
        name_uk="Водний розчин амоніаку (амоній гідроксид)",
        formula_unicode="NH₃·H₂O",
        formula_html="NH<sub>3</sub>&middot;H<sub>2</sub>O",
        category="base",
        strength="weak",
        strong_equivalents=0,
        # pKb = 4,75 при 25 °C (pKa(NH₄⁺) = 9,25). Джерело: CRC Handbook; IUPAC.
        weak_pk_values=(4.75,),
        description_uk="Слабка однокислотна основа (показник константи основності 4,75 при 25 °C).",
    ),
    "CH3NH2": Reagent(
        id="CH3NH2",
        name_uk="Метиламін",
        formula_unicode="CH₃NH₂",
        formula_html="CH<sub>3</sub>NH<sub>2</sub>",
        category="base",
        strength="weak",
        strong_equivalents=0,
        # pKb = 3,36 при 25 °C (pKa(CH₃NH₃⁺) = 10,64). Джерело: CRC Handbook; IUPAC.
        weak_pk_values=(3.36,),
        description_uk="Слабка органічна основа — первинний амін (показник константи основності 3,36 при 25 °C).",
    ),
    "C5H5N": Reagent(
        id="C5H5N",
        name_uk="Піридин",
        formula_unicode="C₅H₅N",
        formula_html="C<sub>5</sub>H<sub>5</sub>N",
        category="base",
        strength="weak",
        strong_equivalents=0,
        # pKb = 8,77 при 25 °C (pKa(C₅H₅NH⁺) = 5,23). Джерело: CRC Handbook; IUPAC.
        weak_pk_values=(8.77,),
        description_uk="Дуже слабка гетероциклічна ароматична основа (показник константи основності 8,77 при 25 °C).",
    ),
    "NaHCO3": Reagent(
        id="NaHCO3",
        name_uk="Натрій гідрогенкарбонат (гідрокарбонат натрію)",
        formula_unicode="NaHCO₃",
        formula_html="NaHCO<sub>3</sub>",
        category="base",
        strength="weak",
        strong_equivalents=0,
        # Карбонатна система при 25 °C: pKa1(H₂CO₃) = 6,35; pKa2(HCO₃⁻) = 10,33;
        # pKb(HCO₃⁻) = 14,00 - 6,35 = 7,65. Джерело: CRC Handbook; IUPAC.
        weak_pk_values=(7.65,),
        species_pka_values=(6.35, 10.33),
        counter_cation_equivalents=1,
        description_uk=(
            "Однокислотна гідролізна основа-амфоліт "
            "(карбонатна система: pKₐ₁ = 6,35; pKₐ₂ = 10,33; "
            "показник константи основності 7,65 при 25 °C)."
        ),
    ),
    "Na2CO3": Reagent(
        id="Na2CO3",
        name_uk="Натрій карбонат",
        formula_unicode="Na₂CO₃",
        formula_html="Na<sub>2</sub>CO<sub>3</sub>",
        category="base",
        strength="weak",
        strong_equivalents=0,
        # Карбонатна система при 25 °C: pKa1(H₂CO₃) = 6,35; pKa2(HCO₃⁻) = 10,33;
        # pKb1(CO₃²⁻) = 14,00 - 10,33 = 3,67; pKb2(HCO₃⁻) = 14,00 - 6,35 = 7,65.
        # Джерело: CRC Handbook; IUPAC.
        weak_pk_values=(3.67, 7.65),
        species_pka_values=(6.35, 10.33),
        counter_cation_equivalents=2,
        description_uk=(
            "Двохкислотна слабка гідролізна основа "
            "(карбонатна система: pKₐ₁ = 6,35; pKₐ₂ = 10,33; "
            "показники констант основності 3,67 та 7,65 при 25 °C)."
        ),
    ),
}

REAGENTS: dict[str, Reagent] = {**ACIDS, **BASES}

# Табличні значення pK_In та інтервалів переходу індикаторів при 25 °C (298,15 K).
# Джерело: CRC Handbook of Chemistry and Physics; D. A. Skoog et al., Fundamentals of Analytical Chemistry.
INDICATORS: dict[str, Indicator] = {
    "phenolphthalein": Indicator(
        id="phenolphthalein",
        name_uk="Фенолфталеїн",
        pk_in=9.3,
        ph_min=8.2,
        ph_max=10.0,
        color_transition_uk="безбарвний → рожево-малиновий",
        # У кислому та нейтральному середовищі — прозорий водний відтінок.
        acid_rgba=(220, 238, 248, 0.14),
        # В основному середовищі — насичений рожево-малиновий.
        base_rgba=(216, 18, 114, 0.82),
        colorless_acid_form=True,
        description_uk=(
            "Інтервал переходу pH 8,2–10,0 (безбарвний → рожево-малиновий); "
            "показник константи рівноваги індикатора 9,3 при 25 °C."
        ),
    ),
    "methyl_orange": Indicator(
        id="methyl_orange",
        name_uk="Метиловий оранжевий",
        pk_in=3.7,
        ph_min=3.1,
        ph_max=4.4,
        color_transition_uk="червоний → оранжевий → жовтий",
        # Кисла форма — червона, основна форма — жовта; проміжна (f ≈ 0,5) — оранжева.
        acid_rgba=(224, 34, 34, 0.78),
        base_rgba=(248, 206, 28, 0.70),
        colorless_acid_form=False,
        description_uk=(
            "Інтервал переходу pH 3,1–4,4 (червоний → оранжевий → жовтий); "
            "показник константи рівноваги індикатора 3,7 при 25 °C."
        ),
    ),
    "methyl_red": Indicator(
        id="methyl_red",
        name_uk="Метиловий червоний",
        # pK_In = 5,1 при 25 °C. Джерело: CRC Handbook; Skoog et al.
        pk_in=5.1,
        ph_min=4.4,
        ph_max=6.2,
        color_transition_uk="червоний → оранжевий → жовтий",
        # Триточковий перехід: #D92638 → #F28522 → #F2CE24.
        acid_rgba=(217, 38, 56, 0.78),
        mid_rgba=(242, 133, 34, 0.76),
        base_rgba=(242, 206, 36, 0.72),
        colorless_acid_form=False,
        description_uk=(
            "Інтервал переходу pH 4,4–6,2 (червоний → оранжевий → жовтий); "
            "показник константи рівноваги індикатора 5,1 при 25 °C."
        ),
    ),
    "bromothymol_blue": Indicator(
        id="bromothymol_blue",
        name_uk="Бромтимоловий синій",
        # pK_In = 7,1 при 25 °C. Джерело: CRC Handbook; Skoog et al.
        pk_in=7.1,
        ph_min=6.0,
        ph_max=7.6,
        color_transition_uk="жовтий → зелений → синій",
        # Триточковий перехід: #F2CE24 → #26A65B → #1E64D8 (яскраво-зелений при pH ≈ 7,0–7,1).
        acid_rgba=(242, 206, 36, 0.74),
        mid_rgba=(38, 166, 91, 0.78),
        base_rgba=(30, 100, 216, 0.80),
        colorless_acid_form=False,
        description_uk=(
            "Інтервал переходу pH 6,0–7,6 (жовтий → зелений → синій); "
            "показник константи рівноваги індикатора 7,1 при 25 °C."
        ),
    ),
}


def get_reagent(reagent_id: str) -> Reagent:
    """Повертає реагент за його ідентифікатором або піднімає KeyError."""
    if reagent_id not in REAGENTS:
        raise KeyError(f"Невідомий реагент: {reagent_id!r}")
    return REAGENTS[reagent_id]


def get_indicator(indicator_id: str) -> Indicator:
    """Повертає індикатор за його ідентифікатором або піднімає KeyError."""
    if indicator_id not in INDICATORS:
        raise KeyError(f"Невідомий індикатор: {indicator_id!r}")
    return INDICATORS[indicator_id]
