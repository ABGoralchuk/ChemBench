"""Банк задач і логіка оцінювання для модуля «Газові закони» у ChemBench.

Усі 12 фіксованих варіантів і генератор випадкових зразків суворо узгоджені
з рівнянням стану ідеального газу PV = nRT та програмою МОН України:
- ізотермічний процес (T = const) — закон Бойля–Маріотта;
- ізобарний процес (P = const) — закон Гей-Люссака;
- ізохорний процес (V = const) — закон Шарля.

Модуль не залежить від Streamlit.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

from core.gas_laws_engine import (
    KELVIN_OFFSET,
    PROCESS_CATALOG,
    R_KPA_L,
    GasState,
    ProcessType,
    celsius_to_kelvin,
    fmt_ua,
    kelvin_to_celsius,
    make_gas_state,
    solve_isobaric,
    solve_isochoric,
    solve_isothermal,
)

TargetParam = Literal["P2", "V2", "T2_K", "t2_C"]
CriterionStatus = Literal["excellent", "passed", "warning", "error"]
OverallStatus = Literal["excellent", "passed", "failed"]


@dataclass(frozen=True)
class GasTask:
    """Опис однієї розрахункової задачі на газові закони."""

    id: str
    variant_number: int | None
    title_uk: str
    process_type: ProcessType
    target_param: TargetParam
    temp_given_in_celsius: bool
    n_mol: float
    state1: GasState
    state2: GasState
    prompt_uk: str
    target_symbol_uk: str
    target_unit_uk: str
    expected_answer: float
    celsius_trap_answer: float | None = None
    kelvin_instead_of_celsius_answer: float | None = None


@dataclass(frozen=True)
class GasCriterionResult:
    """Результат перевірки одного критерію оцінювання задачі на газові закони."""

    key: Literal["law", "kelvin", "calculation"]
    title_uk: str
    status: CriterionStatus
    summary_uk: str
    detail_uk: str


@dataclass(frozen=True)
class GasTaskEvaluation:
    """Повний результат перевірки відповіді студента у режимі «Задача»."""

    task: GasTask
    selected_process: ProcessType
    student_answer: float
    expected_answer: float
    rel_error_pct: float
    abs_error: float
    detected_celsius_error: bool
    law_criterion: GasCriterionResult
    kelvin_criterion: GasCriterionResult
    calculation_criterion: GasCriterionResult
    overall_passed: bool
    overall_status: OverallStatus
    overall_summary_uk: str

    @property
    def criteria(self) -> tuple[GasCriterionResult, ...]:
        """Повертає всі 3 критерії оцінювання у фіксованому порядку."""
        return (self.law_criterion, self.kelvin_criterion, self.calculation_criterion)


def _target_meta(target: TargetParam) -> tuple[str, str]:
    if target == "P2":
        return ("P₂", "кПа")
    if target == "V2":
        return ("V₂", "л")
    if target == "T2_K":
        return ("T₂", "К")
    return ("t₂", "°C")


def _build_prompt(
    process_type: ProcessType,
    target_param: TargetParam,
    state1: GasState,
    state2: GasState,
    temp_given_in_celsius: bool,
) -> str:
    """Формує чітку літературну умову задачі українською мовою."""
    p1, v1, t1_k, t1_c = (
        fmt_ua(state1.pressure_kpa, 1),
        fmt_ua(state1.volume_l, 1),
        fmt_ua(state1.temp_k, 1),
        fmt_ua(state1.temp_c, 1),
    )
    p2, v2, t2_k, t2_c = (
        fmt_ua(state2.pressure_kpa, 1),
        fmt_ua(state2.volume_l, 1),
        fmt_ua(state2.temp_k, 1),
        fmt_ua(state2.temp_c, 1),
    )
    t1_txt = f"t₁ = {t1_c} °C" if temp_given_in_celsius else f"T₁ = {t1_k} К"
    t2_txt = f"t₂ = {t2_c} °C" if temp_given_in_celsius else f"T₂ = {t2_k} К"

    if process_type == "isothermal":
        if target_param == "P2":
            return (
                f"Ідеальний газ за сталої температури ({t1_txt}) займає об'єм V₁ = {v1} л "
                f"під тиском P₁ = {p1} кПа. Газ стиснули або розширили до об'єму V₂ = {v2} л. "
                "Визначте кінцевий тиск P₂ (кПа)."
            )
        return (
            f"Ідеальний газ за сталої температури ({t1_txt}) має тиск P₁ = {p1} кПа "
            f"та об'єм V₁ = {v1} л. Тиск змінили до P₂ = {p2} кПа. "
            "Визначте кінцевий об'єм V₂ (л)."
        )

    if process_type == "isobaric":
        if target_param == "V2":
            return (
                f"За сталого тиску (P = {p1} кПа) ідеальний газ займає об'єм V₁ = {v1} л "
                f"при температурі {t1_txt}. Температуру змінили до {t2_txt}. "
                "Визначте кінцевий об'єм V₂ (л)."
            )
        if target_param == "T2_K":
            return (
                f"За сталого тиску (P = {p1} кПа) ідеальний газ займає об'єм V₁ = {v1} л "
                f"при температурі {t1_txt}. Об'єм змінили до V₂ = {v2} л. "
                "Визначте кінцеву абсолютну температуру T₂ (К)."
            )
        return (
            f"За сталого тиску (P = {p1} кПа) ідеальний газ займає об'єм V₁ = {v1} л "
            f"при температурі {t1_txt}. Об'єм змінили до V₂ = {v2} л. "
            "Визначте кінцеву температуру t₂ (°C)."
        )

    # isochoric
    if target_param == "P2":
        return (
            f"У герметичній посудині сталого об'єму (V = {v1} л) ідеальний газ має тиск "
            f"P₁ = {p1} кПа при температурі {t1_txt}. Температуру змінили до {t2_txt}. "
            "Визначте кінцевий тиск P₂ (кПа)."
        )
    if target_param == "T2_K":
        return (
            f"У герметичній посудині сталого об'єму (V = {v1} л) ідеальний газ має тиск "
            f"P₁ = {p1} кПа при температурі {t1_txt}. Тиск змінили до P₂ = {p2} кПа. "
            "Визначте кінцеву абсолютну температуру T₂ (К)."
        )
    return (
        f"У герметичній посудині сталого об'єму (V = {v1} л) ідеальний газ має тиск "
        f"P₁ = {p1} кПа при температурі {t1_txt}. Тиск змінили до P₂ = {p2} кПа. "
        "Визначте кінцеву температуру t₂ (°C)."
    )


def _make_task(
    *,
    task_id: str,
    variant_number: int | None,
    title_uk: str,
    process_type: ProcessType,
    target_param: TargetParam,
    p1_kpa: float,
    v1_l: float,
    t1_k: float,
    param2_value: float,
    temp_given_in_celsius: bool,
) -> GasTask:
    n_mol = (p1_kpa * v1_l) / (R_KPA_L * t1_k)
    state1 = make_gas_state(n_mol, pressure_kpa=p1_kpa, volume_l=v1_l)

    if process_type == "isothermal":
        if target_param == "P2":
            v2_l = param2_value
            p2_kpa = solve_isothermal(p1_kpa, v1_l, v2_l=v2_l)
        else:
            p2_kpa = param2_value
            v2_l = solve_isothermal(p1_kpa, v1_l, p2_kpa=p2_kpa)
        state2 = make_gas_state(n_mol, pressure_kpa=p2_kpa, volume_l=v2_l)
    elif process_type == "isobaric":
        if target_param == "V2":
            t2_k = param2_value
            v2_l = solve_isobaric(v1_l, t1_k, t2_k=t2_k)
        else:
            v2_l = param2_value
            t2_k = solve_isobaric(v1_l, t1_k, v2_l=v2_l)
        state2 = make_gas_state(n_mol, pressure_kpa=p1_kpa, temp_k=t2_k)
    else:  # isochoric
        if target_param == "P2":
            t2_k = param2_value
            p2_kpa = solve_isochoric(p1_kpa, t1_k, t2_k=t2_k)
        else:
            p2_kpa = param2_value
            t2_k = solve_isochoric(p1_kpa, t1_k, p2_kpa=p2_kpa)
        state2 = make_gas_state(n_mol, volume_l=v1_l, temp_k=t2_k)

    if target_param == "P2":
        expected = state2.pressure_kpa
    elif target_param == "V2":
        expected = state2.volume_l
    elif target_param == "T2_K":
        expected = state2.temp_k
    else:
        expected = state2.temp_c

    # Обчислення типової пастки підстановки °C замість К (якщо t₁ і t₂ задані в °C).
    celsius_trap: float | None = None
    kelvin_instead_c: float | None = None
    if temp_given_in_celsius and process_type in ("isobaric", "isochoric"):
        t1_c = state1.temp_c
        t2_c = state2.temp_c
        if abs(t1_c) > 1e-6:
            if target_param == "V2":
                celsius_trap = state1.volume_l * (t2_c / t1_c)
            elif target_param == "P2":
                celsius_trap = state1.pressure_kpa * (t2_c / t1_c)
            elif target_param in ("T2_K", "t2_C"):
                ratio = (
                    state2.volume_l / state1.volume_l
                    if process_type == "isobaric"
                    else state2.pressure_kpa / state1.pressure_kpa
                )
                celsius_trap = t1_c * ratio
        if target_param == "t2_C":
            kelvin_instead_c = state2.temp_k

    sym, unit = _target_meta(target_param)
    prompt = _build_prompt(process_type, target_param, state1, state2, temp_given_in_celsius)
    return GasTask(
        id=task_id,
        variant_number=variant_number,
        title_uk=title_uk,
        process_type=process_type,
        target_param=target_param,
        temp_given_in_celsius=temp_given_in_celsius,
        n_mol=n_mol,
        state1=state1,
        state2=state2,
        prompt_uk=prompt,
        target_symbol_uk=sym,
        target_unit_uk=unit,
        expected_answer=float(expected),
        celsius_trap_answer=celsius_trap,
        kelvin_instead_of_celsius_answer=kelvin_instead_c,
    )


def _variant(
    number: int,
    process_type: ProcessType,
    target_param: TargetParam,
    p1_kpa: float,
    v1_l: float,
    t1_k: float,
    param2_value: float,
    temp_given_in_celsius: bool,
) -> GasTask:
    return _make_task(
        task_id=f"G{number:02d}",
        variant_number=number,
        title_uk=f"Варіант № {number}",
        process_type=process_type,
        target_param=target_param,
        p1_kpa=p1_kpa,
        v1_l=v1_l,
        t1_k=t1_k,
        param2_value=param2_value,
        temp_given_in_celsius=temp_given_in_celsius,
    )


# 12 продуманих фіксованих варіантів (по 4 на кожний із 3 законів).
GAS_TASK_VARIANTS: tuple[GasTask, ...] = (
    # --- 4 ізотермічні (закон Бойля–Маріотта) ---
    _variant(1, "isothermal", "P2", 100.0, 20.0, celsius_to_kelvin(25.0), 8.0, True),
    _variant(2, "isothermal", "V2", 150.0, 12.0, celsius_to_kelvin(20.0), 60.0, True),
    _variant(3, "isothermal", "P2", 240.0, 15.0, celsius_to_kelvin(27.0), 40.0, True),
    _variant(4, "isothermal", "V2", 120.0, 25.0, celsius_to_kelvin(25.0), 200.0, True),
    # --- 4 ізобарні (закон Гей-Люссака) ---
    _variant(5, "isobaric", "V2", 100.0, 15.0, celsius_to_kelvin(27.0), celsius_to_kelvin(127.0), True),
    _variant(6, "isobaric", "V2", 120.0, 24.0, celsius_to_kelvin(77.0), celsius_to_kelvin(7.0), True),
    _variant(7, "isobaric", "T2_K", 100.0, 12.0, 300.0, 18.0, False),
    _variant(8, "isobaric", "t2_C", 100.0, 20.0, celsius_to_kelvin(20.0), 25.0, True),
    # --- 4 ізохорні (закон Шарля) ---
    _variant(9, "isochoric", "P2", 120.0, 20.0, celsius_to_kelvin(27.0), celsius_to_kelvin(177.0), True),
    _variant(10, "isochoric", "P2", 200.0, 15.0, 400.0, 280.0, False),
    _variant(11, "isochoric", "T2_K", 100.0, 25.0, celsius_to_kelvin(17.0), 150.0, True),
    _variant(12, "isochoric", "t2_C", 160.0, 18.0, celsius_to_kelvin(47.0), 200.0, True),
)


def get_gas_task_by_id(task_id: str) -> GasTask:
    """Повертає фіксований варіант задачі за id або піднімає KeyError."""
    for task in GAS_TASK_VARIANTS:
        if task.id == task_id:
            return task
    raise KeyError(f"Невідомий варіант задачі на газові закони: {task_id!r}")


def generate_random_task(rng: random.Random | None = None) -> GasTask:
    """Генерує випадковий фізично коректний зразок для одного з 3 газових законів."""
    gen = rng if rng is not None else random.Random()
    process_type: ProcessType = gen.choice(("isothermal", "isobaric", "isochoric"))

    if process_type == "isothermal":
        target_param: TargetParam = gen.choice(("P2", "V2"))
        temp_c = float(gen.choice((15, 20, 25, 27, 30, 40)))
        t1_k = celsius_to_kelvin(temp_c)
        if target_param == "P2":
            v1_l = float(gen.choice((12, 15, 18, 20, 24, 30)))
            v2_l = float(gen.choice([v for v in (8, 10, 12, 15, 20, 25, 30, 36, 40) if abs(v - v1_l) >= 4]))
            p1_kpa = float(gen.choice((80, 100, 120, 140, 160, 180, 200)))
            p2 = (p1_kpa * v1_l) / v2_l
            if p2 > 380.0 or p2 < 50.0:
                p1_kpa, v1_l, v2_l = 120.0, 20.0, 12.0
            param2 = v2_l
        else:
            p1_kpa = float(gen.choice((90, 100, 120, 150, 180, 200, 240)))
            p2_kpa = float(gen.choice([p for p in (60, 80, 100, 120, 150, 180, 220, 260) if abs(p - p1_kpa) >= 30]))
            v1_l = float(gen.choice((10, 12, 15, 18, 20, 24)))
            v2 = (p1_kpa * v1_l) / p2_kpa
            if v2 > 44.0 or v2 < 6.0:
                p1_kpa, p2_kpa, v1_l = 150.0, 100.0, 16.0
            param2 = p2_kpa
        temp_in_c = True
    elif process_type == "isobaric":
        target_param = gen.choice(("V2", "T2_K", "t2_C"))
        temp_in_c = True if target_param in ("V2", "t2_C") else gen.choice((True, False))
        p1_kpa = float(gen.choice((90, 100, 110, 120, 140)))
        if target_param == "V2":
            v1_l = float(gen.choice((12, 15, 18, 20, 24)))
            t1_c = float(gen.choice((17, 20, 27, 47, 77)))
            t2_c = float(gen.choice([t for t in (7, 27, 77, 127, 177, 227) if abs(t - t1_c) >= 40]))
            t1_k = celsius_to_kelvin(t1_c)
            t2_k = celsius_to_kelvin(t2_c)
            v2 = v1_l * (t2_k / t1_k)
            if v2 > 44.0 or v2 < 7.0:
                v1_l, t1_k, t2_k = 16.0, celsius_to_kelvin(27.0), celsius_to_kelvin(127.0)
            param2 = t2_k
        else:
            v1_l = float(gen.choice((12, 15, 18, 20, 24)))
            t1_k = celsius_to_kelvin(float(gen.choice((17, 20, 27, 37, 47)))) if temp_in_c else float(gen.choice((280, 300, 320, 350)))
            ratio = gen.choice((1.2, 1.25, 1.4, 1.5))
            v2_l = round(v1_l * ratio, 1)
            if v2_l > 44.0:
                v1_l, v2_l = 18.0, 27.0
            t2_k = t1_k * (v2_l / v1_l)
            if target_param == "t2_C" and kelvin_to_celsius(t2_k) < 25.0:
                t1_k = celsius_to_kelvin(27.0)
                v1_l, v2_l = 20.0, 26.0
            param2 = v2_l
    else:  # isochoric
        target_param = gen.choice(("P2", "T2_K", "t2_C"))
        temp_in_c = True if target_param in ("P2", "t2_C") else gen.choice((True, False))
        v1_l = float(gen.choice((12, 15, 18, 20, 25)))
        if target_param == "P2":
            p1_kpa = float(gen.choice((100, 120, 140, 160, 180, 200)))
            t1_c = float(gen.choice((17, 27, 47, 77, 127)))
            t2_c = float(gen.choice([t for t in (7, 27, 77, 127, 177, 227) if abs(t - t1_c) >= 40]))
            t1_k = celsius_to_kelvin(t1_c)
            t2_k = celsius_to_kelvin(t2_c)
            p2 = p1_kpa * (t2_k / t1_k)
            if p2 > 360.0 or p2 < 60.0:
                p1_kpa, t1_k, t2_k = 120.0, celsius_to_kelvin(27.0), celsius_to_kelvin(177.0)
            param2 = t2_k
        else:
            p1_kpa = float(gen.choice((100, 120, 140, 160)))
            t1_k = celsius_to_kelvin(float(gen.choice((17, 27, 37, 47)))) if temp_in_c else float(gen.choice((280, 300, 320, 360)))
            ratio = gen.choice((1.2, 1.25, 1.4, 1.5))
            p2_kpa = round(p1_kpa * ratio, 1)
            if p2_kpa > 340.0:
                p1_kpa, p2_kpa = 120.0, 180.0
            param2 = p2_kpa

    return _make_task(
        task_id=f"GRND-{gen.randrange(16**6):06X}",
        variant_number=None,
        title_uk="Випадковий зразок",
        process_type=process_type,
        target_param=target_param,
        p1_kpa=p1_kpa,
        v1_l=v1_l,
        t1_k=t1_k,
        param2_value=param2,
        temp_given_in_celsius=temp_in_c,
    )


def _is_close(a: float, b: float, rel_tol: float = 0.05, abs_tol: float = 0.5) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def evaluate_gas_task(
    task: GasTask,
    selected_process: ProcessType,
    student_answer: float,
) -> GasTaskEvaluation:
    """Оцінює відповідь студента за 3 критеріями: закон, Кельвіни та точність обчислення."""
    expected = task.expected_answer
    ans = float(student_answer)
    abs_err = abs(ans - expected)
    denom = max(abs(expected), 1.0) if task.target_param == "t2_C" and abs(expected) < 20.0 else max(abs(expected), 1e-9)
    rel_err_pct = (abs_err / denom) * 100.0

    # --- Критерій 1: Вибір закону / процесу ---
    correct_info = PROCESS_CATALOG[task.process_type]
    selected_info = PROCESS_CATALOG[selected_process]
    if selected_process == task.process_type:
        law_crit = GasCriterionResult(
            key="law",
            title_uk="1. Вибір закону",
            status="excellent",
            summary_uk="Правильно",
            detail_uk=(
                f"Правильно визначено {correct_info.short_title_uk.lower()} процес — "
                f"**{correct_info.law_name_uk}** ({correct_info.formula_unicode}, "
                f"{correct_info.constant_param_uk})."
            ),
        )
    else:
        law_crit = GasCriterionResult(
            key="law",
            title_uk="1. Вибір закону",
            status="error",
            summary_uk="Невірний закон",
            detail_uk=(
                f"Обрано {selected_info.law_name_uk} ({selected_info.constant_param_uk}), "
                f"але в умові описано {correct_info.short_title_uk.lower()} процес — "
                f"потрібен **{correct_info.law_name_uk}** ({correct_info.formula_unicode})."
            ),
        )

    # --- Критерій 2: Переведення температури у Кельвіни ---
    detected_celsius_err = False
    detected_missing_minus_273 = False
    if task.process_type == "isothermal":
        kelvin_crit = GasCriterionResult(
            key="kelvin",
            title_uk="2. Шкала температури (Кельвіни)",
            status="excellent",
            summary_uk="Не потрібно",
            detail_uk=(
                "У законі Бойля–Маріотта температура стала (T = const) і скорочується, "
                "але для рівняння PV = nRT завжди використовується T(К) = t(°C) + 273,15."
            ),
        )
    else:
        trap = task.celsius_trap_answer
        k_trap = task.kelvin_instead_of_celsius_answer
        if (
            trap is not None
            and not _is_close(ans, expected, rel_tol=0.05, abs_tol=1.0)
            and _is_close(ans, trap, rel_tol=0.06, abs_tol=0.8)
        ):
            detected_celsius_err = True
            kelvin_crit = GasCriterionResult(
                key="kelvin",
                title_uk="2. Шкала температури (Кельвіни)",
                status="error",
                summary_uk="Помилка: °C замість К!",
                detail_uk=(
                    "Виявлено типову помилку: у формулу підставлено температуру в градусах "
                    f"Цельсія замість Кельвінів (це дає ≈ {fmt_ua(trap, 2)} {task.target_unit_uk}). "
                    f"Завжди переводимо: T₁ = {fmt_ua(task.state1.temp_c, 1)} + 273,15 = "
                    f"{fmt_ua(task.state1.temp_k, 2)} К."
                ),
            )
        elif (
            k_trap is not None
            and not _is_close(ans, expected, rel_tol=0.05, abs_tol=1.0)
            and _is_close(ans, k_trap, rel_tol=0.03, abs_tol=2.0)
        ):
            detected_celsius_err = True
            detected_missing_minus_273 = True
            kelvin_crit = GasCriterionResult(
                key="kelvin",
                title_uk="2. Шкала температури (Кельвіни)",
                status="error",
                summary_uk="Не переведено К у °C",
                detail_uk=(
                    f"Значення {fmt_ua(k_trap, 2)} К знайдено правильно, але в умові "
                    "потрібна температура в °C. Відніміть 273,15: "
                    f"t₂ = {fmt_ua(k_trap, 2)} − 273,15 = {fmt_ua(expected, 2)} °C."
                ),
            )
        else:
            kelvin_crit = GasCriterionResult(
                key="kelvin",
                title_uk="2. Шкала температури (Кельвіни)",
                status="excellent",
                summary_uk="Коректно",
                detail_uk=(
                    f"Температурна шкала врахована правильно "
                    f"(T₁ = {fmt_ua(task.state1.temp_k, 2)} К, "
                    f"T₂ = {fmt_ua(task.state2.temp_k, 2)} К)."
                ),
            )

    # --- Критерій 3: Точність обчислення ---
    if detected_missing_minus_273:
        calc_crit = GasCriterionResult(
            key="calculation",
            title_uk="3. Точність обчислення",
            status="error",
            summary_uk="Не завершено переведення у °C",
            detail_uk=(
                f"Введено {fmt_ua(ans, 2)}, а очікувалося {fmt_ua(expected, 2)} {task.target_unit_uk} "
                f"(різниця ≈ {fmt_ua(KELVIN_OFFSET, 2)})."
            ),
        )
    elif rel_err_pct <= 2.0:
        calc_crit = GasCriterionResult(
            key="calculation",
            title_uk="3. Точність обчислення",
            status="excellent",
            summary_uk="Відмінно",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {fmt_ua(ans, 2)} {task.target_unit_uk} "
                f"точно збігається з розрахунком ({fmt_ua(expected, 2)} {task.target_unit_uk}, "
                f"похибка {fmt_ua(rel_err_pct, 2)}%, допуск ≤ 2%)."
            ),
        )
    elif rel_err_pct <= 5.0:
        calc_crit = GasCriterionResult(
            key="calculation",
            title_uk="3. Точність обчислення",
            status="passed",
            summary_uk="Зараховано",
            detail_uk=(
                f"Ваша відповідь {task.target_symbol_uk} = {fmt_ua(ans, 2)} {task.target_unit_uk} "
                f"при точному значенні {fmt_ua(expected, 2)} {task.target_unit_uk} "
                f"(похибка {fmt_ua(rel_err_pct, 2)}% — у межах допуску 2–5%)."
            ),
        )
    else:
        calc_crit = GasCriterionResult(
            key="calculation",
            title_uk="3. Точність обчислення",
            status="error",
            summary_uk="Похибка > 5%",
            detail_uk=(
                f"Введено {fmt_ua(ans, 2)} {task.target_unit_uk}, тоді як точне значення "
                f"становить {fmt_ua(expected, 2)} {task.target_unit_uk} "
                f"(відносна похибка {fmt_ua(rel_err_pct, 2)}%). Перевірте підстановку у формулу."
            ),
        )

    overall_passed = (
        selected_process == task.process_type
        and not detected_celsius_err
        and rel_err_pct <= 5.0
    )
    if overall_passed and rel_err_pct <= 2.0:
        overall_status: OverallStatus = "excellent"
        overall_summary_uk = "Відмінно! Закон обрано правильно, обчислення виконано точно."
    elif overall_passed:
        overall_status = "passed"
        overall_summary_uk = "Зараховано! Відповідь у межах допустимої похибки (≤ 5%)."
    else:
        overall_status = "failed"
        overall_summary_uk = "Потрібно доопрацювати: зверніть увагу на розбір помилок нижче."

    return GasTaskEvaluation(
        task=task,
        selected_process=selected_process,
        student_answer=ans,
        expected_answer=float(expected),
        rel_error_pct=float(rel_err_pct),
        abs_error=float(abs_err),
        detected_celsius_error=detected_celsius_err,
        law_criterion=law_crit,
        kelvin_criterion=kelvin_crit,
        calculation_criterion=calc_crit,
        overall_passed=overall_passed,
        overall_status=overall_status,
        overall_summary_uk=overall_summary_uk,
    )
