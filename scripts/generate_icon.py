"""Генератор фірмової іконки ChemBench (SVG, PNG та багаторозмірний Windows ICO).

Дизайн іконки:
- темно-синій округлий квадрат-бейдж;
- біла стилізована конічна колба Ерленмеєра;
- всередині рідина з градієнтом від малинового до золотисто-оранжевого;
- біла крапля над горлечком колби;
- тонка світла S-крива титрування.

За замовчуванням скрипт зберігає наявний растровий файл `assets/chembench_icon.png`
та формує на його основі `assets/chembench.ico` (16..256 px) і векторний
`assets/chembench_icon.svg`. Перезаписати PNG процедурною версією Pillow можна
прапорцем `--force-png`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
SVG_PATH = ASSETS_DIR / "chembench_icon.svg"
PNG_PATH = ASSETS_DIR / "chembench_icon.png"
ICO_PATH = ASSETS_DIR / "chembench.ico"

ICO_SIZES: list[tuple[int, int]] = [
    (16, 16),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
]

SVG_CONTENT = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="ChemBench">
  <defs>
    <linearGradient id="badgeGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#13264b" />
      <stop offset="100%" stop-color="#0b152c" />
    </linearGradient>
    <linearGradient id="liquidGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#f0187a" />
      <stop offset="52%" stop-color="#f84f4c" />
      <stop offset="100%" stop-color="#ff9618" />
    </linearGradient>
    <linearGradient id="curveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#18d4ff" />
      <stop offset="50%" stop-color="#58e1ff" />
      <stop offset="100%" stop-color="#22b8ff" />
    </linearGradient>
    <clipPath id="flaskLiquidClip">
      <path d="M168 318 L344 318 L374 396 C380 412 368 426 350 426 L162 426 C144 426 132 412 138 396 Z" />
    </clipPath>
    <filter id="softGlow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="5" result="blur" />
      <feMerge>
        <feMergeNode in="blur" />
        <feMergeNode in="SourceGraphic" />
      </feMerge>
    </filter>
  </defs>

  <!-- Темно-синій округлий квадрат-бейдж -->
  <rect x="12" y="12" width="488" height="488" rx="108" fill="url(#badgeGrad)" stroke="#1d3560" stroke-width="6" />
  <rect x="28" y="28" width="456" height="456" rx="94" fill="none" stroke="rgba(160, 198, 255, 0.16)" stroke-width="3" />

  <!-- Тонка світла S-крива титрування -->
  <path
    d="M52 376 L96 376 C152 376 154 256 220 256 L292 256 C358 256 360 136 416 136 L460 136"
    fill="none"
    stroke="url(#curveGrad)"
    stroke-width="8"
    stroke-linecap="round"
    filter="url(#softGlow)"
  />
  <circle cx="256" cy="256" r="10" fill="#7beeff" filter="url(#softGlow)" />

  <!-- Крапля над горлечком колби -->
  <path
    d="M256 64 C256 64 234 94 234 112 C234 125 244 134 256 134 C268 134 278 125 278 112 C278 94 256 64 256 64 Z"
    fill="#ffffff"
  />

  <!-- Напівпрозора порожнина колби -->
  <path
    d="M220 166 L292 166 L292 238 L374 396 C380 412 368 426 350 426 L162 426 C144 426 132 412 138 396 L220 238 Z"
    fill="rgba(220, 236, 255, 0.12)"
  />

  <!-- Рідина з градієнтом від малинового до золотисто-оранжевого -->
  <g clip-path="url(#flaskLiquidClip)">
    <rect x="130" y="318" width="252" height="114" fill="url(#liquidGrad)" />
    <ellipse cx="256" cy="322" rx="88" ry="12" fill="rgba(255, 110, 175, 0.55)" />
  </g>

  <!-- Контур білої конічної колби Ерленмеєра -->
  <path
    d="M214 166 L298 166 M220 166 L220 238 L138 396 C132 412 144 426 162 426 L350 426 C368 426 380 412 374 396 L292 238 L292 166"
    fill="none"
    stroke="#ffffff"
    stroke-width="14"
    stroke-linecap="round"
    stroke-linejoin="round"
  />
  <!-- Обід горловини -->
  <rect x="206" y="154" width="100" height="18" rx="9" fill="none" stroke="#ffffff" stroke-width="11" />

  <!-- Відблиск скла та шкала об'єму -->
  <line x1="230" y1="266" x2="176" y2="386" stroke="rgba(255,255,255,0.38)" stroke-width="9" stroke-linecap="round" />
  <g stroke="#ffffff" stroke-width="5" stroke-linecap="round">
    <line x1="296" y1="292" x2="274" y2="292" />
    <line x1="306" y1="324" x2="288" y2="324" />
    <line x1="316" y1="356" x2="288" y2="356" />
    <line x1="326" y1="388" x2="304" y2="388" />
    <line x1="296" y1="292" x2="326" y2="388" />
  </g>
</svg>
"""


def _lerp_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int, int]:
    k = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * k)),
        int(round(c1[1] + (c2[1] - c1[1]) * k)),
        int(round(c1[2] + (c2[2] - c1[2]) * k)),
        255,
    )


def render_icon_pillow(size: int = 512) -> Image.Image:
    """Процедурно генерує растрову іконку ChemBench через Pillow (2× supersampling)."""
    scale = 2
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # Фон бейджа.
    pad = int(0.024 * s)
    radius = int(0.21 * s)
    badge_mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(badge_mask).rounded_rectangle(
        [pad, pad, s - pad, s - pad], radius=radius, fill=255
    )
    grad_bg = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grad_bg)
    c_top = (19, 38, 75)
    c_bot = (11, 21, 44)
    for y in range(s):
        gdraw.line([(0, y), (s, y)], fill=_lerp_rgb(c_top, c_bot, y / max(1, s - 1)))
    img.paste(grad_bg, (0, 0), badge_mask)
    draw.rounded_rectangle(
        [int(0.055 * s), int(0.055 * s), int(0.945 * s), int(0.945 * s)],
        radius=int(0.185 * s),
        outline=(160, 198, 255, 42),
        width=max(2, int(0.006 * s)),
    )

    # S-крива титрування.
    pts: list[tuple[float, float]] = []
    for i in range(120):
        t = i / 119.0
        x = (0.10 + 0.80 * t) * s
        # Плавна подвійна сигмоїда.
        y_norm = 0.73 - 0.23 / (1.0 + pow(2.718281828, -18.0 * (t - 0.22))) - 0.23 / (
            1.0 + pow(2.718281828, -18.0 * (t - 0.76))
        )
        pts.append((x, y_norm * s))
    draw.line(pts, fill=(44, 196, 255, 255), width=max(4, int(0.016 * s)), joint="curve")
    cx, cy = int(0.50 * s), int(0.50 * s)
    eq_r = int(0.021 * s)
    draw.ellipse([cx - eq_r, cy - eq_r, cx + eq_r, cy + eq_r], fill=(123, 238, 255, 255))

    # Крапля над горлечком.
    drop_pts = [
        (0.50 * s, 0.125 * s),
        (0.455 * s, 0.215 * s),
        (0.470 * s, 0.252 * s),
        (0.50 * s, 0.264 * s),
        (0.530 * s, 0.252 * s),
        (0.545 * s, 0.215 * s),
    ]
    draw.polygon(drop_pts, fill=(255, 255, 255, 255))

    # Конічна колба та рідина.
    flask_poly = [
        (0.43 * s, 0.325 * s),
        (0.57 * s, 0.325 * s),
        (0.57 * s, 0.465 * s),
        (0.735 * s, 0.795 * s),
        (0.705 * s, 0.832 * s),
        (0.295 * s, 0.832 * s),
        (0.265 * s, 0.795 * s),
        (0.43 * s, 0.465 * s),
    ]
    draw.polygon(flask_poly, fill=(220, 236, 255, 32))

    # Маска рідини.
    liq_mask = Image.new("L", (s, s), 0)
    liq_draw = ImageDraw.Draw(liq_mask)
    liq_top = int(0.62 * s)
    liq_bot = int(0.832 * s)
    liq_poly = [
        (0.352 * s, liq_top),
        (0.648 * s, liq_top),
        (0.735 * s, 0.795 * s),
        (0.705 * s, liq_bot),
        (0.295 * s, liq_bot),
        (0.265 * s, 0.795 * s),
    ]
    liq_draw.polygon(liq_poly, fill=255)

    liq_grad = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(liq_grad)
    c_pink = (240, 24, 122)
    c_orange = (255, 150, 24)
    span = max(1, liq_bot - liq_top)
    for y in range(liq_top, liq_bot + 1):
        ldraw.line([(0, y), (s, y)], fill=_lerp_rgb(c_pink, c_orange, (y - liq_top) / span))
    img.paste(liq_grad, (0, 0), liq_mask)

    # Білий контур колби.
    stroke = max(6, int(0.026 * s))
    draw.line(flask_poly + [flask_poly[0]], fill=(255, 255, 255, 255), width=stroke, joint="curve")
    draw.rounded_rectangle(
        [int(0.402 * s), int(0.300 * s), int(0.598 * s), int(0.336 * s)],
        radius=int(0.018 * s),
        outline=(255, 255, 255, 255),
        width=max(4, int(0.020 * s)),
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def generate_assets(force_png: bool = False) -> tuple[Path, Path, Path]:
    """Створює SVG, (за потреби) PNG та багаторозмірний Windows ICO."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(SVG_CONTENT, encoding="utf-8")

    if force_png or not PNG_PATH.is_file():
        png_img = render_icon_pillow(512)
        png_img.save(PNG_PATH, format="PNG")

    with Image.open(PNG_PATH) as src:
        rgba = src.convert("RGBA")
        if rgba.width != rgba.height:
            side = max(rgba.width, rgba.height)
            square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
            offset_x = (side - rgba.width) // 2
            offset_y = (side - rgba.height) // 2
            square.paste(rgba, (offset_x, offset_y), rgba)
            rgba = square
        if rgba.width < 256:
            rgba = rgba.resize((256, 256), Image.Resampling.LANCZOS)
        rgba.save(ICO_PATH, format="ICO", sizes=ICO_SIZES)

    return SVG_PATH, PNG_PATH, ICO_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Генератор іконок для ChemBench.")
    parser.add_argument(
        "--force-png",
        action="store_true",
        help="Перезаписати assets/chembench_icon.png процедурною іконкою Pillow.",
    )
    args = parser.parse_args()
    svg_path, png_path, ico_path = generate_assets(force_png=args.force_png)
    print(f"SVG: {svg_path}")
    print(f"PNG: {png_path}")
    print(f"ICO: {ico_path}")


if __name__ == "__main__":
    main()
