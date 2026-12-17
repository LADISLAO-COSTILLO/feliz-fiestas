import argparse
import os

import numpy as np
import pygame

TAU = 2 * np.pi

T_SNOW = (0.0, 1.0)
T_TRUNK = (0.4, 1.2)
T_NEEDLE = (0.8, 5.2)
T_GARLAND = (5.0, 7.2)
T_BALLS = (6.8, 8.8)
T_LIGHTS = (8.2, 9.8)
T_GIFTS = (9.2, 10.6)
T_STAR = 26.0
T_MSG = 40.0
T_PULSE = 32.0
LOOP = 48.0

SENDER_AREA = "Área de Informática"
FOOTER_TEXT = "Hecho por Ladislao Costillo Camacho/ python/ Contactos al 963905232 "
XMAS_MUSIC_PATH = (
    r"D:\programacion\python\Navidad\Campana Sobre Campana, Villancico Animado - Mundo Canticuentos.mp3"
)
NY_MUSIC_PATH = (
    r"D:\programacion\python\Navidad\INTERNACIONAL PRIVADOS - AÑO NUEVO 2016.mp3"
)
XMAS_DOT_TEXT = "!FELIZ NAVIDAD!"
NY_DOT_TEXT = "!FELIZ AÑO NUEVO 2027!"

W, H = 720, 780
NY_W, NY_H = 920, 600
CW, CH = 6, 10
CX, GROUND_Y, SCALE = 360, 605, 340
TILT, CAM_D, PIVOT = np.radians(10), 5.0, 0.5
PIV_Y = GROUND_Y - PIVOT * np.cos(TILT) * SCALE
ROT_SPEED = np.radians(22)
MSG_ROW = 9
WIN_BG = (7, 10, 13)
NY_BG = (8, 9, 18)
DENSITY = 1.0

Y0, Y1, R0, TIERS, Y_STAR = 0.18, 1.0, 0.46, 5, 1.06


def ease_out_cubic(x):
    x = np.clip(x, 0.0, 1.0)
    return 1.0 - (1.0 - x) ** 3


def phase_progress(t, span):
    a, b = span
    if b <= a:
        return 1.0 if t >= a else 0.0
    return float(np.clip((t - a) / (b - a), 0.0, 1.0))


def tree_radius(h):
    """Radio de la estructura festiva en capas escalonadas para h en [0, 1]."""
    base = (1.0 - h) * R0
    tier_wave = (h * TIERS) % 1.0
    flare = 1.0 + 0.32 * (1.0 - tier_wave) * (1.0 - 0.35 * h)
    return base * flare


def _sample_seg(p0, p1, step=2.2):
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    n = max(2, int(np.ceil(dist / step)) + 1)
    ts = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return p0[None, :] * (1.0 - ts) + p1[None, :] * ts


def _sample_quad(p0, p1, p2, step=2.2):
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)
    approx_len = (
        np.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + np.hypot(p2[0] - p1[0], p2[1] - p1[1])
    )
    n = max(4, int(np.ceil(approx_len / step)) + 1)
    ts = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return ((1.0 - ts) ** 2) * p0[None, :] + 2.0 * (1.0 - ts) * ts * p1[None, :] + (ts**2) * p2[None, :]


def _glyph_strokes(ch, w=22.0, h=32.0):
    """Devuelve lista de arrays (M, 2) en coordenadas locales [0..w, 0..h] estilo script/cursiva."""
    italic = 0.22 * h
    strokes = []

    def add_seg(x0, y0, x1, y1):
        ox0 = x0 + italic * (1.0 - y0 / h)
        ox1 = x1 + italic * (1.0 - y1 / h)
        strokes.append(_sample_seg((ox0 * w, y0 * h), (ox1 * w, y1 * h)))

    def add_quad(x0, y0, cx, cy, x1, y1):
        ox0 = x0 + italic * (1.0 - y0 / h)
        ocx = cx + italic * (1.0 - cy / h)
        ox1 = x1 + italic * (1.0 - y1 / h)
        strokes.append(_sample_quad((ox0 * w, y0 * h), (ocx * w, cy * h), (ox1 * w, y1 * h)))

    c = ch.upper()
    if c == "!":
        add_quad(0.55, 0.10, 0.48, 0.42, 0.42, 0.72)
        add_seg(0.38, 0.90, 0.42, 0.90)
    elif c == "F":
        add_quad(0.22, 0.92, 0.34, 0.50, 0.48, 0.12)
        add_quad(0.48, 0.12, 0.78, 0.06, 0.88, 0.18)
        add_quad(0.36, 0.48, 0.62, 0.44, 0.76, 0.50)
    elif c == "E":
        add_quad(0.82, 0.14, 0.52, 0.08, 0.32, 0.22)
        add_quad(0.32, 0.22, 0.20, 0.52, 0.34, 0.86)
        add_quad(0.34, 0.86, 0.62, 0.94, 0.86, 0.82)
        add_quad(0.30, 0.52, 0.56, 0.48, 0.74, 0.54)
    elif c == "L":
        add_quad(0.45, 0.12, 0.34, 0.50, 0.24, 0.86)
        add_quad(0.24, 0.86, 0.56, 0.92, 0.86, 0.82)
    elif c == "I":
        add_quad(0.28, 0.14, 0.55, 0.10, 0.80, 0.16)
        add_quad(0.55, 0.14, 0.50, 0.52, 0.46, 0.88)
        add_quad(0.22, 0.88, 0.48, 0.92, 0.74, 0.86)
    elif c == "Z":
        add_quad(0.24, 0.16, 0.55, 0.10, 0.84, 0.16)
        add_quad(0.84, 0.16, 0.52, 0.52, 0.18, 0.86)
        add_quad(0.18, 0.86, 0.52, 0.92, 0.86, 0.84)
    elif c == "N":
        add_quad(0.18, 0.88, 0.24, 0.48, 0.30, 0.14)
        add_quad(0.30, 0.14, 0.52, 0.52, 0.72, 0.86)
        add_quad(0.72, 0.86, 0.78, 0.48, 0.84, 0.14)
    elif c == "Ñ":
        add_quad(0.18, 0.88, 0.24, 0.48, 0.30, 0.16)
        add_quad(0.30, 0.16, 0.52, 0.52, 0.72, 0.86)
        add_quad(0.72, 0.86, 0.78, 0.48, 0.84, 0.16)
        add_quad(0.32, 0.05, 0.52, -0.02, 0.74, 0.05)
    elif c == "A":
        add_quad(0.16, 0.88, 0.36, 0.48, 0.56, 0.12)
        add_quad(0.56, 0.12, 0.70, 0.50, 0.82, 0.88)
        add_quad(0.28, 0.58, 0.52, 0.54, 0.74, 0.58)
    elif c == "V":
        add_quad(0.20, 0.14, 0.34, 0.52, 0.48, 0.88)
        add_quad(0.48, 0.88, 0.68, 0.50, 0.86, 0.14)
    elif c == "D":
        add_quad(0.26, 0.14, 0.24, 0.50, 0.22, 0.86)
        add_quad(0.26, 0.14, 0.86, 0.16, 0.84, 0.50)
        add_quad(0.84, 0.50, 0.82, 0.86, 0.22, 0.86)
    elif c == "O":
        add_quad(0.52, 0.12, 0.86, 0.16, 0.82, 0.50)
        add_quad(0.82, 0.50, 0.78, 0.88, 0.46, 0.88)
        add_quad(0.46, 0.88, 0.16, 0.84, 0.20, 0.50)
        add_quad(0.20, 0.50, 0.24, 0.14, 0.52, 0.12)
    elif c == "U":
        add_quad(0.22, 0.14, 0.18, 0.56, 0.26, 0.84)
        add_quad(0.26, 0.84, 0.52, 0.92, 0.74, 0.82)
        add_quad(0.74, 0.82, 0.80, 0.48, 0.86, 0.14)
    elif c == "2":
        add_quad(0.24, 0.24, 0.54, 0.08, 0.78, 0.22)
        add_quad(0.78, 0.22, 0.76, 0.52, 0.20, 0.86)
        add_quad(0.20, 0.86, 0.54, 0.90, 0.86, 0.84)
    elif c == "0":
        add_quad(0.52, 0.14, 0.82, 0.18, 0.78, 0.50)
        add_quad(0.78, 0.50, 0.74, 0.86, 0.46, 0.86)
        add_quad(0.46, 0.86, 0.18, 0.82, 0.22, 0.50)
        add_quad(0.22, 0.50, 0.26, 0.16, 0.52, 0.14)
    elif c == "7":
        add_quad(0.22, 0.16, 0.54, 0.12, 0.84, 0.14)
        add_quad(0.84, 0.14, 0.62, 0.50, 0.42, 0.88)

    return strokes


def build_text_dot_cloud(text, scale=1.0, thickness_rad=1.9, rng=None):
    """Construye un texto en letra script centrado exactamente según su bounding box real y engrosado."""
    if rng is None:
        rng = np.random.default_rng(42)

    base_w = 20.0 * scale
    base_h = 28.0 * scale
    gap = 3.5 * scale
    space_w = 11.0 * scale

    pts_list = []
    cur_x = 0.0

    for ch in text:
        if ch == " ":
            cur_x += space_w
            continue
        for st in _glyph_strokes(ch, w=base_w, h=base_h):
            shifted = st.copy()
            shifted[:, 0] += cur_x
            pts_list.append(shifted)
        cur_x += base_w + gap

    if not pts_list:
        return {"dx": np.zeros(0), "dy": np.zeros(0), "u": np.zeros(0)}

    spine_pts = np.vstack(pts_list)

    min_x, max_x = float(np.min(spine_pts[:, 0])), float(np.max(spine_pts[:, 0]))
    min_y, max_y = float(np.min(spine_pts[:, 1])), float(np.max(spine_pts[:, 1]))
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    span_x = max(max_x - min_x, 1.0)
    spine_u = np.clip((spine_pts[:, 0] - min_x) / span_x, 0.0, 1.0)

    r1 = thickness_rad * 0.55
    r2 = thickness_rad
    offsets = [
        (0.0, 0.0),
        (-r1, 0.0),
        (r1, 0.0),
        (0.0, -r1),
        (0.0, r1),
        (-r2, 0.0),
        (r2, 0.0),
        (0.0, -r2),
        (0.0, r2),
        (-0.75 * r2, -0.75 * r2),
        (0.75 * r2, -0.75 * r2),
        (-0.75 * r2, 0.75 * r2),
        (0.75 * r2, 0.75 * r2),
    ]
    dx_parts, dy_parts, u_parts = [], [], []
    for ox, oy in offsets:
        dx_parts.append(spine_pts[:, 0] + ox - mid_x)
        dy_parts.append(spine_pts[:, 1] + oy - mid_y)
        u_parts.append(spine_u)

    return {
        "dx": np.concatenate(dx_parts),
        "dy": np.concatenate(dy_parts),
        "u": np.concatenate(u_parts),
    }


def build_champagne_bottle_points(rng):
    """Genera los puntos locales (x, y, color) de una botella de champán formada solo por puntos."""
    pts_x, pts_y, pts_col = [], [], []

    body_hw = 28.0
    body_h = 104.0
    sh_h = 30.0
    neck_hw = 8.8
    neck_h = 36.0
    foil_hw = 10.0
    foil_h = 20.0

    # Cuerpo principal verde oscuro festivo (y de 0 a 104)
    n_body = 1750
    by = rng.uniform(0.0, body_h, n_body)
    bx = rng.uniform(-body_hw, body_hw, n_body)
    ref_body = np.clip(0.66 + 0.34 * np.exp(-((bx - 8.5) ** 2) / 180.0), 0.52, 1.18)
    body_col = np.stack(
        [
            np.clip(22 * ref_body, 0, 255),
            np.clip(124 * ref_body, 0, 255),
            np.clip(64 * ref_body, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    pts_x.append(bx)
    pts_y.append(by)
    pts_col.append(body_col)

    # Hombro curvo de la botella (y de 104 a 134)
    n_shoulder = 550
    sy = rng.uniform(body_h, body_h + sh_h, n_shoulder)
    s_frac = (sy - body_h) / sh_h
    s_hw = body_hw * (1.0 - s_frac) + neck_hw * s_frac
    sx = rng.uniform(-1.0, 1.0, n_shoulder) * s_hw
    ref_sh = np.clip(0.70 + 0.30 * np.exp(-((sx - 5.0) ** 2) / 90.0), 0.58, 1.18)
    sh_col = np.stack(
        [
            np.clip(26 * ref_sh, 0, 255),
            np.clip(136 * ref_sh, 0, 255),
            np.clip(70 * ref_sh, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    pts_x.append(sx)
    pts_y.append(sy)
    pts_col.append(sh_col)

    # Cuello de la botella (y de 134 a 170)
    n_neck = 360
    ny = rng.uniform(body_h + sh_h, body_h + sh_h + neck_h, n_neck)
    nx = rng.uniform(-neck_hw, neck_hw, n_neck)
    n_col = np.tile(np.array([28, 144, 76], dtype=np.uint8), (n_neck, 1))
    pts_x.append(nx)
    pts_y.append(ny)
    pts_col.append(n_col)

    # Cápsula dorada y gollete superior (y de 170 a 190)
    n_foil = 260
    fy = rng.uniform(body_h + sh_h + neck_h, body_h + sh_h + neck_h + foil_h, n_foil)
    fx = rng.uniform(-foil_hw, foil_hw, n_foil)
    f_col = np.tile(np.array([255, 215, 85], dtype=np.uint8), (n_foil, 1))
    pts_x.append(fx)
    pts_y.append(fy)
    pts_col.append(f_col)

    # Etiqueta dorada / crema centrada en el cuerpo (y de 34 a 76)
    n_lbl = 480
    ly = rng.uniform(34.0, 76.0, n_lbl)
    lx = rng.uniform(-22.0, 22.0, n_lbl)
    is_accent = (np.abs(lx) > 19.5) | (ly < 36.5) | (ly > 73.5)
    l_col = np.where(
        is_accent[:, None],
        np.array([255, 210, 80], dtype=np.uint8),
        np.array([255, 246, 205], dtype=np.uint8),
    ).astype(np.uint8)
    pts_x.append(lx)
    pts_y.append(ly)
    pts_col.append(l_col)

    return {
        "x": np.concatenate(pts_x),
        "y": np.concatenate(pts_y),
        "color": np.concatenate(pts_col),
    }


def draw_champagne_bottle_dots(surface, cx, base_y, tilt_deg, elapsed, bottle_cloud):
    """Dibuja la botella de champán formada solo por puntos con leve balanceo."""
    rad = np.radians(tilt_deg)
    ca, sa = np.cos(rad), np.sin(rad)

    lx = bottle_cloud["x"]
    ly = bottle_cloud["y"]
    rx = lx * ca - ly * sa
    ry = lx * sa + ly * ca

    sx = np.rint(cx + rx).astype(np.int32)
    sy = np.rint(base_y - ry).astype(np.int32)
    cols = bottle_cloud["color"]

    w_surf, h_surf = surface.get_size()
    valid = (sx >= 0) & (sx < w_surf) & (sy >= 0) & (sy < h_surf)
    for x_i, y_i, c_i in zip(sx[valid], sy[valid], cols[valid]):
        surface.set_at((int(x_i), int(y_i)), (int(c_i[0]), int(c_i[1]), int(c_i[2])))

    tip_lx, tip_ly = 0.0, 193.0
    tip_x = int(round(cx + (tip_lx * ca - tip_ly * sa)))
    tip_y = int(round(base_y - (tip_lx * sa + tip_ly * ca)))
    spark_on = 0.5 + 0.5 * np.sin(elapsed * 7.0)
    spark_col = (
        int(min(255, 220 + 35 * spark_on)),
        int(min(255, 235 + 20 * spark_on)),
        255,
    )
    if 0 <= tip_x < w_surf and 0 <= tip_y < h_surf:
        surface.set_at((tip_x, tip_y), spark_col)


def build_glass_points(rng):
    """Genera los puntos locales (x, y, col, part) de una copa de champán."""
    pts_x, pts_y, pts_col, pts_part = [], [], [], []

    n_base = 240
    bx = rng.uniform(-38.0, 38.0, n_base)
    by = rng.uniform(0.0, 7.0, n_base) + rng.normal(0.0, 1.0, n_base)
    bcol = np.tile(np.array([210, 232, 255], dtype=np.uint8), (n_base, 1))
    pts_x.append(bx)
    pts_y.append(by)
    pts_col.append(bcol)
    pts_part.append(np.zeros(n_base, dtype=np.int8))

    n_stem = 220
    sy = rng.uniform(7.0, 84.0, n_stem)
    sx = rng.normal(0.0, 1.6, n_stem)
    scol = np.tile(np.array([225, 242, 255], dtype=np.uint8), (n_stem, 1))
    pts_x.append(sx)
    pts_y.append(sy)
    pts_col.append(scol)
    pts_part.append(np.zeros(n_stem, dtype=np.int8))

    n_liq = 950
    ly = rng.uniform(86.0, 162.0, n_liq)
    frac = (ly - 84.0) / (188.0 - 84.0)
    half_w = 10.0 + (34.0 - 10.0) * frac - 2.0
    lx = rng.uniform(-1.0, 1.0, n_liq) * half_w
    shade_liq = np.clip(0.75 + 0.25 * (lx / np.maximum(half_w, 1.0)), 0.65, 1.0)
    lcol = np.stack(
        [
            np.clip(255 * shade_liq, 0, 255),
            np.clip(200 * shade_liq, 0, 255),
            np.clip(65 * shade_liq, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    pts_x.append(lx)
    pts_y.append(ly)
    pts_col.append(lcol)
    pts_part.append(np.ones(n_liq, dtype=np.int8))

    n_foam = 140
    fy = rng.normal(162.0, 1.3, n_foam)
    f_frac = np.clip((fy - 84.0) / (188.0 - 84.0), 0.0, 1.0)
    f_hw = 10.0 + (34.0 - 10.0) * f_frac - 1.5
    fx = rng.uniform(-1.0, 1.0, n_foam) * f_hw
    fcol = np.tile(np.array([255, 248, 205], dtype=np.uint8), (n_foam, 1))
    pts_x.append(fx)
    pts_y.append(fy)
    pts_col.append(fcol)
    pts_part.append(np.ones(n_foam, dtype=np.int8))

    n_wall = 220
    wy_l = rng.uniform(84.0, 188.0, n_wall)
    w_frac_l = (wy_l - 84.0) / (188.0 - 84.0)
    wx_l = -(11.0 + (34.0 - 11.0) * w_frac_l) + rng.normal(0.0, 0.9, n_wall)

    wy_r = rng.uniform(84.0, 188.0, n_wall)
    w_frac_r = (wy_r - 84.0) / (188.0 - 84.0)
    wx_r = (11.0 + (34.0 - 11.0) * w_frac_r) + rng.normal(0.0, 0.9, n_wall)

    n_rim = 90
    rx = rng.uniform(-34.0, 34.0, n_rim)
    ry = np.full(n_rim, 188.0) + rng.normal(0.0, 0.8, n_rim)

    gx = np.concatenate([wx_l, wx_r, rx])
    gy = np.concatenate([wy_l, wy_r, ry])
    gcol = np.tile(np.array([232, 246, 255], dtype=np.uint8), (len(gx), 1))
    pts_x.append(gx)
    pts_y.append(gy)
    pts_col.append(gcol)
    pts_part.append(np.zeros(len(gx), dtype=np.int8))

    return {
        "x": np.concatenate(pts_x),
        "y": np.concatenate(pts_y),
        "color": np.concatenate(pts_col),
        "part": np.concatenate(pts_part),
    }


def build_scene(seed=42):
    rng = np.random.default_rng(seed)

    # 1. Confeti / destellos suaves en el ambiente
    n_snow = int(750 * DENSITY)
    snow = (
        rng.uniform(-1.45, 1.45, n_snow),
        rng.uniform(0.0, 1.45, n_snow),
        rng.uniform(-1.45, 1.45, n_snow),
        rng.uniform(0.10, 0.30, n_snow),
        rng.uniform(0, TAU, n_snow),
        rng.integers(0, 4, n_snow),
    )

    # 2. Base / pedestal central + anillo festivo en el suelo
    n_trunk = int(1200 * DENSITY)
    ty = rng.uniform(0.0, Y0 + 0.04, n_trunk)
    ta = rng.uniform(0, TAU, n_trunk)
    tr = rng.uniform(0.055, 0.08, n_trunk)
    trunk = (tr * np.cos(ta), ty, tr * np.sin(ta))

    n_floor = int(900 * DENSITY)
    fa = rng.uniform(0, TAU, n_floor)
    fr = rng.uniform(0.42, 0.62, n_floor)
    floor_ring = {
        "x": fr * np.cos(fa),
        "y": np.zeros(n_floor),
        "z": fr * np.sin(fa),
        "angle": fa,
    }

    # 3. Follaje festivo (micro-puntos en 5 niveles)
    n_needles = int(12000 * DENSITY)
    nh = rng.uniform(0.0, 1.0, n_needles)
    ny = Y0 + nh * (Y1 - Y0)
    na = rng.uniform(0, TAU, n_needles)
    rmax = tree_radius(nh)
    nr = rmax * np.sqrt(rng.uniform(0.28, 1.0, n_needles))
    needles = {
        "x": nr * np.cos(na),
        "y": ny,
        "z": nr * np.sin(na),
        "h": nh,
        "r_norm": np.clip(nr / np.maximum(rmax, 1e-4), 0.0, 1.0),
    }

    # 4. Serpentina / guirnalda dorada
    n_garland = int(2000 * DENSITY)
    gh = np.linspace(0.03, 0.95, n_garland)
    gy = Y0 + gh * (Y1 - Y0)
    ga = gh * TAU * 5.5
    gr = tree_radius(gh) * 1.04
    garland = {
        "x": gr * np.cos(ga),
        "y": gy,
        "z": gr * np.sin(ga),
        "h": gh,
    }

    # 5. Esferas festivas (micro-puntos agrupados)
    n_balls = int(96 * DENSITY)
    bh = rng.uniform(0.05, 0.90, n_balls)
    by = Y0 + bh * (Y1 - Y0)
    ba = rng.uniform(0, TAU, n_balls)
    br = tree_radius(bh) * 1.02
    ball_palette = np.array(
        [
            (255, 205, 65),
            (95, 210, 255),
            (255, 115, 175),
            (130, 245, 175),
            (245, 245, 255),
            (255, 155, 75),
        ],
        dtype=np.uint8,
    )
    base_colors = ball_palette[rng.integers(0, len(ball_palette), n_balls)]
    sub_n = 14
    jitter = rng.normal(0.0, 0.0085, (n_balls, sub_n, 3))
    bx_sub = (br[:, None] + jitter[:, :, 0]) * np.cos(ba[:, None] + jitter[:, :, 1] * 2.0)
    by_sub = by[:, None] + jitter[:, :, 2]
    bz_sub = (br[:, None] + jitter[:, :, 0]) * np.sin(ba[:, None] + jitter[:, :, 1] * 2.0)
    balls = {
        "x": bx_sub.ravel(),
        "y": by_sub.ravel(),
        "z": bz_sub.ravel(),
        "h": np.repeat(bh, sub_n),
        "color": np.repeat(base_colors, sub_n, axis=0),
    }

    # 6. Luces centelleantes
    n_lights = int(420 * DENSITY)
    lh = rng.uniform(0.04, 0.96, n_lights)
    ly = Y0 + lh * (Y1 - Y0)
    la = rng.uniform(0, TAU, n_lights)
    lr = tree_radius(lh) * 1.06
    light_palette = np.array(
        [
            (255, 235, 120),
            (110, 230, 255),
            (255, 140, 210),
            (150, 255, 180),
            (255, 195, 95),
        ],
        dtype=np.uint8,
    )
    lights = {
        "x": lr * np.cos(la),
        "y": ly,
        "z": lr * np.sin(la),
        "h": lh,
        "phase": rng.uniform(0, TAU, n_lights),
        "color": light_palette[rng.integers(0, len(light_palette), n_lights)],
    }

    # 7. Cajas / detalles en la base
    gift_specs = [
        (-0.30, 0.16, 0.16, 0.14, 0.16, (235, 185, 55), (255, 250, 220)),
        (0.28, 0.18, 0.18, 0.12, 0.14, (65, 165, 240), (255, 225, 110)),
        (-0.08, -0.28, 0.15, 0.13, 0.15, (175, 95, 230), (255, 230, 120)),
        (0.24, -0.24, 0.14, 0.16, 0.14, (75, 200, 150), (255, 245, 200)),
        (-0.34, -0.10, 0.12, 0.10, 0.12, (240, 120, 145), (255, 235, 130)),
        (0.04, 0.31, 0.13, 0.11, 0.13, (255, 150, 75), (255, 250, 225)),
    ]
    gx_list, gy_list, gz_list, gc_list = [], [], [], []
    for cx, cz, w, h_box, d, box_col, rib_col in gift_specs:
        n_pts = 650
        face = rng.integers(0, 6, n_pts)
        u = rng.uniform(-0.5, 0.5, n_pts)
        v = rng.uniform(-0.5, 0.5, n_pts)
        px = np.zeros(n_pts)
        py = np.zeros(n_pts)
        pz = np.zeros(n_pts)

        m = face == 0
        px[m], py[m], pz[m] = -0.5, u[m], v[m]
        m = face == 1
        px[m], py[m], pz[m] = 0.5, u[m], v[m]
        m = face == 2
        px[m], py[m], pz[m] = u[m], -0.5, v[m]
        m = face == 3
        px[m], py[m], pz[m] = u[m], 0.5, v[m]
        m = face == 4
        px[m], py[m], pz[m] = u[m], v[m], -0.5
        m = face == 5
        px[m], py[m], pz[m] = u[m], v[m], 0.5

        is_ribbon = (np.abs(px) < 0.11) | (np.abs(pz) < 0.11)
        cols_arr = np.where(is_ribbon[:, None], rib_col, box_col).astype(np.uint8)

        gx_list.append(cx + px * w)
        gy_list.append((py + 0.5) * h_box)
        gz_list.append(cz + pz * d)
        gc_list.append(cols_arr)

    gifts = {
        "x": np.concatenate(gx_list),
        "y": np.concatenate(gy_list),
        "z": np.concatenate(gz_list),
        "color": np.concatenate(gc_list),
    }

    # 8. Fuegos artificiales ampliados en el cielo
    burst_centers = [
        (-0.70, 1.12, -0.10, 10.8, (255, 215, 90)),
        (0.72, 1.18, -0.05, 11.4, (100, 225, 255)),
        (0.00, 1.35, -0.15, 12.0, (255, 130, 195)),
        (-0.42, 1.38, 0.10, 12.6, (140, 255, 185)),
        (0.45, 1.34, 0.08, 13.2, (255, 165, 95)),
        (0.00, 1.48, -0.05, 13.8, (210, 150, 255)),
    ]
    n_sparks = 300
    fireworks = []
    for bx, by, bz, t0, bcol in burst_centers:
        theta = rng.uniform(0, np.pi, n_sparks)
        phi = rng.uniform(0, TAU, n_sparks)
        spd = rng.uniform(0.16, 0.58, n_sparks)
        vx = spd * np.sin(theta) * np.cos(phi)
        vy = spd * np.cos(theta)
        vz = spd * np.sin(theta) * np.sin(phi)
        fireworks.append((bx, by, bz, t0, vx, vy, vz, np.array(bcol, dtype=np.float32)))

    # 9. Estrella 3D de micro-puntos en la cima
    n_star = 420
    star_pts = []
    for k in range(5):
        ang_tip = np.pi / 2 + k * TAU / 5
        ang_left = ang_tip + np.pi / 5
        ang_right = ang_tip - np.pi / 5
        r_outer = 0.085
        r_inner = 0.036

        p_tip = np.array([r_outer * np.cos(ang_tip), r_outer * np.sin(ang_tip)])
        p_l = np.array([r_inner * np.cos(ang_left), r_inner * np.sin(ang_left)])
        p_r = np.array([r_inner * np.cos(ang_right), r_inner * np.sin(ang_right)])

        u = rng.uniform(0.0, 1.0, n_star // 5)
        v = rng.uniform(0.0, 1.0 - u)
        xy = (1.0 - u - v)[:, None] * p_tip + u[:, None] * p_l + v[:, None] * p_r
        z_off = rng.normal(0.0, 0.006, len(u))
        star_pts.append(np.column_stack([xy[:, 0], Y_STAR + xy[:, 1], z_off]))

    star_xyz = np.vstack(star_pts)
    star = {
        "x": star_xyz[:, 0],
        "y": star_xyz[:, 1],
        "z": star_xyz[:, 2],
    }

    # 10. Datos para la ventana especial de Año Nuevo
    n_confetti = 260
    ny_confetti = {
        "x": rng.uniform(0, NY_W, n_confetti),
        "y": rng.uniform(0, NY_H, n_confetti),
        "spd": rng.uniform(35.0, 110.0, n_confetti),
        "sway_phase": rng.uniform(0, TAU, n_confetti),
        "sway_amp": rng.uniform(8.0, 26.0, n_confetti),
        "size": rng.integers(2, 5, n_confetti),
        "color_idx": rng.integers(0, 6, n_confetti),
    }

    ny_bursts = []
    palette = [
        (255, 215, 85),
        (95, 225, 255),
        (255, 115, 185),
        (135, 255, 175),
        (215, 145, 255),
        (255, 155, 80),
    ]
    for idx in range(10):
        cx_b = rng.uniform(110, NY_W - 110)
        cy_b = rng.uniform(195, 310)
        start_b = idx * 0.55
        n_p = 90
        angles = rng.uniform(0, TAU, n_p)
        speeds = rng.uniform(55.0, 210.0, n_p)
        ny_bursts.append(
            {
                "cx": cx_b,
                "cy": cy_b,
                "start": start_b,
                "vx": speeds * np.cos(angles),
                "vy": speeds * np.sin(angles),
                "color": np.array(palette[idx % len(palette)], dtype=np.float32),
            }
        )

    glass_cloud = build_glass_points(rng)
    bottle_cloud = build_champagne_bottle_points(rng)
    n_bubbles = 45
    bubbles = {
        "u": rng.uniform(-0.75, 0.75, n_bubbles),
        "phase": rng.uniform(0.0, 1.0, n_bubbles),
        "spd": rng.uniform(0.4, 0.9, n_bubbles),
    }

    xmas_dots = build_text_dot_cloud(XMAS_DOT_TEXT, scale=0.95, thickness_rad=1.9, rng=rng)
    ny_dots = build_text_dot_cloud(NY_DOT_TEXT, scale=0.80, thickness_rad=1.8, rng=rng)

    return {
        "snow": snow,
        "trunk": trunk,
        "floor_ring": floor_ring,
        "needles": needles,
        "garland": garland,
        "balls": balls,
        "lights": lights,
        "gifts": gifts,
        "fireworks": fireworks,
        "star": star,
        "ny_confetti": ny_confetti,
        "ny_bursts": ny_bursts,
        "ny_palette": palette,
        "glass_cloud": glass_cloud,
        "bottle_cloud": bottle_cloud,
        "bubbles": bubbles,
        "xmas_dots": xmas_dots,
        "ny_dots": ny_dots,
    }


def play_presentation_track(track_path, current_track, paused):
    """Carga y reproduce en bucle la pista correspondiente a la presentación activa."""
    if not os.path.isfile(track_path):
        return current_track
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        if current_track != track_path:
            pygame.mixer.music.load(track_path)
            pygame.mixer.music.play(-1)
            current_track = track_path
        elif not pygame.mixer.music.get_busy() and not paused:
            pygame.mixer.music.play(-1)

        if paused:
            pygame.mixer.music.pause()
        else:
            pygame.mixer.music.unpause()
    except pygame.error:
        pass
    return current_track


def draw_footer(surface, font_footer, center_x, bottom_y):
    """Dibuja el pie de página centrado al fondo de cada vista."""
    f_surf = font_footer.render(FOOTER_TEXT, True, (130, 150, 175))
    f_rect = f_surf.get_rect(center=(center_x, bottom_y))
    surface.blit(f_surf, f_rect)


def render_colored_lines(
    surface,
    font,
    segments_per_line,
    center_x,
    first_center_y,
    alpha=255,
    line_gap=6,
):
    """Renderiza líneas centradas donde cada línea es una lista de tuplas (texto, color)."""
    bottom_y = first_center_y
    cur_y = first_center_y
    for idx, segments in enumerate(segments_per_line):
        rendered = []
        total_w = 0
        max_h = 0
        for text, col in segments:
            s = font.render(text, True, col)
            s.set_alpha(alpha)
            rendered.append(s)
            total_w += s.get_width()
            max_h = max(max_h, s.get_height())

        line_surf = pygame.Surface((max(1, total_w), max(1, max_h)), pygame.SRCALPHA)
        x_cursor = 0
        for s in rendered:
            line_surf.blit(s, (x_cursor, 0))
            x_cursor += s.get_width()

        if idx == 0:
            rect = line_surf.get_rect(center=(center_x, cur_y))
        else:
            rect = line_surf.get_rect(midtop=(center_x, bottom_y + line_gap))
        surface.blit(line_surf, rect)
        bottom_y = rect.bottom
    return bottom_y


def draw_dot_cloud_text(surface, dot_cloud, center_x, center_y, elapsed, reveal_p=1.0, pulse=0.0):
    """Dibuja un texto formado por puntos en letra cursiva/script centrado y con trazo grueso."""
    dx = dot_cloud["dx"]
    dy = dot_cloud["dy"]
    u = dot_cloud["u"]
    if dx.size == 0:
        return

    mask = u <= reveal_p
    if not np.any(mask):
        return

    w_surf, h_surf = surface.get_size()
    wobble_y = 0.8 * np.sin(elapsed * 4.2 + u[mask] * TAU * 2.0)
    sx = np.rint(center_x + dx[mask]).astype(np.int32)
    sy = np.rint(center_y + dy[mask] + wobble_y).astype(np.int32)

    valid = (sx >= 0) & (sx < w_surf) & (sy >= 0) & (sy < h_surf)
    sx = sx[valid]
    sy = sy[valid]
    u_v = u[mask][valid]

    shimmer = 0.85 + 0.15 * np.sin(elapsed * 6.0 - u_v * TAU * 3.0) + 0.18 * pulse
    r_ch = np.clip(255.0 * shimmer, 0, 255).astype(np.int32)
    g_ch = np.clip(222.0 * shimmer, 0, 255).astype(np.int32)
    b_ch = np.clip(112.0 * shimmer, 0, 255).astype(np.int32)

    for x_i, y_i, r_i, g_i, b_i in zip(sx, sy, r_ch, g_ch, b_ch):
        surface.set_at((int(x_i), int(y_i)), (int(r_i), int(g_i), int(b_i)))


def project_px(x, y, z, angle):
    """Rota en 3D y proyecta directamente a coordenadas de píxel (sx, sy, zt)."""
    ca, sa = np.cos(angle), np.sin(angle)
    xr = x * ca + z * sa
    zr = -x * sa + z * ca

    yr = y - PIVOT
    ct, st = np.cos(TILT), np.sin(TILT)
    yt = yr * ct - zr * st
    zt = yr * st + zr * ct

    denom = np.maximum(CAM_D - zt, 0.25)
    persp = CAM_D / denom
    sx = CX + xr * SCALE * persp
    sy = PIV_Y - yt * SCALE * persp
    return sx, sy, zt


def draw_champagne_glass_dots(surface, cx, base_y, tilt_deg, elapsed, glass_cloud, bubbles_data):
    """Dibuja una copa de champán completa únicamente mediante puntos."""
    rad = np.radians(tilt_deg)
    ca, sa = np.cos(rad), np.sin(rad)

    lx = glass_cloud["x"]
    ly = glass_cloud["y"]
    rx = lx * ca - ly * sa
    ry = lx * sa + ly * ca

    sx = (cx + rx).astype(np.int32)
    sy = (base_y - ry).astype(np.int32)
    cols = glass_cloud["color"]

    w_surf, h_surf = surface.get_size()
    valid = (sx >= 0) & (sx < w_surf) & (sy >= 0) & (sy < h_surf)
    for x_i, y_i, c_i in zip(sx[valid], sy[valid], cols[valid]):
        surface.set_at((int(x_i), int(y_i)), (int(c_i[0]), int(c_i[1]), int(c_i[2])))

    prog = (bubbles_data["phase"] + elapsed * bubbles_data["spd"]) % 1.0
    by_loc = 88.0 + prog * (160.0 - 88.0)
    frac = (by_loc - 84.0) / (188.0 - 84.0)
    half_w = np.maximum(2.0, (10.0 + (34.0 - 10.0) * frac - 3.5))
    bx_loc = bubbles_data["u"] * half_w

    b_rx = bx_loc * ca - by_loc * sa
    b_ry = bx_loc * sa + by_loc * ca
    b_sx = (cx + b_rx).astype(np.int32)
    b_sy = (base_y - b_ry).astype(np.int32)
    b_valid = (b_sx >= 0) & (b_sx < w_surf) & (b_sy >= 0) & (b_sy < h_surf)
    for x_i, y_i in zip(b_sx[b_valid], b_sy[b_valid]):
        surface.set_at((int(x_i), int(y_i)), (255, 253, 225))


def render_new_year_window(ny_screen, scene, elapsed_ny, user_name, font_big, font_med, font_hint, font_footer):
    """Dibuja la ventana con botella grande por puntos encima de !FELIZ AÑO NUEVO 2027! entre las copas."""
    ny_screen.fill(NY_BG)

    cycle_len = 6.2
    c_time = elapsed_ny % cycle_len
    for b in scene["ny_bursts"]:
        age = c_time - b["start"]
        if 0.0 <= age <= 1.8:
            fade = max(0.0, 1.0 - age / 1.8)
            px = (b["cx"] + b["vx"] * age).astype(np.int32)
            py = (b["cy"] + b["vy"] * age + 65.0 * (age**2)).astype(np.int32)
            col = tuple(int(v) for v in np.clip(b["color"] * fade * 1.25, 0, 255))
            valid = (px >= 0) & (px < NY_W) & (py >= 0) & (py < NY_H)
            for x_i, y_i in zip(px[valid], py[valid]):
                ny_screen.set_at((int(x_i), int(y_i)), col)

    cf = scene["ny_confetti"]
    pal = scene["ny_palette"]
    for i in range(len(cf["x"])):
        y_pos = (cf["y"][i] + elapsed_ny * cf["spd"][i]) % NY_H
        x_pos = cf["x"][i] + cf["sway_amp"][i] * np.sin(elapsed_ny * 2.2 + cf["sway_phase"][i])
        sz = int(cf["size"][i])
        col = pal[cf["color_idx"][i]]
        pygame.draw.rect(ny_screen, col, pygame.Rect(int(x_pos), int(y_pos), sz, sz))

    emerge_p = ease_out_cubic(min(1.0, elapsed_ny / 0.9))
    pulse_ny = 0.5 + 0.5 * np.sin(elapsed_ny * 4.5)
    center_x = NY_W // 2

    name_color = (255, 215, 95)
    msg_color = (255, 255, 255)
    ny_segments = [
        [(f"{user_name}:", name_color), (" Que este nuevo año traiga mucha salud,", msg_color)],
        [("éxito en el trabajo y bienestar para ti y tu familia", msg_color)],
    ]
    top_y = int(34 + 3 * emerge_p)
    ny_bottom = render_colored_lines(
        ny_screen,
        font_big,
        ny_segments,
        center_x=center_x,
        first_center_y=top_y,
        alpha=int(255 * emerge_p),
        line_gap=6,
    )

    s_surf = font_med.render(f"— {SENDER_AREA}", True, (130, 230, 255))
    s_surf.set_alpha(int(235 * emerge_p))
    s_rect = s_surf.get_rect(center=(center_x, ny_bottom + 14))
    ny_screen.blit(s_surf, s_rect)

    glasses_y = NY_H - 135
    spread = 250 + 15 * emerge_p
    rock = 7.0 * np.sin(elapsed_ny * 3.0)

    draw_champagne_glass_dots(
        ny_screen, int(center_x - spread), glasses_y, -10.0 + rock, elapsed_ny, scene["glass_cloud"], scene["bubbles"]
    )
    draw_champagne_glass_dots(
        ny_screen, int(center_x + spread), glasses_y, 10.0 - rock, elapsed_ny, scene["glass_cloud"], scene["bubbles"]
    )

    ny_text_y = glasses_y - 42
    draw_dot_cloud_text(
        ny_screen,
        scene["ny_dots"],
        center_x=center_x,
        center_y=ny_text_y,
        elapsed=elapsed_ny,
        reveal_p=min(1.0, elapsed_ny / 1.2),
        pulse=pulse_ny,
    )

    bottle_tilt = 5.0 * np.sin(elapsed_ny * 2.5)
    draw_champagne_bottle_dots(
        ny_screen,
        cx=center_x,
        base_y=ny_text_y - 28,
        tilt_deg=bottle_tilt,
        elapsed=elapsed_ny,
        bottle_cloud=scene["bottle_cloud"],
    )

    h_surf = font_hint.render("Cierra esta ventana o pulsa ESPACIO / R para volver al árbol", True, (150, 165, 190))
    h_rect = h_surf.get_rect(center=(center_x, NY_H - 36))
    ny_screen.blit(h_surf, h_rect)

    draw_footer(ny_screen, font_footer, center_x, NY_H - 14)

    pygame.display.flip()


def ask_user_name(args_name):
    if args_name and args_name.strip():
        return args_name.strip()
    try:
        entered = input("Ingresa tu nombre (ej. Juan): ").strip()
    except EOFError:
        entered = ""
    return entered if entered else "Amigo/a"


def main():
    parser = argparse.ArgumentParser(description="Celebración de Año Nuevo 3D con micro-puntos")
    parser.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    parser.add_argument("--nombre", type=str, default="", help="Tu nombre (opcional)")
    args = parser.parse_args()

    user_name = ask_user_name(args.nombre)
    name_color = (255, 215, 95)
    msg_color = (255, 255, 255)
    xmas_segments = [
        [(f"{user_name}:", name_color), (" Te deseo una feliz navidad", msg_color)],
        [("llena de paz, alegría y unión familiar", msg_color)],
    ]

    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    pygame.init()
    current_track = ""
    main_screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"feliz_fiestas.py - {user_name}")
    clock = pygame.time.Clock()

    font_msg = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 20, bold=True)
    font_sub = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 14, bold=True)
    font_ny_big = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 21, bold=True)
    font_ny_med = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 18, bold=True)
    font_ny_hint = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 14, bold=False)
    font_footer = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 12, bold=False)

    scene = build_scene(args.seed)
    t = 0.0
    paused = False
    show_sub = True
    opened_this_cycle = False
    ny_elapsed = 0.0

    confetti_palette = np.array(
        [
            (215, 232, 250),
            (255, 215, 95),
            (110, 225, 255),
            (255, 135, 195),
        ],
        dtype=np.uint8,
    )

    running = True
    while running:
        current_track = play_presentation_track(XMAS_MUSIC_PATH, current_track, paused)
        dt = clock.tick(30) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                    opened_this_cycle = False
                    ny_elapsed = 0.0
                elif event.key == pygame.K_t:
                    show_sub = not show_sub

        if not paused:
            prev_t = t
            t = (t + dt) % LOOP
            if t < prev_t:
                opened_this_cycle = False

        if t >= T_MSG and not opened_this_cycle:
            opened_this_cycle = True
            ny_elapsed = 0.0
            current_track = play_presentation_track(NY_MUSIC_PATH, current_track, paused)
            ny_win = pygame.display.set_mode((NY_W, NY_H))
            pygame.display.set_caption(f"¡Feliz Año Nuevo para {user_name}! - {SENDER_AREA}")
            ny_running = True
            while ny_running and running:
                current_track = play_presentation_track(NY_MUSIC_PATH, current_track, paused)
                ny_dt = clock.tick(30) / 1000.0
                if not paused:
                    ny_elapsed += ny_dt
                for ny_ev in pygame.event.get():
                    if ny_ev.type == pygame.QUIT:
                        ny_running = False
                    elif ny_ev.type == pygame.KEYDOWN:
                        if ny_ev.key == pygame.K_SPACE:
                            paused = not paused
                        elif ny_ev.key == pygame.K_ESCAPE:
                            ny_running = False
                        elif ny_ev.key == pygame.K_r:
                            t = 0.0
                            opened_this_cycle = False
                            ny_running = False
                render_new_year_window(
                    ny_win,
                    scene,
                    ny_elapsed,
                    user_name,
                    font_ny_big,
                    font_ny_med,
                    font_ny_hint,
                    font_footer,
                )

            main_screen = pygame.display.set_mode((W, H))
            pygame.display.set_caption(f"feliz_fiestas.py - {user_name}")
            current_track = play_presentation_track(XMAS_MUSIC_PATH, current_track, paused)

        angle = t * ROT_SPEED
        pulse = 0.5 + 0.5 * np.sin((t - T_PULSE) * 5.0) if t >= T_PULSE else 0.0

        xs_all, ys_all, zs_all, cols_all = [], [], [], []

        def push(x, y, z, col_arr):
            if x.size == 0:
                return
            xs_all.append(x)
            ys_all.append(y)
            zs_all.append(z)
            cols_all.append(col_arr)

        # 1. Confeti / partículas ambientales multicolor
        p_snow = ease_out_cubic(phase_progress(t, T_SNOW))
        if p_snow > 0:
            sx, sy, sz, sspd, sph, scid = scene["snow"]
            n_vis = int(len(sx) * p_snow)
            sy_cur = (sy[:n_vis] - t * sspd[:n_vis]) % 1.45
            sx_cur = sx[:n_vis] + 0.045 * np.sin(t * 1.4 + sph[:n_vis])
            px, py, pz = project_px(sx_cur, sy_cur, sz[:n_vis], angle * 0.25)
            col_s = confetti_palette[scid[:n_vis]]
            push(px, py, pz, col_s)

        # 2. Base central + anillo festivo en el suelo
        p_trunk = ease_out_cubic(phase_progress(t, T_TRUNK))
        if p_trunk > 0:
            tx, ty, tz = scene["trunk"]
            mask = ty <= (Y0 + 0.04) * p_trunk
            px, py, pz = project_px(tx[mask], ty[mask], tz[mask], angle)
            shade = np.clip(0.55 + 0.45 * (pz / 0.12), 0.35, 1.0)
            c_tr = (shade[:, None] * np.array([150, 95, 55])).astype(np.uint8)
            push(px, py, pz, c_tr)

            fr = scene["floor_ring"]
            f_mask = ((fr["angle"] - angle) % TAU) <= (TAU * p_trunk)
            if np.any(f_mask):
                fpx, fpy, fpz = project_px(fr["x"][f_mask], fr["y"][f_mask], fr["z"][f_mask], angle)
                ring_pulse = 0.65 + 0.35 * np.sin(t * 4.0 + fr["angle"][f_mask] * 6.0)
                c_fl = np.clip(
                    np.array([95, 165, 225], dtype=np.float32)[None, :] * ring_pulse[:, None] * (1.0 + 0.25 * pulse),
                    0,
                    255,
                ).astype(np.uint8)
                push(fpx, fpy, fpz, c_fl)

        # 3. Follaje festivo
        p_needle = ease_out_cubic(phase_progress(t, T_NEEDLE))
        if p_needle > 0:
            nd = scene["needles"]
            mask = nd["h"] <= p_needle
            px, py, pz = project_px(nd["x"][mask], nd["y"][mask], nd["z"][mask], angle)
            shade = np.clip(0.45 + 0.55 * nd["r_norm"][mask] + 0.15 * pz, 0.28, 1.0)
            bright = 1.0 + 0.22 * pulse
            c_nd = np.stack(
                [
                    np.clip(shade * 38 * bright, 0, 255),
                    np.clip(shade * 195 * bright, 0, 255),
                    np.clip(shade * 82 * bright, 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)
            push(px, py, pz, c_nd)

        # 4. Serpentina dorada
        p_garland = ease_out_cubic(phase_progress(t, T_GARLAND))
        if p_garland > 0:
            gl = scene["garland"]
            mask = gl["h"] <= p_garland
            px, py, pz = project_px(gl["x"][mask], gl["y"][mask], gl["z"][mask], angle)
            c_gl = np.full((px.shape[0], 3), (250, 215, 95), dtype=np.uint8)
            push(px, py, pz, c_gl)

        # 5. Esferas festivas
        p_balls = ease_out_cubic(phase_progress(t, T_BALLS))
        if p_balls > 0:
            bl = scene["balls"]
            mask = bl["h"] <= p_balls
            px, py, pz = project_px(bl["x"][mask], bl["y"][mask], bl["z"][mask], angle)
            push(px, py, pz, bl["color"][mask])

        # 6. Luces centelleantes
        p_lights = ease_out_cubic(phase_progress(t, T_LIGHTS))
        if p_lights > 0:
            lt = scene["lights"]
            mask = lt["h"] <= p_lights
            px, py, pz = project_px(lt["x"][mask], lt["y"][mask], lt["z"][mask], angle)
            twinkle = 0.45 + 0.55 * (0.5 + 0.5 * np.sin(t * 6.5 + lt["phase"][mask]))
            c_lt = np.clip(lt["color"][mask] * twinkle[:, None] * (1.0 + 0.3 * pulse), 0, 255).astype(np.uint8)
            push(px, py, pz, c_lt)

        # 7. Cajas / detalles en la base
        p_gifts = ease_out_cubic(phase_progress(t, T_GIFTS))
        if p_gifts > 0:
            gf = scene["gifts"]
            n_g = int(len(gf["x"]) * p_gifts)
            px, py, pz = project_px(gf["x"][:n_g], gf["y"][:n_g], gf["z"][:n_g], angle)
            push(px, py, pz, gf["color"][:n_g])

        # 8. Fuegos artificiales de Año Nuevo con estela
        for bx, by, bz, t0, vx, vy, vz, bcol in scene["fireworks"]:
            age = (t - t0) % LOOP
            if 0.0 <= age <= 2.5:
                fade = max(0.0, 1.0 - age / 2.5)
                for step_back, trail_scale in [(0.0, 1.25), (0.04, 0.65), (0.08, 0.32)]:
                    a = max(0.0, age - step_back)
                    fx = bx + vx * a
                    fy = by + vy * a - 0.18 * (a**2)
                    fz = bz + vz * a
                    px, py, pz = project_px(fx, fy, fz, angle * 0.3)
                    c_fw = np.clip(bcol * fade * trail_scale, 0, 255).astype(np.uint8)
                    push(px, py, pz, np.broadcast_to(c_fw, (px.shape[0], 3)))

        # 9. Estrella 3D en la cima
        if t >= T_STAR:
            st = scene["star"]
            px, py, pz = project_px(st["x"], st["y"], st["z"], angle * 1.4)
            star_bright = 0.8 + 0.2 * np.sin(t * 7.0) + 0.25 * pulse
            c_st = np.clip(np.array([255, 232, 115], dtype=np.float32) * star_bright, 0, 255).astype(np.uint8)
            push(px, py, pz, np.broadcast_to(c_st, (px.shape[0], 3)))

        main_screen.fill(WIN_BG)

        if xs_all:
            xs = np.concatenate(xs_all).astype(np.int32)
            ys = np.concatenate(ys_all).astype(np.int32)
            zs = np.concatenate(zs_all)
            cols = np.concatenate(cols_all)

            valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            xs, ys, zs, cols = xs[valid], ys[valid], zs[valid], cols[valid]
            order = np.argsort(zs)

            for i in order:
                main_screen.set_at(
                    (int(xs[i]), int(ys[i])),
                    (int(cols[i, 0]), int(cols[i, 1]), int(cols[i, 2])),
                )

        if t >= T_STAR:
            sx, sy, _ = project_px(np.array([0.0]), np.array([Y_STAR]), np.array([0.0]), angle)
            cx_s, cy_s = int(sx[0]), int(sy[0])
            star_glow = 0.75 + 0.25 * np.sin(t * 7.0) + 0.25 * pulse
            for rad, alpha in [(24, 18), (13, 38), (6, 75)]:
                glow_s = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
                pygame.draw.circle(
                    glow_s,
                    (255, 230, 110, int(min(alpha * star_glow, 255))),
                    (rad, rad),
                    rad,
                )
                main_screen.blit(glow_s, (cx_s - rad, cy_s - rad))

        # 10. Mensaje navideño centrado en dos líneas + !FELIZ NAVIDAD! centrado en su lugar
        msg_alpha = int(255 * ease_out_cubic(min(1.0, t / 0.6)))
        msg_bottom = render_colored_lines(
            main_screen,
            font_msg,
            xmas_segments,
            center_x=CX,
            first_center_y=MSG_ROW * CH,
            alpha=msg_alpha,
            line_gap=6,
        )

        sub_bottom = msg_bottom
        if show_sub:
            sub_surf = font_sub.render(f"— {SENDER_AREA}", True, (150, 225, 255))
            sub_surf.set_alpha(int(msg_alpha * 0.85))
            sub_rect = sub_surf.get_rect(center=(CX, msg_bottom + 14))
            main_screen.blit(sub_surf, sub_rect)
            sub_bottom = sub_rect.bottom

        draw_dot_cloud_text(
            main_screen,
            scene["xmas_dots"],
            center_x=CX,
            center_y=sub_bottom + 34,
            elapsed=t,
            reveal_p=min(1.0, t / 1.4),
            pulse=pulse,
        )

        draw_footer(main_screen, font_footer, CX, H - 18)

        pygame.display.flip()

    if pygame.mixer.get_init():
        try:
            pygame.mixer.music.stop()
        except pygame.error:
            pass
    pygame.quit()


if __name__ == "__main__":
    main()