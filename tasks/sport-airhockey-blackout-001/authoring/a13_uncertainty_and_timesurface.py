#!/usr/bin/env python3
"""Quantify annotation and video-only localization uncertainty on the left-banked
return A13 (0-based index 12, paired with B10 across a 25-tick blackout), and
render a chunk-clean PNG time-surface visualization of the left-bank + lower-end
double-collision return.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import struct
import zipfile
import zlib

import cv2
import numpy as np

import build_assets as ba
import reference_solver as rs

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "environment" / "assets"
DEFAULT_ARCHIVE = (
    ROOT.parents[1] / "scratch" / "sports5" / "partial_air-hockey-datasets.zip"
)
OUT_JSON = Path(__file__).with_name("a13_uncertainty_audit.json")
OUT_PNG = Path(__file__).with_name("a13_left_bank_timesurface.png")


def write_clean_rgb_png(path: Path, rgb: np.ndarray) -> None:
    """Write a standard 8-bit RGB PNG containing ONLY IHDR, IDAT, and IEND chunks
    (zero tEXt/zTXt/iTXt/eXIf ancillary metadata chunks)."""
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
    h, w, _ = rgb.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    idat = zlib.compress(raw_rows, level=9)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def active_centroid(frame: np.ndarray) -> np.ndarray:
    y, x = np.where(frame != 127)
    return np.array([float(x.mean()), float(y.mean())])


def active_median(frame: np.ndarray) -> np.ndarray:
    y, x = np.where(frame != 127)
    return np.array([float(np.median(x)), float(np.median(y))])


def specular_bank_prediction(a_obs: np.ndarray, b_obs: np.ndarray, theta_base: np.ndarray, transfer: float, extra_time: float = 0.0) -> dict:
    theta_mod = np.array([theta_base[0], theta_base[1], theta_base[2], transfer, extra_time], dtype=np.float64)
    terms = rs.project(a_obs, b_obs, theta_mod)
    t, x, u, y, bank = terms
    pred = rs.answer(terms)["turns"]
    a13_row = pred[12]
    b_idx = a13_row[0] - 1
    return {
        "transfer_factor": transfer,
        "extra_time_ticks": extra_time,
        "a13_approach_extrapolated_x": round(float(x[12]), 3),
        "b10_departure_extrapolated_x": round(float(y[b_idx]), 3),
        "a13_predicted_turn": a13_row,
        "a13_column_error_vs_gt_41": int(a13_row[3] - 41),
    }


def render_visualization(
    a13_frames: np.ndarray,
    b10_frames: np.ndarray,
    uncut_frames: dict[int, np.ndarray],
    uncut_boxes: dict[int, tuple[float, float, float, float]],
    e_tick: int,
    gap: int,
    peak_rel: int,
    theta: np.ndarray,
    a_pts: np.ndarray,
    b_pts: np.ndarray,
    bootstrap_cols: np.ndarray,
) -> np.ndarray:
    """Render a crisp 3-panel 1320 x 420 RGB diagnostic time-surface figure."""
    W, H = 1320, 420
    canvas = np.full((H, W, 3), 248, dtype=np.uint8)

    # Header bar
    cv2.rectangle(canvas, (0, 0), (W - 1, 36), (26, 33, 46), -1)
    cv2.putText(
        canvas,
        "sport-airhockey-blackout-001 | A13 Left-Bank + Lower-End Return Time-Surface & Uncertainty Audit",
        (16, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (242, 245, 250),
        1,
        cv2.LINE_AA,
    )

    # ROI crop on table: x in [0, 300), y in [40, 272) -> 300 x 232, scaled 1.35x -> 405 x 313
    x0, x1, y0, y1 = 0, 300, 32, 272
    pw, ph = 405, 324

    def map_pt(px: float, py: float, ox: int, oy: int) -> tuple[int, int]:
        sx = ox + int(round((px - x0) / (x1 - x0) * pw))
        sy = oy + int(round((py - y0) / (y1 - y0) * ph))
        return sx, sy

    # --- Panel 1: Public blinded fragments A13 (8 ticks) + B10 (8 ticks) ---
    ox1, oy1 = 16, 66
    cv2.putText(
        canvas,
        "1. Public Blinded Fragments (A13: 8 ticks, B10: 8 ticks)",
        (ox1, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (30, 40, 55),
        1,
        cv2.LINE_AA,
    )
    ts1 = np.full((y1 - y0, x1 - x0, 3), 24, dtype=np.float32)
    # A13: approach frames ordered chronologically from earliest to last visible (a13_frames[::-1])
    chron_a = a13_frames[::-1]
    for idx, fr in enumerate(chron_a):
        crop = fr[y0:y1, x0:x1]
        w_decay = 0.35 + 0.65 * (idx / 7.0)
        mask = crop != 127
        # Warm amber/orange recency for approach A13
        color = np.array([255.0, 155.0 + 70.0 * (idx / 7.0), 45.0]) * w_decay
        ts1[mask] = np.maximum(ts1[mask], color)
    for idx, fr in enumerate(b10_frames):
        crop = fr[y0:y1, x0:x1]
        w_decay = 0.35 + 0.65 * ((7 - idx) / 7.0)
        mask = crop != 127
        # Cool cyan/blue recency for departure B10
        color = np.array([55.0, 185.0 + 55.0 * ((7 - idx) / 7.0), 255.0]) * w_decay
        ts1[mask] = np.maximum(ts1[mask], color)

    p1_img = cv2.resize(np.clip(ts1, 0, 255).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
    canvas[oy1 : oy1 + ph, ox1 : ox1 + pw] = p1_img
    cv2.rectangle(canvas, (ox1, oy1), (ox1 + pw, oy1 + ph), (90, 100, 115), 1)

    # Draw measured A13 and B10 points + tolerance band [30, 52] at turn row y_turn ~ 235.5
    y_turn = float(theta[1])
    tol_l, tol_y = map_pt(30.0, y_turn, ox1, oy1)
    tol_r, _ = map_pt(52.0, y_turn, ox1, oy1)
    cv2.line(canvas, (tol_l, tol_y), (tol_r, tol_y), (110, 235, 130), 3, cv2.LINE_AA)
    for pt in a_pts[::-1]:
        cv2.circle(canvas, map_pt(pt[0], pt[1], ox1, oy1), 2, (255, 180, 70), -1, cv2.LINE_AA)
    for pt in b_pts:
        cv2.circle(canvas, map_pt(pt[0], pt[1], ox1, oy1), 2, (90, 210, 255), -1, cv2.LINE_AA)

    # Mark GT (41), solver (35), and high run (29)
    for col_x, clr, lbl, dy_txt in (
        (41.0, (80, 240, 110), "GT x=41", -12),
        (35.0, (255, 225, 85), "Ref x=35", 16),
        (29.0, (255, 85, 95), "High x=29", -26),
    ):
        px_m, py_m = map_pt(col_x, y_turn, ox1, oy1)
        cv2.drawMarker(canvas, (px_m, py_m), clr, cv2.MARKER_CROSS, 10, 2, cv2.LINE_AA)
        cv2.putText(canvas, lbl, (px_m + 5, py_m + dy_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.36, clr, 1, cv2.LINE_AA)

    # --- Panel 2: Authoring-only uncut 25-tick blackout time-surface ---
    ox2, oy2 = 442, 66
    cv2.putText(
        canvas,
        "2. Uncut Sensor Blackout Time-Surface (Hidden Ticks 1..25)",
        (ox2, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (30, 40, 55),
        1,
        cv2.LINE_AA,
    )
    ts2 = np.full((y1 - y0, x1 - x0, 3), 20, dtype=np.float32)
    for rel_t in range(1, gap + 1):
        fr = uncut_frames[e_tick + rel_t][y0:y1, x0:x1]
        frac = (rel_t - 1) / max(gap - 1, 1)
        # Continuous plasma-like time progression: magenta (t=1) -> green-yellow (t=12 turn) -> cyan (t=25)
        r_c = 245.0 * max(0.0, 1.0 - 1.4 * abs(frac - 0.25))
        g_c = 235.0 * max(0.15, 1.0 - 1.6 * abs(frac - 0.50))
        b_c = 250.0 * max(0.20, frac)
        on_mask = fr == 255
        off_mask = fr == 0
        ts2[on_mask] = np.maximum(ts2[on_mask], np.array([r_c, g_c, b_c]))
        ts2[off_mask] = np.maximum(ts2[off_mask], np.array([r_c, g_c, b_c]) * 0.72)

    p2_img = cv2.resize(np.clip(ts2, 0, 255).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
    canvas[oy2 : oy2 + ph, ox2 : ox2 + pw] = p2_img
    cv2.rectangle(canvas, (ox2, oy2), (ox2 + pw, oy2 + ph), (90, 100, 115), 1)

    # Overlay uncut GT center path, uncut event balanced-lobe path, and separated callouts
    path_pts = []
    lobe_pts = []
    # Locate the first local horizontal reversal (left-rail cushion bounce at t=4 in perspective)
    lobe_xs = {rt: float(rs.measure(uncut_frames[e_tick + rt])[0]) for rt in range(0, gap + 2)}
    local_minima = [rt for rt in range(1, peak_rel - 1) if lobe_xs[rt] < lobe_xs[rt - 1] and lobe_xs[rt] < lobe_xs[rt + 1]]
    min_lobe_rel = local_minima[0] if local_minima else min(range(1, peak_rel), key=lambda rt: lobe_xs[rt])
    for rel_t in range(-7, gap + 9):
        xmin, xmax, ymin, ymax = uncut_boxes[e_tick + rel_t]
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax) - 80.0
        path_pts.append(map_pt(cx, cy, ox2, oy2))
        lx, ly = rs.measure(uncut_frames[e_tick + rel_t])
        lobe_pts.append(map_pt(float(lx), float(ly), ox2, oy2))
    cv2.polylines(canvas, [np.array(path_pts, dtype=np.int32)], False, (195, 205, 220), 1, cv2.LINE_AA)
    cv2.polylines(canvas, [np.array(lobe_pts, dtype=np.int32)], False, (255, 235, 130), 1, cv2.LINE_AA)

    # Mark the left-rail event kink (t=min_lobe_rel) and the lower-end ROI turn (t=peak_rel) without overlap
    lx_bank, ly_bank = rs.measure(uncut_frames[e_tick + min_lobe_rel])
    p_bank = map_pt(float(lx_bank), float(ly_bank), ox2, oy2)
    cv2.circle(canvas, p_bank, 5, (255, 150, 220), 2, cv2.LINE_AA)
    cv2.line(canvas, (p_bank[0] + 6, p_bank[1] - 4), (p_bank[0] + 44, p_bank[1] - 24), (255, 150, 220), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Left-rail impact t={min_lobe_rel} (lobe x={lx_bank:.1f})",
        (p_bank[0] + 48, max(oy2 + 18, p_bank[1] - 22)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (255, 165, 225),
        1,
        cv2.LINE_AA,
    )

    xmin, xmax, ymin, ymax = uncut_boxes[e_tick + peak_rel]
    p_tl = map_pt(xmin, ymin - 80.0, ox2, oy2)
    p_br = map_pt(xmax, ymax - 80.0, ox2, oy2)
    cv2.rectangle(canvas, p_tl, p_br, (80, 245, 120), 1)
    cv2.putText(
        canvas,
        f"Lower-end turn t={peak_rel} (ROI x=40.5 -> 41)",
        (p_br[0] + 8, min(oy2 + ph - 10, p_br[1] - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (95, 245, 130),
        1,
        cv2.LINE_AA,
    )

    # --- Panel 3: Turn-neighborhood event crops & horizontal uncertainty budget ---
    ox3, oy3 = 868, 66
    pw3 = 436
    cv2.putText(
        canvas,
        "3. Turn Strip (t=10..14) & Column Uncertainty vs +-11 px Band",
        (ox3, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (30, 40, 55),
        1,
        cv2.LINE_AA,
    )
    cv2.rectangle(canvas, (ox3, oy3), (ox3 + pw3, oy3 + ph), (255, 255, 255), -1)
    cv2.rectangle(canvas, (ox3, oy3), (ox3 + pw3, oy3 + ph), (190, 198, 210), 1)

    # Top half of Panel 3: 5 zoomed 76x76 patches around (x=41, y=224) for rel_t = 10, 11, 12, 13, 14
    for idx, rel_t in enumerate(range(peak_rel - 2, peak_rel + 3)):
        fr = uncut_frames[e_tick + rel_t]
        xmin, xmax, ymin, ymax = uncut_boxes[e_tick + rel_t]
        cx_gt, cy_gt = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax) - 80.0
        lobe_c = rs.measure(fr)
        px0, px1 = 4, 84
        py0, py1 = 184, 264
        sub = fr[py0:py1, px0:px1]
        rgb_sub = np.full((*sub.shape, 3), 236, dtype=np.uint8)
        rgb_sub[sub == 255] = (30, 115, 230)
        rgb_sub[sub == 0] = (225, 70, 55)
        zoom = cv2.resize(rgb_sub, (76, 76), interpolation=cv2.INTER_NEAREST)
        zx = ox3 + 12 + idx * 84
        zy = oy3 + 24
        canvas[zy : zy + 76, zx : zx + 76] = zoom
        border_c = (40, 175, 75) if rel_t == peak_rel else (160, 170, 185)
        cv2.rectangle(canvas, (zx, zy), (zx + 76, zy + 76), border_c, 2 if rel_t == peak_rel else 1)
        # GT box and lobe center inside zoom
        bx0 = zx + int(round((xmin - px0) / 80.0 * 76))
        bx1 = zx + int(round((xmax - px0) / 80.0 * 76))
        by0 = zy + int(round((ymin - 80.0 - py0) / 80.0 * 76))
        by1 = zy + int(round((ymax - 80.0 - py0) / 80.0 * 76))
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (40, 175, 75), 1)
        lx = zx + int(round((lobe_c[0] - px0) / 80.0 * 76))
        ly = zy + int(round((lobe_c[1] - py0) / 80.0 * 76))
        cv2.circle(canvas, (lx, ly), 2, (20, 20, 20), -1)
        cv2.putText(
            canvas,
            f"t={rel_t} x={cx_gt:.1f}",
            (zx + 2, zy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            (30, 40, 55),
            1,
            cv2.LINE_AA,
        )

    # Bottom half of Panel 3: Horizontal scale [18 .. 62] px comparison chart
    ax_l, ax_r = ox3 + 24, ox3 + pw3 - 24
    col_min, col_max = 18.0, 62.0

    def col_to_x(c: float) -> int:
        return ax_l + int(round((c - col_min) / (col_max - col_min) * (ax_r - ax_l)))

    band_top, band_bot = oy3 + 122, oy3 + ph - 36
    cv2.rectangle(canvas, (col_to_x(30.0), band_top), (col_to_x(52.0), band_bot), (226, 247, 231), -1)
    cv2.line(canvas, (col_to_x(30.0), band_top), (col_to_x(30.0), band_bot), (85, 185, 105), 1)
    cv2.line(canvas, (col_to_x(52.0), band_top), (col_to_x(52.0), band_bot), (85, 185, 105), 1)
    cv2.line(canvas, (col_to_x(41.0), band_top), (col_to_x(41.0), band_bot), (40, 155, 65), 1)

    xmin_p, xmax_p, _, _ = uncut_boxes[e_tick + peak_rel]
    gt_cx = 0.5 * (xmin_p + xmax_p)
    uncut_lobe_x = float(rs.measure(uncut_frames[e_tick + peak_rel])[0])
    ci_lo, ci_hi = float(np.percentile(bootstrap_cols, 2.5)), float(np.percentile(bootstrap_cols, 97.5))
    boot_mean = float(np.mean(bootstrap_cols))

    rows_viz = [
        ("GT ROI center (t=12, +-1 tick)", gt_cx, min(0.5 * (uncut_boxes[e_tick + peak_rel - 1][0] + uncut_boxes[e_tick + peak_rel - 1][1]), 0.5 * (uncut_boxes[e_tick + peak_rel + 1][0] + uncut_boxes[e_tick + peak_rel + 1][1])), max(0.5 * (uncut_boxes[e_tick + peak_rel - 1][0] + uncut_boxes[e_tick + peak_rel - 1][1]), 0.5 * (uncut_boxes[e_tick + peak_rel + 1][0] + uncut_boxes[e_tick + peak_rel + 1][1])), (35, 155, 65)),
        ("Uncut event balanced-lobe center", uncut_lobe_x, uncut_lobe_x - 1.81, uncut_lobe_x + 1.81, (45, 115, 210)),
        ("Video-only ref solver (95% CI)", 35.0, ci_lo, ci_hi, (215, 140, 20)),
        ("Astra-high isotropic bank (x=29)", 29.0, 29.0, 29.0, (215, 45, 55)),
    ]

    for r_i, (label, val, lo_v, hi_v, clr) in enumerate(rows_viz):
        ry = band_top + 24 + r_i * 38
        cv2.putText(canvas, label, (ax_l, ry - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (45, 55, 70), 1, cv2.LINE_AA)
        if hi_v > lo_v:
            cv2.line(canvas, (col_to_x(lo_v), ry + 4), (col_to_x(hi_v), ry + 4), clr, 3, cv2.LINE_AA)
        cv2.circle(canvas, (col_to_x(val), ry + 4), 4, clr, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{val:.1f} px",
            (min(ax_r - 44, col_to_x(max(val, hi_v)) + 6), ry + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            clr,
            1,
            cv2.LINE_AA,
        )

    # X-axis ticks (space 29 and 30 cleanly by labeling tolerance band on right side of band_top)
    cv2.putText(
        canvas,
        "tol [30, 52]",
        (col_to_x(42.5), band_top + 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (45, 140, 65),
        1,
        cv2.LINE_AA,
    )
    cv2.line(canvas, (ax_l, band_bot), (ax_r, band_bot), (110, 120, 135), 1)
    for c_tick in (20, 29, 35, 41, 52, 60):
        tx = col_to_x(float(c_tick))
        cv2.line(canvas, (tx, band_bot), (tx, band_bot + 4), (90, 100, 115), 1)
        cv2.putText(
            canvas,
            str(c_tick),
            (tx - 6, band_bot + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (50, 60, 75),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "Sensor column x (px) | Green shaded band = pre-frozen [30, 52] (+-11 px) tolerance",
        (ox3 + 12, oy3 + ph - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.32,
        (60, 85, 65),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        canvas,
        "Footer: Left = public input.mp4 only; Center & Right top = uncut PUCK static_camera source events & ROI annotations (Zenodo 11371798, CC BY 4.0).",
        (16, 408),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (85, 95, 110),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-png", type=Path, default=OUT_PNG)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    gt = json.loads((ROOT / "tests" / "gt.json").read_text(encoding="utf-8"))
    assert gt["turns"][12] == [10, 25, 12, 41]

    # Identify exact CUTS provenance of A13 (0-based index 12 in shuffled approaches).
    rng_shuffle = random.Random(0x2A9F34F1C5B8D346)
    shuffled_a = rng_shuffle.sample(ba.CUTS, len(ba.CUTS))
    shuffled_b = [(k, e + gap + 1) for k, e, gap in ba.CUTS] + ba.UNMATCHED
    rng_shuffle.shuffle(shuffled_b)

    rec_id, e_tick, gap = shuffled_a[12]
    assert shuffled_b.index((rec_id, e_tick + gap + 1)) + 1 == 10 and gap == 25

    # Video-only localization analysis from public input.mp4
    images = rs.read_video(args.assets / "input.mp4")
    approaches, departures = rs.partition(images)
    a_obs, b_obs = rs.partition(np.array([rs.measure(im) for im in images]))
    pred_nominal, diag = rs.solve(a_obs, b_obs)
    theta_hat = np.array(diag["parameters"], dtype=np.float64)
    t_a, x_a, u_b, y_b, bank_mask = rs.project(a_obs, b_obs, theta_hat)

    # Raw centroid and active-median detector ablations under the same unsupervised solver
    ca, cb = rs.partition(np.array([active_centroid(im) for im in images]))
    theta_cent, _ = rs.calibrate(ca, cb)
    pred_cent = rs.answer(rs.project(ca, cb, theta_cent))["turns"]

    ma, mb = rs.partition(np.array([active_median(im) for im in images]))
    theta_med, _ = rs.calibrate(ma, mb)
    pred_med = rs.answer(rs.project(ma, mb, theta_med))["turns"]

    # Leave-one-frame-out jackknife across the 8 A13 approach frames and 8 B10 departure frames
    design_full = np.column_stack([np.ones(8), np.arange(8)])
    origin = np.array([320.0, 220.0])
    horizon, height, bend, transfer, extra_t = theta_hat
    scale = horizon + origin[1]

    def extrapolate_single_subset(pts8: np.ndarray, keep_mask: np.ndarray, is_bank: bool) -> tuple[float, float]:
        q = (pts8[keep_mask] - origin) * scale / (horizon + pts8[keep_mask, 1:])
        d_sub = design_full[keep_mask]
        coef = np.linalg.pinv(d_sub) @ q
        pos, vel = coef[0], coef[1]
        target = 0.0
        for _ in range(4):
            u = (target - pos[1]) / vel[1]
            end = pos + vel * u
            col = origin[0] + end[0] * scale / (scale - end[1])
            row = height - bend * ((col - origin[0]) / 300.0) ** 2
            target = (row - origin[1]) * scale / (horizon + row)
        if is_bank and col < 0:
            return float(-u + extra_t), float(-transfer * col)
        return float(-u), float(col)

    jackknife_cols = []
    for drop_a in range(8):
        mask = np.arange(8) != drop_a
        _, xa_sub = extrapolate_single_subset(a_obs[12], mask, True)
        jackknife_cols.append(0.5 * (xa_sub + float(y_b[9])))
    for drop_b in range(8):
        mask = np.arange(8) != drop_b
        _, yb_sub = extrapolate_single_subset(b_obs[9], mask, False)
        jackknife_cols.append(0.5 * (float(x_a[12]) + yb_sub))
    jackknife_cols = np.array(jackknife_cols)

    # 200-trial observation perturbation + full population nonlinear refit (sigma = 1.28 px per axis,
    # matching the 1.81 px 2D median event-to-box discrepancy: 1.81 / sqrt(2) = 1.28 px)
    from scipy.optimize import least_squares
    rng_boot = np.random.default_rng(20261227)
    j_fixed = np.array([row[0] - 1 for row in pred_nominal["turns"]])
    delay_fixed = np.array([row[1] + 1 for row in pred_nominal["turns"]])

    boot_cols_continuous = []
    boot_cols_rounded = []
    boot_transfers = []
    for _ in range(200):
        a_pert = a_obs + rng_boot.normal(0.0, 1.28, size=a_obs.shape)
        b_pert = b_obs + rng_boot.normal(0.0, 1.28, size=b_obs.shape)

        def res_fn(th):
            ta, xa, ub, yb, bnk = rs.project(a_pert, b_pert, th)
            return np.r_[
                (ta + ub[j_fixed] - delay_fixed) / 0.95,
                (xa - yb[j_fixed]) / np.where(bnk, 8.0, 4.0),
            ]

        th_fit = least_squares(
            res_fn,
            theta_hat,
            bounds=([90, 180, -35, 0.1, -3], [930, 300, 35, 1.0, 5.0]),
        ).x
        terms_b = rs.project(a_pert, b_pert, th_fit)
        _, xa_b, _, yb_b, _ = terms_b
        c_val = 0.5 * (float(xa_b[12]) + float(yb_b[9]))
        boot_cols_continuous.append(c_val)
        boot_cols_rounded.append(int(np.floor(c_val + 0.5)))
        boot_transfers.append(float(th_fit[3]))

    boot_cols_continuous = np.array(boot_cols_continuous)
    boot_cols_rounded = np.array(boot_cols_rounded)
    boot_transfers = np.array(boot_transfers)

    # Uncut raw PUCK source archive audit for A13 (and all 4 banked returns)
    if not args.archive.exists():
        raise FileNotFoundError(f"Expected PUCK archive at {args.archive}")

    with zipfile.ZipFile(args.archive) as zf:
        raw_log = zf.read(f"air-hockey-datasets/static_camera/{rec_id}/data/data.log")
        raw_gt = zf.read(f"air-hockey-datasets/static_camera/{rec_id}/data/ground_truth.csv")
        exp_log_sha, exp_gt_sha = ba.HASHES[rec_id]
        assert hashlib.sha256(raw_log).hexdigest() == exp_log_sha
        assert hashlib.sha256(raw_gt).hexdigest() == exp_gt_sha

    events = ba.decode(raw_log)
    ev_t, ev_x, ev_y, ev_p = events
    gt_table = np.loadtxt(io.BytesIO(raw_gt))

    uncut_boxes = {}
    for t_s, ymin, ymax, xmin, xmax, _ in gt_table:
        tk = round(t_s * 100)
        uncut_boxes[tk] = (float(xmin), float(xmax), float(ymin), float(ymax))

    uncut_frames = {
        e_tick + rel_t: ba.image(events, e_tick + rel_t)
        for rel_t in range(-7, gap + 9)
    }

    peak_rel = max(
        range(-7, gap + 9),
        key=lambda rt: 0.5 * (uncut_boxes[e_tick + rt][2] + uncut_boxes[e_tick + rt][3]),
    )
    assert peak_rel == 12

    # Detailed tick-by-tick uncut trajectory across the 25-tick blackout
    blackout_trajectory = []
    for rel_t in range(0, gap + 2):
        tk = e_tick + rel_t
        xmin, xmax, ymin, ymax = uncut_boxes[tk]
        fr = uncut_frames[tk]
        lobe_xy = rs.measure(fr)
        cent_xy = active_centroid(fr)
        med_xy = active_median(fr)
        sl = slice(*np.searchsorted(ev_t, [(tk - 0.5) / 100.0, (tk + 0.5) / 100.0]))
        mask_crop = (80 <= ev_y[sl]) & (ev_y[sl] < 352)
        xs_bin = ev_x[sl][mask_crop]
        blackout_trajectory.append({
            "relative_tick": rel_t,
            "recording_tick": tk,
            "gt_box_xmin_xmax": [round(xmin, 2), round(xmax, 2)],
            "gt_box_ymin_ymax_sensor": [round(ymin, 2), round(ymax, 2)],
            "gt_box_width_px": round(xmax - xmin, 2),
            "gt_box_height_px": round(ymax - ymin, 2),
            "gt_center_x": round(0.5 * (xmin + xmax), 3),
            "gt_center_y_cropped": round(0.5 * (ymin + ymax) - 80.0, 3),
            "event_balanced_lobe_x": round(float(lobe_xy[0]), 3),
            "event_active_centroid_x": round(float(cent_xy[0]), 3),
            "event_active_median_x": round(float(med_xy[0]), 3),
            "raw_event_count_in_10ms_bin": int(xs_bin.size),
            "raw_event_x_iqr_q25_q75": [
                round(float(np.percentile(xs_bin, 25)), 2),
                round(float(np.percentile(xs_bin, 75)), 2),
            ],
        })

    local_min_entries = [
        blackout_trajectory[rt]
        for rt in range(1, peak_rel - 1)
        if blackout_trajectory[rt]["event_balanced_lobe_x"] < blackout_trajectory[rt - 1]["event_balanced_lobe_x"]
        and blackout_trajectory[rt]["event_balanced_lobe_x"] < blackout_trajectory[rt + 1]["event_balanced_lobe_x"]
    ]
    min_lobe_entry = local_min_entries[0] if local_min_entries else min(
        blackout_trajectory[1:peak_rel], key=lambda r: r["event_balanced_lobe_x"]
    )
    min_x_entry = min(blackout_trajectory[1:-1], key=lambda r: r["gt_center_x"])
    turn_entry = blackout_trajectory[peak_rel]
    prev_entry = blackout_trajectory[peak_rel - 1]
    next_entry = blackout_trajectory[peak_rel + 1]

    # Render PNG time-surface figure and strip ancillary chunks
    fig_rgb = render_visualization(
        approaches[12],
        departures[9],
        uncut_frames,
        uncut_boxes,
        e_tick,
        gap,
        peak_rel,
        theta_hat,
        a_obs[12],
        b_obs[9],
        boot_cols_continuous,
    )
    write_clean_rgb_png(args.out_png, fig_rgb)

    audit_out = {
        "task_id": "sport-airhockey-blackout-001",
        "version": "0.2.0",
        "a13_provenance": {
            "approach_id": "A13 (0-based index 12)",
            "paired_departure_id": "B10 (0-based index 9)",
            "puck_static_camera_recording": rec_id,
            "last_visible_approach_tick": e_tick,
            "omitted_blackout_ticks": gap,
            "first_visible_departure_tick": e_tick + gap + 1,
            "left_cushion_impact_relative_tick": min_lobe_entry["relative_tick"],
            "left_cushion_min_event_lobe_x_px": min_lobe_entry["event_balanced_lobe_x"],
            "min_gt_roi_center_relative_tick": min_x_entry["relative_tick"],
            "min_gt_roi_center_x_px": min_x_entry["gt_center_x"],
            "lower_end_reversal_relative_tick": peak_rel,
            "lower_end_reversal_recording_tick": e_tick + peak_rel,
            "authoritative_gt_turn": gt["turns"][12],
            "pre_frozen_column_tolerance_px": 11,
            "accepted_column_interval_px": [30, 52],
        },
        "annotation_uncertainty_at_a13": {
            "turn_tick_gt_roi_box_px": {
                "xmin": turn_entry["gt_box_xmin_xmax"][0],
                "xmax": turn_entry["gt_box_xmin_xmax"][1],
                "width": turn_entry["gt_box_width_px"],
                "ymin_sensor": turn_entry["gt_box_ymin_ymax_sensor"][0],
                "ymax_sensor": turn_entry["gt_box_ymin_ymax_sensor"][1],
                "height": turn_entry["gt_box_height_px"],
                "exact_midpoint_x": turn_entry["gt_center_x"],
                "rounded_target_x": int(turn_entry["gt_center_x"] + 0.5),
            },
            "sub_frame_10ms_binning_motion_near_reversal": {
                "x_at_t_minus_1_tick_11": prev_entry["gt_center_x"],
                "x_at_t_peak_tick_12": turn_entry["gt_center_x"],
                "x_at_t_plus_1_tick_13": next_entry["gt_center_x"],
                "horizontal_velocity_across_reversal_px_per_tick": round(
                    0.5 * (next_entry["gt_center_x"] - prev_entry["gt_center_x"]), 3
                ),
                "half_tick_timing_jitter_horizontal_shift_px": round(
                    0.25 * abs(next_entry["gt_center_x"] - prev_entry["gt_center_x"]), 3
                ),
            },
            "uncut_sensor_vs_roi_box_discrepancy_at_turn_tick_12": {
                "gt_roi_midpoint_x": turn_entry["gt_center_x"],
                "uncut_balanced_polarity_lobe_x": turn_entry["event_balanced_lobe_x"],
                "uncut_active_event_centroid_x": turn_entry["event_active_centroid_x"],
                "uncut_active_event_median_x": turn_entry["event_active_median_x"],
                "lobe_minus_roi_midpoint_px": round(
                    turn_entry["event_balanced_lobe_x"] - turn_entry["gt_center_x"], 3
                ),
                "centroid_minus_roi_midpoint_px": round(
                    turn_entry["event_active_centroid_x"] - turn_entry["gt_center_x"], 3
                ),
                "dataset_wide_1148_ticks_median_2d_center_discrepancy_px": 1.81,
            },
        },
        "blinded_video_localization_uncertainty_at_a13": {
            "reference_solver_nominal": {
                "fitted_parameters_h_c_k_transfer_extratime": [round(float(v), 4) for v in theta_hat],
                "a13_unfolded_approach_intercept_x_px": round(float(-x_a[12] / theta_hat[3]), 3),
                "a13_folded_approach_estimate_x_px": round(float(x_a[12]), 3),
                "b10_departure_estimate_x_px": round(float(y_b[9]), 3),
                "two_branch_discrepancy_abs_dx_px": round(float(abs(x_a[12] - y_b[9])), 3),
                "combined_midpoint_x_continuous_px": round(0.5 * float(x_a[12] + y_b[9]), 3),
                "predicted_turn": pred_nominal["turns"][12],
                "error_vs_gt_41_px": int(pred_nominal["turns"][12][3] - 41),
                "clearance_inside_pm11_tolerance_px": int(11 - abs(pred_nominal["turns"][12][3] - 41)),
            },
            "detector_ablations_with_same_physical_model": {
                "balanced_polarity_lobes": {
                    "predicted_turn": pred_nominal["turns"][12],
                    "error_px": int(pred_nominal["turns"][12][3] - 41),
                },
                "raw_event_centroid": {
                    "predicted_turn": pred_cent[12],
                    "error_px": int(pred_cent[12][3] - 41),
                },
                "active_pixel_median": {
                    "predicted_turn": pred_med[12],
                    "error_px": int(pred_med[12][3] - 41),
                },
            },
            "leave_one_frame_out_jackknife_16_subsets": {
                "mean_x_px": round(float(jackknife_cols.mean()), 3),
                "std_x_px": round(float(jackknife_cols.std()), 3),
                "min_x_px": round(float(jackknife_cols.min()), 3),
                "max_x_px": round(float(jackknife_cols.max()), 3),
                "all_16_within_pm11_tolerance": bool(np.all(np.abs(np.floor(jackknife_cols + 0.5) - 41) <= 11)),
            },
            "bootstrap_perturbation_refit_200_trials_sigma_1_28px_per_axis": {
                "mean_x_px": round(float(boot_cols_continuous.mean()), 3),
                "std_x_px": round(float(boot_cols_continuous.std()), 3),
                "ci95_x_px": [
                    round(float(np.percentile(boot_cols_continuous, 2.5)), 3),
                    round(float(np.percentile(boot_cols_continuous, 97.5)), 3),
                ],
                "min_rounded_x_px": int(boot_cols_rounded.min()),
                "max_rounded_x_px": int(boot_cols_rounded.max()),
                "pass_rate_within_pm11_tolerance": round(
                    float(np.mean(np.abs(boot_cols_rounded - 41) <= 11)), 4
                ),
                "fitted_side_bank_transfer_mean_std": [
                    round(float(boot_transfers.mean()), 4),
                    round(float(boot_transfers.std()), 4),
                ],
            },
            "why_isotropic_specular_bank_heuristics_miss_a13": {
                "explanation": (
                    "On a 25-tick double collision (left cushion at t=5..6 followed by lower end at t=12), "
                    "oblique side-rail friction and induced puck spin attenuate lateral rebound velocity relative "
                    "to idealized mirror reflection (fitted population lateral transfer = 0.508 vs isotropic "
                    "restitution 0.74-1.00). Fixing a higher uncalibrated restitution folds the negative approach "
                    "overshoot too far right or forces an asymmetric virtual-wall offset, shifting the combined "
                    "estimate systematically outside or onto the edge of [30, 52]."
                ),
                "bank_transfer_sensitivity_at_fixed_perspective": [
                    specular_bank_prediction(a_obs, b_obs, theta_hat, tr, float(theta_hat[4]))
                    for tr in (0.35, 0.508, 0.65, 0.74, 0.85, 1.00)
                ],
                "blind_astra_high_run": {
                    "predicted_turn": [10, 25, 12, 29],
                    "error_vs_gt_41_px": -12,
                    "margin_outside_pm11_tolerance_px": -1,
                },
            },
        },
        "uncut_blackout_tick_by_tick_table": blackout_trajectory,
        "timesurface_figure": {
            "file": args.out_png.name,
            "dimensions_wh": [int(fig_rgb.shape[1]), int(fig_rgb.shape[0])],
            "bytes": args.out_png.stat().st_size,
            "sha256": hashlib.sha256(args.out_png.read_bytes()).hexdigest(),
        },
    }

    args.out_json.write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_png} ({args.out_png.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
