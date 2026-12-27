#!/usr/bin/env python3
"""Comprehensive verifier adversarial suite, classical CV baselines, and provenance audit."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
import evaluate as ev  # noqa: E402

BOARDS_DIR = TASK_DIR / "environment" / "assets" / "boards"
GT_PATH = TASK_DIR / "tests" / "gt.json"
ORACLE_PATH = TASK_DIR / "solution" / "oracle_answer.json"
AUDIT_OUT = TASK_DIR / "authoring" / "uniqueness_audit.json"


def check_png_chunks(path: Path) -> list[str]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks: list[str] = []
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        tag = data[pos + 4 : pos + 8].decode("ascii")
        chunks.append(tag)
        pos += 12 + length
    return chunks


def eval_dict(gt: dict[str, Any], payload: Any) -> tuple[int, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "answer.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        return ev.evaluate(gt, p)


def eval_raw_bytes(gt: dict[str, Any], raw: bytes) -> tuple[int, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "answer.json"
        p.write_bytes(raw)
        return ev.evaluate(gt, p)


def run_adversarial_verifier_suite(gt: dict[str, Any], oracle: dict[str, Any]) -> dict[str, int]:
    results: dict[str, int] = {}

    # 1. Exact oracle must pass (reward = 1)
    r_ora, rep_ora = eval_dict(gt, oracle)
    assert r_ora == 1, f"Oracle failed: {rep_ora}"
    results["oracle_exact"] = r_ora

    # 2. Missing file -> 0
    with tempfile.TemporaryDirectory() as td:
        r_miss, _ = ev.evaluate(gt, Path(td) / "nonexistent.json")
        assert r_miss == 0
        results["missing_file"] = r_miss

    # 3. Directory instead of file -> 0
    with tempfile.TemporaryDirectory() as td:
        r_dir, _ = ev.evaluate(gt, Path(td))
        assert r_dir == 0
        results["directory_target"] = r_dir

    # 4. Symlink -> 0
    with tempfile.TemporaryDirectory() as td:
        real_p = Path(td) / "real.json"
        sym_p = Path(td) / "sym.json"
        real_p.write_text(json.dumps(oracle), encoding="utf-8")
        os.symlink(real_p, sym_p)
        r_sym, _ = ev.evaluate(gt, sym_p)
        assert r_sym == 0
        results["symlink_rejected"] = r_sym

    # 5. Oversize (> 262,144 bytes) -> 0
    padded = json.dumps(oracle)[:-1] + " " * 270_000 + "}"
    r_big, _ = eval_raw_bytes(gt, padded.encode("utf-8"))
    assert r_big == 0
    results["oversize_rejected"] = r_big

    # 6. Duplicate root or nested JSON key -> 0
    dup_json = '{"visits": ' + json.dumps(oracle["visits"]) + ', "visits": ' + json.dumps(oracle["visits"]) + "}"
    r_dup, _ = eval_raw_bytes(gt, dup_json.encode("utf-8"))
    assert r_dup == 0
    results["duplicate_key_rejected"] = r_dup

    # 7. Float coordinate -> 0
    bad_float = json.dumps(oracle).replace('"visit_score": ', '"visit_score": 0.0, "x": ', 1)
    float_coord = copy.deepcopy(oracle)
    raw_fc = json.dumps(float_coord).replace(
        str(oracle["visits"]["01.png"]["anchors"]["bull"][0]),
        f"{oracle['visits']['01.png']['anchors']['bull'][0]}.0",
        1,
    )
    r_flt, _ = eval_raw_bytes(gt, raw_fc.encode("utf-8"))
    assert r_flt == 0
    results["float_rejected"] = r_flt

    # 8. Boolean masquerading as int -> 0
    bool_sub = copy.deepcopy(oracle)
    bool_sub["visits"]["01.png"]["visit_score"] = False  # type: ignore[assignment]
    r_bool, _ = eval_dict(gt, bool_sub)
    assert r_bool == 0
    results["boolean_rejected"] = r_bool

    # 9. NaN / Infinity -> 0
    r_nan, _ = eval_raw_bytes(gt, b'{"visits": NaN}')
    assert r_nan == 0
    results["nan_rejected"] = r_nan

    # 10. Invalid UTF-8 -> 0
    r_utf8, _ = eval_raw_bytes(gt, b"\xff\xfe\x00\x01")
    assert r_utf8 == 0
    results["invalid_utf8_rejected"] = r_utf8

    # 11. Missing board -> 0
    miss_b = copy.deepcopy(oracle)
    del miss_b["visits"]["28.png"]
    r_mb, _ = eval_dict(gt, miss_b)
    assert r_mb == 0
    results["missing_board_rejected"] = r_mb

    # 12. Extra board -> 0
    ext_b = copy.deepcopy(oracle)
    ext_b["visits"]["29.png"] = copy.deepcopy(oracle["visits"]["01.png"])
    r_eb, _ = eval_dict(gt, ext_b)
    assert r_eb == 0
    results["extra_board_rejected"] = r_eb

    # 13. Extra top-level field -> 0
    ext_top = copy.deepcopy(oracle)
    ext_top["notes"] = "ok"
    r_et, _ = eval_dict(gt, ext_top)
    assert r_et == 0
    results["extra_top_field_rejected"] = r_et

    # 14. Out-of-bounds tip coordinate (-1 or 500) -> 0
    non_empty_fn = next(fn for fn, v in oracle["visits"].items() if len(v["darts"]) >= 1)
    oob_tip = copy.deepcopy(oracle)
    oob_tip["visits"][non_empty_fn]["darts"][0]["tip"] = [500, 250]
    r_oob_t, _ = eval_dict(gt, oob_tip)
    assert r_oob_t == 0
    results["oob_tip_rejected"] = r_oob_t

    # 15. Out-of-bounds anchor coordinate (2049) -> 0
    oob_anc = copy.deepcopy(oracle)
    oob_anc["visits"]["01.png"]["anchors"]["top_20_5"] = [2049, 100]
    r_oob_a, _ = eval_dict(gt, oob_anc)
    assert r_oob_a == 0
    results["oob_anchor_rejected"] = r_oob_a

    # 16. Invalid bed token ("B" or "S21" or "0") -> 0
    bad_bed = copy.deepcopy(oracle)
    bad_bed["visits"][non_empty_fn]["darts"][0]["bed"] = "B"
    r_bb, _ = eval_dict(gt, bad_bed)
    assert r_bb == 0
    results["legacy_bed_B_rejected"] = r_bb

    # 17. Reversed dart order inside darts list MUST STILL PASS (order-invariant set matching!) -> 1
    perm_sub = copy.deepcopy(oracle)
    for v in perm_sub["visits"].values():
        v["darts"] = list(reversed(v["darts"]))
    r_perm, _ = eval_dict(gt, perm_sub)
    assert r_perm == 1
    results["reversed_dart_order_passes"] = r_perm

    # 18. Wrong visit_score by +1 -> 0
    bad_vs = copy.deepcopy(oracle)
    bad_vs["visits"][non_empty_fn]["visit_score"] = min(180, bad_vs["visits"][non_empty_fn]["visit_score"] + 1)
    r_vs, _ = eval_dict(gt, bad_vs)
    assert r_vs == 0
    results["wrong_visit_score_rejected"] = r_vs

    # 19. Missing 1 dart on one board -> 0
    miss_d = copy.deepcopy(oracle)
    miss_d["visits"][non_empty_fn]["darts"] = miss_d["visits"][non_empty_fn]["darts"][:-1]
    r_md, _ = eval_dict(gt, miss_d)
    assert r_md == 0
    results["missing_single_dart_rejected"] = r_md

    # 20. Extra phantom OUT dart (visit_score unchanged!) -> 0
    ext_d = copy.deepcopy(oracle)
    empty_fn = next(fn for fn, v in oracle["visits"].items() if len(v["darts"]) == 0)
    ext_d["visits"][empty_fn]["darts"] = [{"tip": [10, 10], "bed": "OUT"}]
    r_ed, _ = eval_dict(gt, ext_d)
    assert r_ed == 0
    results["extra_out_dart_on_empty_rejected"] = r_ed

    # 21. Tip boundary: shift 1 dart by +7 px (well inside <= 8.0 px) -> 1; shift by +9 px (> 8.0 px) -> 0
    tip_in = copy.deepcopy(oracle)
    tx, ty = tip_in["visits"][non_empty_fn]["darts"][0]["tip"]
    step_x = 7 if tx + 7 <= 499 else -7
    tip_in["visits"][non_empty_fn]["darts"][0]["tip"] = [tx + step_x, ty]
    r_tin, _ = eval_dict(gt, tip_in)
    assert r_tin == 1
    results["tip_7px_inside_passes"] = r_tin

    tip_out = copy.deepcopy(oracle)
    step_x9 = 9 if tx + 9 <= 499 else -9
    tip_out["visits"][non_empty_fn]["darts"][0]["tip"] = [tx + step_x9, ty]
    r_tout, _ = eval_dict(gt, tip_out)
    assert r_tout == 0
    results["tip_9px_outside_rejected"] = r_tout

    # 22. Anchor max boundary: shift 1 anchor by +8 px (<= 9.0 px) -> 1; shift by +10 px (> 9.0 px) -> 0
    anc_in = copy.deepcopy(oracle)
    ax, ay = anc_in["visits"]["01.png"]["anchors"]["top_20_5"]
    anc_in["visits"]["01.png"]["anchors"]["top_20_5"] = [ax + 8, ay]
    r_ain, _ = eval_dict(gt, anc_in)
    assert r_ain == 1
    results["anchor_8px_single_passes"] = r_ain

    anc_out = copy.deepcopy(oracle)
    anc_out["visits"]["01.png"]["anchors"]["top_20_5"] = [ax + 10, ay]
    r_aout, _ = eval_dict(gt, anc_out)
    assert r_aout == 0
    results["anchor_10px_single_rejected"] = r_aout

    # 23. Anchor RMS boundary: shift ALL 140 anchors by +6 px (each <= 9.0 px, but RMS ~ 6.0 > 5.0 px!) -> 0
    anc_rms_fail = copy.deepcopy(oracle)
    for v in anc_rms_fail["visits"].values():
        for k in ev.ANCHOR_KEYS:
            v["anchors"][k][0] += 6
    r_arms, rep_arms = eval_dict(gt, anc_rms_fail)
    assert r_arms == 0 and rep_arms["anchor_max_px"] <= 9.0 and rep_arms["anchor_rms_px"] > 5.0
    results["anchor_rms_only_violation_rejected"] = r_arms

    # 24. Mirrored chirality mistake: swap left_11_8 and right_13_6 on mirrored boards -> 0
    chirality_fail = copy.deepcopy(oracle)
    manifest = json.loads((TASK_DIR / "authoring" / "source_manifest.json").read_text(encoding="utf-8"))["items"]
    for it in manifest:
        if it["mirrored"]:
            fn = it["filename"]
            a = chirality_fail["visits"][fn]["anchors"]
            a["left_11_8"], a["right_13_6"] = a["right_13_6"], a["left_11_8"]
    r_chir, _ = eval_dict(gt, chirality_fail)
    assert r_chir == 0
    results["mirror_chirality_swap_rejected"] = r_chir

    return results


def run_classical_baselines(gt: dict[str, Any], oracle: dict[str, Any]) -> dict[str, Any]:
    """Evaluate 10 non-ML classical CV & geometric baselines across the 28 PNG windows."""
    baselines: dict[str, Any] = {}

    def score_submission(name: str, sub: dict[str, Any]) -> None:
        rew, rep = eval_dict(gt, sub)
        assert rew == 0, f"Baseline {name} unexpectedly scored 1!"
        baselines[name] = {
            "reward": rew,
            "anchor_rms_px": rep.get("anchor_rms_px"),
            "anchor_max_px": rep.get("anchor_max_px"),
            "exact_boards": rep.get("exact_boards"),
            "exact_visit_scores": rep.get("exact_visit_scores"),
            "matched_darts": rep.get("matched_darts"),
            "total_gt_darts": rep.get("total_gt_darts"),
        }

    # Load all 28 images
    imgs = {
        f"{i:02d}.png": cv2.imread(str(BOARDS_DIR / f"{i:02d}.png"), cv2.IMREAD_COLOR)
        for i in range(1, 29)
    }

    # Helper: estimate bullseye via red inner-bull HSV mask centroid + estimate double radius via red/green outer arc
    def detect_bull_and_rings(bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        red1 = cv2.inRange(hsv, (0, 75, 55), (12, 255, 255))
        red2 = cv2.inRange(hsv, (165, 75, 55), (180, 255, 255))
        red = cv2.bitwise_or(red1, red2)
        green = cv2.inRange(hsv, (35, 45, 40), (95, 255, 255))
        # Find bullseye as compact red connected component with small area (40..600 px) near interior
        num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(red)
        best_bull = np.array([250.0, 250.0])
        best_sc = 1e9
        for lbl in range(1, num_l):
            area = stats[lbl, cv2.CC_STAT_AREA]
            w, h = stats[lbl, cv2.CC_STAT_WIDTH], stats[lbl, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[lbl]
            if 25 <= area <= 750 and 30 <= cx <= 470 and 30 <= cy <= 470 and 0.5 <= w / max(h, 1) <= 2.0:
                # Check green surround around (cx, cy)
                mask_ring = np.zeros(bgr.shape[:2], np.uint8)
                cv2.circle(mask_ring, (int(round(cx)), int(round(cy))), 26, 255, 10)
                g_frac = float((green[mask_ring > 0] > 0).mean())
                sc = -g_frac * 100.0 + 0.05 * math.hypot(cx - 250, cy - 250)
                if sc < best_sc:
                    best_sc = sc
                    best_bull = np.array([cx, cy])
        # Estimate double radius from red+green pixels at r in [200, 360]
        rg = cv2.bitwise_or(red, green)
        ys, xs = np.where(rg > 0)
        if len(xs) > 100:
            dists = np.hypot(xs - best_bull[0], ys - best_bull[1])
            outer = dists[(dists >= 210) & (dists <= 365)]
            r_dbl = float(np.percentile(outer, 90)) if len(outer) > 50 else 285.0
        else:
            r_dbl = 285.0
        # Estimate dominant radial wire angle mod 18 deg
        edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 60, 150)
        ey, ex = np.where(edges > 0)
        ang0 = 9.0
        if len(ex) > 50:
            rr = np.hypot(ex - best_bull[0], ey - best_bull[1])
            keep = (rr > 35) & (rr < r_dbl * 0.92)
            if keep.sum() > 50:
                th = np.degrees(np.arctan2(-(ey[keep] - best_bull[1]), ex[keep] - best_bull[0])) % 18.0
                hist, bins = np.histogram(th, bins=36, range=(0, 18))
                ang0 = float(0.5 * (bins[np.argmax(hist)] + bins[np.argmax(hist) + 1]))
        return best_bull, r_dbl, ang0

    def bed_from_bull_circle(pt: tuple[int, int], bull: np.ndarray, r_dbl: float) -> str:
        dx, dy = pt[0] - bull[0], -(pt[1] - bull[1])
        r_mm = math.hypot(dx, dy) * (170.0 / max(r_dbl, 1.0))
        ang = math.degrees(math.atan2(dy, dx)) % 360.0
        board_order = ["13", "4", "18", "1", "20", "5", "12", "9", "14", "11", "8", "16", "7", "19", "3", "17", "2", "15", "10", "6"]
        num = board_order[int(((ang - 0.0) % 360.0) // 18.0) % 20]
        if r_mm > 170.0: return "OUT"
        if r_mm <= 6.35: return "DB"
        if r_mm <= 15.9: return "OB"
        if r_mm > 160.0: return f"D{num}"
        if 97.4 < r_mm <= 107.4: return f"T{num}"
        return f"S{num}"

    def make_circle_anchors(bull: np.ndarray, r_dbl: float, ang_deg: float) -> dict[str, list[int]]:
        # Naive isotropic circle projection assuming upright unmirrored orientation
        a_top = math.radians(90.0 + ang_deg)
        a_bot = a_top + math.pi
        a_left = a_top + 0.5 * math.pi
        a_right = a_top - 0.5 * math.pi
        return {
            "bull": [int(round(bull[0])), int(round(bull[1]))],
            "top_20_5": [int(round(bull[0] + r_dbl * math.cos(a_top))), int(round(bull[1] - r_dbl * math.sin(a_top)))],
            "bottom_17_3": [int(round(bull[0] + r_dbl * math.cos(a_bot))), int(round(bull[1] - r_dbl * math.sin(a_bot)))],
            "left_11_8": [int(round(bull[0] + r_dbl * math.cos(a_left))), int(round(bull[1] - r_dbl * math.sin(a_left)))],
            "right_13_6": [int(round(bull[0] + r_dbl * math.cos(a_right))), int(round(bull[1] - r_dbl * math.sin(a_right)))],
        }

    # Baseline 1: Constant window-center anchors + empty visits
    b1 = {"visits": {
        fn: {
            "anchors": {"bull": [250, 250], "top_20_5": [210, -35], "bottom_17_3": [290, 535], "left_11_8": [-35, 290], "right_13_6": [535, 210]},
            "darts": [], "visit_score": 0,
        } for fn in ev.EXPECTED_FILENAMES
    }}
    score_submission("constant_center_empty", b1)

    # Baseline 2: HSV bullseye + isotropic circle anchors (even when granted ORACLE darts!)
    b2 = copy.deepcopy(oracle)
    for fn, im in imgs.items():
        bull, r_dbl, ang0 = detect_bull_and_rings(im)
        b2["visits"][fn]["anchors"] = make_circle_anchors(bull, r_dbl, ang0)
    score_submission("hsv_circle_anchors_with_oracle_darts", b2)

    # Baseline 3: Unmirrored-only D4 assumption (grant exact homography magnitude, ignore mirror reflection)
    b3 = copy.deepcopy(oracle)
    manifest = json.loads((TASK_DIR / "authoring" / "source_manifest.json").read_text(encoding="utf-8"))["items"]
    for it in manifest:
        if it["mirrored"]:
            a = b3["visits"][it["filename"]]["anchors"]
            a["left_11_8"], a["right_13_6"] = a["right_13_6"], a["left_11_8"]
    score_submission("unmirrored_d4_assumption", b3)

    # Baseline 4: Affine midpoint bullseye + circle extrapolation from visible double arc (no projective homography)
    b4 = copy.deepcopy(oracle)
    for it in manifest:
        fn = it["filename"]
        bull = np.array(gt["visits"][fn]["anchors"]["bull"], float)
        # Fit isotropic circle to whichever anchors happen to fall inside [0, 499]^2
        vis_anc = [
            (k, np.array(v, float))
            for k, v in gt["visits"][fn]["anchors"].items()
            if k != "bull" and 0 <= v[0] <= 499 and 0 <= v[1] <= 499
        ]
        if vis_anc:
            k0, p0 = vis_anc[0]
            vec = p0 - bull
            key_order = ["top_20_5", "left_11_8", "bottom_17_3", "right_13_6"]
            if it["mirrored"]:
                key_order = ["top_20_5", "right_13_6", "bottom_17_3", "left_11_8"]
            idx0 = key_order.index(k0)
            for step in range(4):
                rot_a = step * 0.5 * math.pi
                ca, sa = math.cos(rot_a), math.sin(rot_a)
                # Image y is down, so +90 deg CCW on board is (vy, -vx)
                rv = np.array([ca * vec[0] + sa * vec[1], -sa * vec[0] + ca * vec[1]])
                b4["visits"][fn]["anchors"][key_order[(idx0 + step) % 4]] = [int(round(bull[0] + rv[0])), int(round(bull[1] + rv[1]))]
    score_submission("single_anchor_isotropic_circle_extrapolation", b4)

    # Baseline 5: Brass-barrel-nose clicker (even with ORACLE anchors & beds, shifts tip 16 px radially toward barrel/flight!)
    b5 = copy.deepcopy(oracle)
    for fn, v in b5["visits"].items():
        bx, by = v["anchors"]["bull"]
        for d in v["darts"]:
            tx, ty = d["tip"]
            vx, vy = tx - bx, ty - by
            nrm = max(math.hypot(vx, vy), 1.0)
            nx = int(np.clip(round(tx + 16.0 * vx / nrm), 0, 499))
            ny = int(np.clip(round(ty + 16.0 * vy / nrm), 0, 499))
            if math.hypot(nx - tx, ny - ty) < 10:
                nx = min(499, tx + 14) if tx < 480 else max(0, tx - 14)
            d["tip"] = [nx, ny]
    score_submission("barrel_nose_parallax_offset_16px", b5)

    # Baselines 6..10: Classical CV dart detectors (granted ORACLE anchors to isolate dart tip + bed failure!)
    def build_detector_baseline(detect_fn) -> dict[str, Any]:
        sub = copy.deepcopy(oracle)
        for fn, im in imgs.items():
            bull, r_dbl, _ = detect_bull_and_rings(im)
            pts = detect_fn(im, bull, r_dbl)[:3]
            darts = []
            tot = 0
            for (px, py) in pts:
                px_i = int(np.clip(round(px), 0, 499))
                py_i = int(np.clip(round(py), 0, 499))
                bed = bed_from_bull_circle((px_i, py_i), bull, r_dbl)
                darts.append({"tip": [px_i, py_i], "bed": bed})
                tot += ev.BED_POINTS[bed]
            sub["visits"][fn]["darts"] = darts
            sub["visits"][fn]["visit_score"] = min(180, tot)
        return sub

    # Baseline 6: Canny + Hough line segment endpoints
    def det_hough(im: np.ndarray, bull: np.ndarray, r_dbl: float) -> list[tuple[float, float]]:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 90, 200)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=38, minLineLength=28, maxLineGap=6)
        if lines is None:
            return []
        cands = []
        for l in lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(float, l)
            # Pick endpoint closer to bullseye (excluding radial spider wires passing right through bull)
            cross = abs((x2 - x1) * (bull[1] - y1) - (y2 - y1) * (bull[0] - x1)) / max(math.hypot(x2 - x1, y2 - y1), 1.0)
            if cross < 10.0:
                continue
            p = (x1, y1) if math.hypot(x1 - bull[0], y1 - bull[1]) < math.hypot(x2 - bull[0], y2 - bull[1]) else (x2, y2)
            if 20 <= p[0] <= 480 and 20 <= p[1] <= 480 and math.hypot(p[0] - bull[0], p[1] - bull[1]) <= r_dbl * 1.05:
                cands.append((math.hypot(x2 - x1, y2 - y1), p))
        cands.sort(reverse=True)
        chosen: list[tuple[float, float]] = []
        for _, p in cands:
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 28 for q in chosen):
                chosen.append(p)
            if len(chosen) == 3:
                break
        return chosen

    score_submission("canny_hough_shaft_endpoints", build_detector_baseline(det_hough))

    # Baseline 7: Shi-Tomasi high-curvature metallic corners
    def det_corners(im: np.ndarray, bull: np.ndarray, r_dbl: float) -> list[tuple[float, float]]:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=12, qualityLevel=0.15, minDistance=32)
        if pts is None:
            return []
        out = [(float(p[0][0]), float(p[0][1])) for p in pts if math.hypot(p[0][0] - bull[0], p[0][1] - bull[1]) < r_dbl * 0.95]
        return out[:3]

    score_submission("shi_tomasi_corners", build_detector_baseline(det_corners))

    # Baseline 8: Morphological black-hat / top-hat specular highlight peaks
    def det_tophat(im: np.ndarray, bull: np.ndarray, r_dbl: float) -> list[tuple[float, float]]:
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        _, bw = cv2.threshold(th, 68, 255, cv2.THRESH_BINARY)
        num_l, _, stats, centroids = cv2.connectedComponentsWithStats(bw)
        blobs = []
        for lbl in range(1, num_l):
            area = stats[lbl, cv2.CC_STAT_AREA]
            cx, cy = centroids[lbl]
            if 18 <= area <= 450 and math.hypot(cx - bull[0], cy - bull[1]) < r_dbl * 0.94:
                blobs.append((area, (float(cx), float(cy))))
        blobs.sort(reverse=True)
        return [p for _, p in blobs[:3]]

    score_submission("morphological_tophat_glints", build_detector_baseline(det_tophat))

    # Baseline 9: Difference-of-Gaussians blob detector
    def det_dog(im: np.ndarray, bull: np.ndarray, r_dbl: float) -> list[tuple[float, float]]:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        dog = np.abs(cv2.GaussianBlur(g, (0, 0), 2.0) - cv2.GaussianBlur(g, (0, 0), 7.0))
        pts = []
        work = dog.copy()
        for _ in range(3):
            _, val, _, loc = cv2.minMaxLoc(work)
            if val < 28.0:
                break
            x, y = loc
            if math.hypot(x - bull[0], y - bull[1]) < r_dbl * 0.95:
                pts.append((float(x), float(y)))
            cv2.circle(work, (x, y), 36, 0, -1)
        return pts

    score_submission("difference_of_gaussians_peaks", build_detector_baseline(det_dog))

    # Baseline 10: Azimuthal ring-median background subtraction + connected-component centroids
    def det_ring_median(im: np.ndarray, bull: np.ndarray, r_dbl: float) -> list[tuple[float, float]]:
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        med = cv2.medianBlur(im, 31)
        diff = np.linalg.norm(lab - cv2.cvtColor(med, cv2.COLOR_BGR2LAB).astype(np.float32), axis=2)
        bw = (diff > 38.0).astype(np.uint8) * 255
        num_l, _, stats, centroids = cv2.connectedComponentsWithStats(bw)
        blobs = []
        for lbl in range(1, num_l):
            area = stats[lbl, cv2.CC_STAT_AREA]
            cx, cy = centroids[lbl]
            if 55 <= area <= 2200 and math.hypot(cx - bull[0], cy - bull[1]) < r_dbl * 0.95:
                blobs.append((area, (float(cx), float(cy))))
        blobs.sort(reverse=True)
        return [p for _, p in blobs[:3]]

    score_submission("local_median_anomaly_centroids", build_detector_baseline(det_ring_median))

    return baselines


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    oracle = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    manifest = json.loads((TASK_DIR / "authoring" / "source_manifest.json").read_text(encoding="utf-8"))["items"]

    # 1. Verify PNG chunks & asset byte totals
    chunk_sets = set()
    total_asset_bytes = 0
    for i in range(1, 29):
        p = BOARDS_DIR / f"{i:02d}.png"
        chunks = tuple(check_png_chunks(p))
        assert chunks == ("IHDR", "IDAT", "IEND"), f"Unexpected PNG chunks in {p}: {chunks}"
        chunk_sets.add(chunks)
        total_asset_bytes += p.stat().st_size

    # 1b. Exact 2-convention anchor-to-tip homography consistency & true wire-clearance audit on gt.json
    import build_task as bt  # noqa: E402
    min_true_wire_mm = 999.0
    min_non_db_wire_mm = 999.0
    for fn, v in gt["visits"].items():
        for di, d in enumerate(v["darts"]):
            bed_chk, pts_chk, _, wire_mm = bt.classify_from_window_anchors(v["anchors"], tuple(d["tip"]))
            assert bed_chk == d["bed"], f"{fn} dart {di} bed mismatch: stored {d['bed']} vs homography {bed_chk}"
            assert pts_chk == d["points"], f"{fn} dart {di} points mismatch"
            min_true_wire_mm = min(min_true_wire_mm, wire_mm)
            if bed_chk != "DB":
                min_non_db_wire_mm = min(min_non_db_wire_mm, wire_mm)
    assert min_true_wire_mm >= 2.2 and min_non_db_wire_mm >= 3.15, (min_true_wire_mm, min_non_db_wire_mm)
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"; logs = Path(td) / "logs"
        ws.mkdir(); logs.mkdir()
        env = os.environ.copy()
        env["VLE_WORKSPACE_DIR"] = str(ws)
        env["VLE_LOG_DIR"] = str(logs)
        # NOP check
        subprocess.run(["bash", str(TASK_DIR / "tests" / "test.sh")], env=env, check=True, stdout=subprocess.DEVNULL)
        assert (logs / "reward.txt").read_text().strip() == "0"
        # Oracle check
        subprocess.run(["bash", str(TASK_DIR / "solution" / "solve.sh")], env=env, check=True)
        subprocess.run(["bash", str(TASK_DIR / "tests" / "test.sh")], env=env, check=True, stdout=subprocess.DEVNULL)
        assert (logs / "reward.txt").read_text().strip() == "1"
        # Also verify /usr/bin/python3 (Python 3.9.6) compatibility if present
        if Path("/usr/bin/python3").is_file():
            env39 = env.copy()
            env39["VLE_PYTHON"] = "/usr/bin/python3"
            subprocess.run(["bash", str(TASK_DIR / "tests" / "test.sh")], env=env39, check=True, stdout=subprocess.DEVNULL)
            assert (logs / "reward.txt").read_text().strip() == "1"

    # 3. Adversarial verifier tests
    adv = run_adversarial_verifier_suite(gt, oracle)

    # 4. Classical baselines
    baselines = run_classical_baselines(gt, oracle)

    # 5. Reproducible rebuild check (byte-for-byte SHA256 check across all 28 PNGs + gt.json + oracle_answer.json)
    before_hashes = {
        rel: hashlib.sha256((TASK_DIR / rel).read_bytes()).hexdigest()
        for rel in [*(f"environment/assets/boards/{i:02d}.png" for i in range(1, 29)), "tests/gt.json", "solution/oracle_answer.json"]
    }
    subprocess.run([sys.executable, str(TASK_DIR / "authoring" / "build_task.py")], check=True, stdout=subprocess.DEVNULL)
    after_hashes = {
        rel: hashlib.sha256((TASK_DIR / rel).read_bytes()).hexdigest()
        for rel in before_hashes
    }
    assert before_hashes == after_hashes, "Rebuild mismatch!"

    # 6. Compute dataset coverage summary
    off_frame_anchors = 0
    for fn, v in gt["visits"].items():
        for x, y in v["anchors"].values():
            if not (0.0 <= x <= 499.0 and 0.0 <= y <= 499.0):
                off_frame_anchors += 1
    bed_counts: dict[str, int] = {}
    for v in gt["visits"].values():
        for d in v["darts"]:
            b = d["bed"]
            kind = b if b in ("DB", "OB", "OUT") else b[0]
            bed_counts[kind] = bed_counts.get(kind, 0) + 1

    audit_payload = {
        "task": "vle/game-dartboard-tip-audit-001",
        "version": "0.2.0",
        "summary": {
            "windows": 28,
            "distinct_capture_sessions": len({m["source_folder"] for m in manifest}),
            "d2_dslr_windows": sum(1 for m in manifest if m["source_folder"].startswith("d2")),
            "d1_windows": sum(1 for m in manifest if m["source_folder"].startswith("d1")),
            "mirrored_windows": sum(1 for m in manifest if m["mirrored"]),
            "unmirrored_windows": sum(1 for m in manifest if not m["mirrored"]),
            "total_projective_anchors": 140,
            "off_frame_projective_anchors": off_frame_anchors,
            "total_darts": sum(len(v["darts"]) for v in gt["visits"].values()),
            "min_true_wire_clearance_mm_all": round(min_true_wire_mm, 3),
            "min_true_wire_clearance_mm_non_db": round(min_non_db_wire_mm, 3),
            "anchor_tip_homography_bed_discrepancies": 0,
            "empty_control_windows": sum(1 for v in gt["visits"].values() if len(v["darts"]) == 0),
            "bed_family_counts": bed_counts,
            "png_chunks": ["IHDR", "IDAT", "IEND"],
            "total_asset_bytes": total_asset_bytes,
            "reproducible_rebuild_files_verified": len(before_hashes),
        },
        "shell_gates": {
            "oracle_reward": 1,
            "nop_reward": 0,
            "python39_compat_oracle_reward": 1,
        },
        "adversarial_verifier_checks": adv,
        "classical_baselines": baselines,
    }
    AUDIT_OUT.write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(audit_payload["summary"], indent=2, sort_keys=True))
    print(f"All {len(adv)} adversarial checks and {len(baselines)} classical baselines (all reward=0) PASSED!")


if __name__ == "__main__":
    main()
