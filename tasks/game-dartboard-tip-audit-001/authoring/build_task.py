#!/usr/bin/env python3
"""Deterministic builder for vle/game-dartboard-tip-audit-001 (v0.2.0)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
BOARDS_DIR = TASK_DIR / "environment" / "assets" / "boards"
GT_PATH = TASK_DIR / "tests" / "gt.json"
ORACLE_PATH = TASK_DIR / "solution" / "oracle_answer.json"
MANIFEST_PATH = TASK_DIR / "authoring" / "source_manifest.json"

WINDOW_SIZE = 500
ANCHOR_KEYS = ("bull", "top_20_5", "bottom_17_3", "left_11_8", "right_13_6")

PINNED_RECORDS_PATH = Path(
    os.environ.get(
        "DEEPDARTS_SELECTED_JSON",
        str(TASK_DIR.parents[1] / "scratch" / "curate_darts" / "selected_28_v3_strict.json"),
    )
)
RAW_DL_DIR = Path(
    os.environ.get("DEEPDARTS_RAW_DIR", str(TASK_DIR.parents[1] / "scratch" / "curate_darts" / "dl"))
)

# Radial spider wires sit at 9 + 18*k degrees (k = 0..19) when outer-double anchors are placed at:
#   top_20_5    (20|5 wire)  = 99 deg
#   bottom_17_3 (17|3 wire)  = 279 deg
#   left_11_8   (11|8 wire)  = 189 deg
#   right_13_6  (13|6 wire)  = 9 deg
# Hence shifting by -9 deg maps wedge k in [9+18k, 27+18k) to [18k, 18(k+1)):
BOARD_DICT = {
    0: "13", 1: "4", 2: "18", 3: "1", 4: "20", 5: "5", 6: "12", 7: "9", 8: "14", 9: "11",
    10: "8", 11: "16", 12: "7", 13: "19", 14: "3", 15: "17", 16: "2", 17: "15", 18: "10", 19: "6",
}
CLOCKWISE_FROM_20_5_WIRE = (
    "20", "1", "18", "4", "13", "6", "10", "15", "2", "17",
    "3", "19", "7", "16", "8", "11", "14", "9", "12", "5",
)
R_DOUBLE, R_TREBLE, R_OB, R_IB, W_DT = 170.0, 107.4, 15.9, 6.35, 10.0
RING_RADII_MM = (R_IB, R_OB, R_TREBLE - W_DT, R_TREBLE, R_DOUBLE - W_DT, R_DOUBLE)
CANON_WIRE_ANGLES_RAD = np.deg2rad([99.0, 279.0, 189.0, 9.0])
CANON_OUTER_ANCHORS_MM = np.c_[
    R_DOUBLE * np.cos(CANON_WIRE_ANGLES_RAD),
    R_DOUBLE * np.sin(CANON_WIRE_ANGLES_RAD),
].astype(np.float64)


def classify_from_window_anchors(
    anchors_px: dict[str, list[float]],
    tip_px: tuple[float, float],
) -> tuple[str, int, float, float]:
    """Derive exact BDO bed, score, radius (mm), and true wire clearance (mm) solely from saved window anchors & tip."""
    dst = np.array(
        [
            anchors_px["top_20_5"],
            anchors_px["bottom_17_3"],
            anchors_px["left_11_8"],
            anchors_px["right_13_6"],
        ],
        dtype=np.float64,
    )
    H, _ = cv2.findHomography(CANON_OUTER_ANCHORS_MM, dst, method=0)
    H_inv = np.linalg.inv(H)
    ph = H_inv @ np.array([tip_px[0], tip_px[1], 1.0], dtype=np.float64)
    bx, by = float(ph[0] / ph[2]), float(ph[1] / ph[2])

    r_mm = math.hypot(bx, by)
    theta = math.degrees(math.atan2(by, bx)) % 360.0

    # Convention A: subtract 9 deg so radial wires lie at multiples of 18 deg
    shifted = (theta - 9.0) % 360.0
    sec_idx = int(shifted // 18.0) % 20
    ang_in_wedge = shifted - sec_idx * 18.0
    num_a = BOARD_DICT[sec_idx]

    # Convention B: top_20_5 (99 deg) as angular zero proceeding clockwise
    cw_from_20_5 = (99.0 - theta) % 360.0
    num_b = CLOCKWISE_FROM_20_5_WIRE[int(cw_from_20_5 // 18.0) % 20]
    if num_a != num_b:
        raise RuntimeError(f"Internal sector convention mismatch at theta={theta}: {num_a} vs {num_b}")

    ring_clear = min(abs(r_mm - rm) for rm in RING_RADII_MM)
    if r_mm <= R_OB or r_mm > R_DOUBLE:
        wire_mm = ring_clear
    else:
        rad_clear = r_mm * math.sin(math.radians(min(ang_in_wedge, 18.0 - ang_in_wedge)))
        wire_mm = min(ring_clear, rad_clear)

    if r_mm > R_DOUBLE:
        bed, pts = "OUT", 0
    elif r_mm <= R_IB:
        bed, pts = "DB", 50
    elif r_mm <= R_OB:
        bed, pts = "OB", 25
    elif R_DOUBLE - W_DT < r_mm <= R_DOUBLE:
        bed, pts = f"D{num_a}", 2 * int(num_a)
    elif R_TREBLE - W_DT < r_mm <= R_TREBLE:
        bed, pts = f"T{num_a}", 3 * int(num_a)
    else:
        bed, pts = f"S{num_a}", int(num_a)
    return bed, pts, round(r_mm, 3), round(wire_mm, 3)


def encode_clean_rgb_png(rgb: np.ndarray) -> bytes:
    """Write a deterministic, ancillary-chunk-free RGB PNG (IHDR + IDAT + IEND only)."""
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
    h, w, _ = rgb.shape

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(h))
    idat = zlib.compress(raw_rows, level=9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def apply_d4_image(rgb: np.ndarray, g: int) -> np.ndarray:
    out = np.rot90(rgb, k=g % 4)
    if g >= 4:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def apply_d4_point(x: float, y: float, g: int, n: int = WINDOW_SIZE) -> tuple[float, float]:
    px, py = float(x), float(y)
    for _ in range(g % 4):
        px, py = py, (n - 1.0) - px
    if g >= 4:
        px = (n - 1.0) - px
    return px, py


def build_from_manifest(manifest_items: list[dict[str, Any]]) -> None:
    BOARDS_DIR.mkdir(parents=True, exist_ok=True)
    GT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ORACLE_PATH.parent.mkdir(parents=True, exist_ok=True)

    gt_visits: dict[str, Any] = {}
    oracle_visits: dict[str, Any] = {}

    for item in manifest_items:
        fname = item["filename"]
        raw_path = RAW_DL_DIR / f"{item['source_folder']}__{item['source_image']}"
        bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape != (800, 800, 3):
            raise RuntimeError(f"Missing or malformed raw image: {raw_path}")
        rgb = bgr[:, :, ::-1]
        x0, y0 = int(item["crop_x0"]), int(item["crop_y0"])
        g = int(item["d4_group"])
        crop = rgb[y0 : y0 + WINDOW_SIZE, x0 : x0 + WINDOW_SIZE]
        transformed = apply_d4_image(crop, g)

        png_bytes = encode_clean_rgb_png(transformed)
        out_png = BOARDS_DIR / fname
        out_png.write_bytes(png_bytes)
        item["asset_sha256"] = hashlib.sha256(png_bytes).hexdigest()
        item["asset_bytes"] = len(png_bytes)

        # Recompute projective bullseye directly as intersection of C0-C1 and C2-C3 diameters
        cal = np.array(item["raw_cal_px"], dtype=np.float64)
        bh = np.cross(np.cross([*cal[0], 1.0], [*cal[1], 1.0]), np.cross([*cal[2], 1.0], [*cal[3], 1.0]))
        bull_exact = [round(float(bh[0] / bh[2]), 3), round(float(bh[1] / bh[2]), 3)]
        item["raw_bull_px"] = bull_exact

        raw_anchors = {
            "bull": bull_exact,
            "top_20_5": item["raw_cal_px"][0],
            "bottom_17_3": item["raw_cal_px"][1],
            "left_11_8": item["raw_cal_px"][2],
            "right_13_6": item["raw_cal_px"][3],
        }
        gt_anchors: dict[str, list[float]] = {}
        ora_anchors: dict[str, list[int]] = {}
        for akey in ANCHOR_KEYS:
            ax, ay = raw_anchors[akey]
            tx, ty = apply_d4_point(ax - x0, ay - y0, g, WINDOW_SIZE)
            rx, ry = round(tx, 3), round(ty, 3)
            gt_anchors[akey] = [rx, ry]
            ora_anchors[akey] = [int(round(rx)), int(round(ry))]

        gt_darts: list[dict[str, Any]] = []
        ora_darts: list[dict[str, Any]] = []
        refreshed_raw_darts: list[dict[str, Any]] = []
        for d in item["raw_darts"]:
            dx, dy = d["tip"]
            tx, ty = apply_d4_point(dx - x0, dy - y0, g, WINDOW_SIZE)
            rx, ry = round(tx, 3), round(ty, 3)
            assert 0 <= int(round(rx)) <= WINDOW_SIZE - 1 and 0 <= int(round(ry)) <= WINDOW_SIZE - 1
            # Recompute bed, points, and wire_mm directly from the saved window's reference anchors!
            bed, pts, dist_mm, wire_mm = classify_from_window_anchors(gt_anchors, (rx, ry))
            min_req = 2.2 if bed == "DB" else 3.15
            if wire_mm < min_req:
                raise RuntimeError(f"{fname} dart {d} failed strict wire clearance: {wire_mm} mm < {min_req} mm")
            gt_darts.append({"tip": [rx, ry], "bed": bed, "points": pts})
            ora_darts.append({"tip": [int(round(rx)), int(round(ry))], "bed": bed})
            refreshed_raw_darts.append({
                "tip": [round(float(dx), 3), round(float(dy), 3)],
                "bed": bed,
                "points": pts,
                "dist_mm": dist_mm,
                "wire_mm": wire_mm,
            })

        item["raw_darts"] = refreshed_raw_darts
        vscore = sum(int(d["points"]) for d in gt_darts)
        gt_visits[fname] = {
            "anchors": gt_anchors,
            "darts": gt_darts,
            "visit_score": vscore,
        }
        oracle_visits[fname] = {
            "anchors": ora_anchors,
            "darts": ora_darts,
            "visit_score": vscore,
        }

    GT_PATH.write_text(json.dumps({"visits": gt_visits}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ORACLE_PATH.write_text(json.dumps({"visits": oracle_visits}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    MANIFEST_PATH.write_text(json.dumps({"items": manifest_items}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_manifest_from_selected() -> list[dict[str, Any]]:
    selected = json.loads(PINNED_RECORDS_PATH.read_text(encoding="utf-8"))
    assert len(selected) == 28
    assert len({r["folder"] for r in selected}) == 28, "Must have 28 distinct capture sessions"

    items: list[dict[str, Any]] = []
    for r in selected:
        raw_file = RAW_DL_DIR / f"{r['folder']}__{r['name']}"
        g = int(r["keep_d4"])
        items.append({
            "filename": r["keep_filename"],
            "source_folder": r["folder"],
            "source_image": r["name"],
            "source_row_index": int(r["idx"]),
            "source_sha256": hashlib.sha256(raw_file.read_bytes()).hexdigest(),
            "crop_x0": int(r["win"]["x0"]),
            "crop_y0": int(r["win"]["y0"]),
            "window_size": WINDOW_SIZE,
            "d4_group": g,
            "mirrored": bool(g >= 4),
            "raw_bull_px": r["bull_px"],
            "raw_cal_px": r["cal_px"],
            "raw_darts": r["darts"],
        })
    items.sort(key=lambda x: x["filename"])
    return items


def main() -> None:
    if os.environ.get("REINIT_MANIFEST") == "1" or not MANIFEST_PATH.is_file():
        manifest_items = create_manifest_from_selected()
    else:
        manifest_items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["items"]
    build_from_manifest(manifest_items)
    total_bytes = sum((BOARDS_DIR / f"{i:02d}.png").stat().st_size for i in range(1, 29))
    print(f"Built 28 lossless PNG windows ({total_bytes} bytes = {total_bytes / (1024*1024):.2f} MiB)")


if __name__ == "__main__":
    main()
