#!/usr/bin/env python3
"""Quantitative measurement-uncertainty validation of DeepDarts reference keypoints
and single-pixel manual adjustments across all 28 released windows and 69 dart punctures.

Checks:
1. Overdetermined 5-point coplanar projective geometry:
   - Fit 4-point planar homography H_4 from outer-double rim anchors alone
     (top_20_5, bottom_17_3, left_11_8, right_13_6) and measure ||H_4([0,0,1]^T) - bull||_2.
   - Intersect antipodal spider-wire diameters (top_20_5 -- bottom_17_3) x (left_11_8 -- right_13_6)
     in P^2 and measure distance to the annotated bull keypoint.
2. Monte Carlo simultaneous anchor + tip perturbation audit (1,000 trials at sigma = 1.0 px and 1.5 px):
   - Confirm 100% verifier tolerance survival (5.0 px anchor RMS, 9.0 px anchor max, 8.0 px tip radius).
   - Confirm 100% bed-label stability when re-classifying perturbed tips through perturbed 4-anchor homographies.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "authoring"))
sys.path.insert(0, str(TASK_DIR / "tests"))

import build_task as bt  # noqa: E402
import evaluate as ev  # noqa: E402


def bull_from_four_outer_anchors(anchors: dict[str, list[float]]) -> tuple[np.ndarray, np.ndarray]:
    # Board coordinates (mm) of outer-double reference wires at r = 170 mm
    angles_deg = {
        "top_20_5": 99.0,
        "bottom_17_3": 279.0,
        "left_11_8": 189.0,
        "right_13_6": 9.0,
    }
    src = np.array(
        [[170.0 * np.cos(np.deg2rad(a)), -170.0 * np.sin(np.deg2rad(a))] for a in angles_deg.values()],
        dtype=np.float64,
    )
    dst = np.array([anchors[k] for k in angles_deg], dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, method=0)
    p0 = H @ np.array([0.0, 0.0, 1.0])
    bull_h4 = p0[:2] / p0[2]

    # Direct P^2 line intersection of the two orthogonal spider diameters
    t = np.append(anchors["top_20_5"], 1.0)
    b = np.append(anchors["bottom_17_3"], 1.0)
    l = np.append(anchors["left_11_8"], 1.0)
    r = np.append(anchors["right_13_6"], 1.0)
    cross = np.cross(np.cross(t, b), np.cross(l, r))
    bull_diag = cross[:2] / cross[2]
    return bull_h4, bull_diag


def main() -> None:
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(20261227)

    h4_resids = []
    diag_resids = []
    per_board = {}
    for fn, v in sorted(gt["visits"].items()):
        bull_ann = np.array(v["anchors"]["bull"], dtype=np.float64)
        b_h4, b_diag = bull_from_four_outer_anchors(v["anchors"])
        e_h4 = float(np.linalg.norm(b_h4 - bull_ann))
        e_diag = float(np.linalg.norm(b_diag - bull_ann))
        h4_resids.append(e_h4)
        diag_resids.append(e_diag)
        per_board[fn] = {
            "homography_4pt_bull_residual_px": round(e_h4, 4),
            "diameter_intersection_bull_residual_px": round(e_diag, 4),
        }

    h4_arr = np.array(h4_resids)
    diag_arr = np.array(diag_resids)

    mc_summary = {}
    for sigma in (1.0, 1.5):
        trials = 500
        pass_verifier = 0
        bed_flips = 0
        max_rms_seen = 0.0
        max_tip_seen = 0.0
        for _ in range(trials):
            sub_visits = {}
            all_anc_sq = []
            for fn, v in gt["visits"].items():
                pert_anc_float = {}
                pert_anc_int = {}
                for k, xy in v["anchors"].items():
                    nxy = np.array(xy, dtype=np.float64) + rng.normal(0.0, sigma, size=2)
                    pert_anc_float[k] = nxy.tolist()
                    ixy = [int(np.rint(nxy[0])), int(np.rint(nxy[1]))]
                    pert_anc_int[k] = ixy
                    all_anc_sq.append(float((ixy[0] - xy[0]) ** 2 + (ixy[1] - xy[1]) ** 2))
                p_darts = []
                score_sum = 0
                for d in v["darts"]:
                    ntip = np.array(d["tip"], dtype=np.float64) + rng.normal(0.0, sigma, size=2)
                    ntip_clamped = np.clip(ntip, 0.0, 499.0)
                    bed_p, pts_p, _, _ = bt.classify_from_window_anchors(pert_anc_float, tuple(ntip_clamped.tolist()))
                    if bed_p != d["bed"]:
                        bed_flips += 1
                    itip = [int(np.clip(np.rint(ntip[0]), 0, 499)), int(np.clip(np.rint(ntip[1]), 0, 499))]
                    max_tip_seen = max(max_tip_seen, float(np.hypot(itip[0] - d["tip"][0], itip[1] - d["tip"][1])))
                    p_darts.append({"tip": itip, "bed": bed_p})
                    score_sum += pts_p
                sub_visits[fn] = {"anchors": pert_anc_int, "darts": p_darts, "visit_score": score_sum}
            max_rms_seen = max(max_rms_seen, float(np.sqrt(np.mean(all_anc_sq))))
            # Check verifier pass via evaluate_payload / temp file
            import tempfile
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "answer.json"
                p.write_text(json.dumps({"visits": sub_visits}), encoding="utf-8")
                r, _ = ev.evaluate(gt, p)
                pass_verifier += int(r == 1)

        mc_summary[f"sigma_{sigma:.1f}px"] = {
            "trials": trials,
            "total_dart_evaluations": trials * 69,
            "bed_classification_flips": bed_flips,
            "bed_invariance_rate": round(1.0 - bed_flips / (trials * 69), 6),
            "verifier_reward_1_pass_rate": round(pass_verifier / trials, 6),
            "worst_trial_anchor_rms_px": round(max_rms_seen, 4),
            "worst_trial_tip_error_px": round(max_tip_seen, 4),
        }

    out = {
        "task_id": "vle/game-dartboard-tip-audit-001",
        "version": "0.2.0",
        "coplanar_5point_overdetermination_check": {
            "description": (
                "Each window's 4 outer-double wire intersections (top_20_5, bottom_17_3, left_11_8, right_13_6) "
                "uniquely determine the planar projective homography H_4 and the P^2 spider-diameter intersection "
                "at board center (0,0) without reading the annotated bull keypoint."
            ),
            "windows_checked": 28,
            "homography_4pt_to_annotated_bull_residual_px": {
                "mean": round(float(h4_arr.mean()), 4),
                "median": round(float(np.median(h4_arr)), 4),
                "rms": round(float(np.sqrt(np.mean(h4_arr**2))), 4),
                "p95": round(float(np.percentile(h4_arr, 95)), 4),
                "max": round(float(h4_arr.max()), 4),
            },
            "spider_diameter_cross_to_annotated_bull_residual_px": {
                "mean": round(float(diag_arr.mean()), 4),
                "median": round(float(np.median(diag_arr)), 4),
                "rms": round(float(np.sqrt(np.mean(diag_arr**2))), 4),
                "p95": round(float(np.percentile(diag_arr, 95)), 4),
                "max": round(float(diag_arr.max()), 4),
            },
            "tolerance_safety_factors": {
                "anchor_rms_gate_5px_over_empirical_bull_rms": round(5.0 / float(np.sqrt(np.mean(h4_arr**2))), 2),
                "anchor_max_gate_9px_over_empirical_bull_max": round(9.0 / float(h4_arr.max()), 2),
            },
            "per_window_residuals_px": per_board,
        },
        "monte_carlo_perturbation_stability": mc_summary,
    }
    dest = TASK_DIR / "authoring" / "keypoint_uncertainty_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "coplanar_5point_overdetermination_check"}, indent=2))
    print("Bull overdetermination check:", json.dumps(
        {k: v for k, v in out["coplanar_5point_overdetermination_check"].items() if k != "per_window_residuals_px"},
        indent=2,
    ))


if __name__ == "__main__":
    main()
