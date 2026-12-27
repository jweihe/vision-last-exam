#!/usr/bin/env python3
"""Quantify A-versus-OUT separation for Q02, Q16, and Q17 under plausible
microscope stage and internal striation-registration variations, and contrast
curl-free integrable photometric stereo against unintegrable factorizations.

Reads only public workspace assets (environment/assets/inspection_reel.mp4) and
authoring/measurements.csv for audit reporting.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import tukey

import extract
import reference_solver as rs

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "environment" / "assets" / "inspection_reel.mp4"
OUT_DEFAULT = Path(__file__).with_name("q02_q16_q17_registration_audit.json")

TARGETS = {
    "Q02": {"question_index": 1, "view_index": 49, "gt": "A", "high_pred": "OUT"},
    "Q16": {"question_index": 15, "view_index": 63, "gt": "OUT", "high_pred": "A"},
    "Q17": {"question_index": 16, "view_index": 64, "gt": "A", "high_pred": "OUT"},
}


def extract_signature_perturbed(
    field: np.ndarray,
    delta_theta_deg: float = 0.0,
    dx_px: float = 0.0,
    dy_px: float = 0.0,
    scale_factor: float = 1.0,
) -> np.ndarray:
    """Same signature extraction as reference_solver.extract_signature, with explicit
    orientation, translation, and scale registration offsets injected."""
    smooth = cv2.GaussianBlur(field, (25, 25), 4)
    theta = (rs.direction(field - smooth) + delta_theta_deg) % 180.0
    across = rs.X * np.sin(np.deg2rad(theta)) + rs.Y * np.cos(np.deg2rad(theta))
    phase = np.sum(smooth * (across * (rs.R2 < 130**2))[:, :, None], axis=(0, 1))
    transverse = (field @ rs.unit(phase)).astype(np.float32)
    mat = cv2.getRotationMatrix2D((159.5, 159.5), -theta, float(scale_factor))
    mat[0, 2] += float(dx_px)
    mat[1, 2] += float(dy_px)
    patch = cv2.warpAffine(
        transverse, mat, (320, 320), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )[40:280, 70:250]
    band = gaussian_filter1d(patch, 0.5, axis=0) - gaussian_filter1d(patch, 3.4, axis=0)
    band /= np.sqrt(gaussian_filter1d(band**2, 12, axis=0) + 2)
    traces = np.stack([s.mean(axis=1) for s in np.array_split(band, 10, axis=1)])
    traces /= np.sqrt(gaussian_filter1d(traces**2, 12) + 0.06)
    return rs.unit(traces * tukey(len(patch), 0.08).astype(np.float32))


def warp_raw_stack(
    frames: np.ndarray,
    dtheta_deg: float = 0.0,
    dx_px: float = 0.0,
    dy_px: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Apply an end-to-end 2D rigid+scale microscope stage perturbation to all 18 frames."""
    mat = cv2.getRotationMatrix2D((159.5, 159.5), float(dtheta_deg), float(scale))
    mat[0, 2] += float(dx_px)
    mat[1, 2] += float(dy_px)
    warped = [
        cv2.warpAffine(
            im, mat, (320, 320), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        for im in frames
    ]
    return np.stack(warped)


def integrable_field(frames: np.ndarray, parity=None) -> np.ndarray:
    stack = frames if parity is None else frames[parity::2]
    field = np.zeros((320, 320, 2), np.float32)
    field[rs.ROI] = rs.rank_three(stack).T
    field = cv2.GaussianBlur(field, (5, 5), 0.83)
    return rs.integrable(field)


def non_integrable_irls_field(frames: np.ndarray) -> np.ndarray:
    """Glare-masked Cauchy IRLS rank-3 factors WITHOUT curl-free GBR/Helmholtz integrability."""
    field = np.zeros((320, 320, 2), np.float32)
    field[rs.ROI] = rs.rank_three(frames).T
    return cv2.GaussianBlur(field, (5, 5), 0.83)


def summarize_question_row(qname: str, gt_label: str, scores_9: np.ndarray, cutoff: float) -> dict:
    score_a = float(scores_9[0])
    scores_a_to_h = scores_9[:8]
    order = np.argsort(-scores_9)
    pred_label = rs.LABELS[int(order[0])]
    runner_up = rs.LABELS[int(order[1])]
    best_visible_idx = int(np.argmax(scores_a_to_h))
    best_visible_label = rs.LABELS[best_visible_idx]
    best_visible_score = float(scores_a_to_h[best_visible_idx])
    best_non_a_score = float(np.max(scores_a_to_h[1:]))

    # Positive true_vs_a_out_competitor means the true decision beats its A/OUT counterpart.
    a_minus_out = score_a - cutoff
    true_a_out_margin = a_minus_out if gt_label == "A" else -a_minus_out
    true_global_margin = (
        score_a - max(cutoff, best_non_a_score)
        if gt_label == "A"
        else cutoff - best_visible_score
    )
    return {
        "question": qname,
        "gt": gt_label,
        "predicted": pred_label,
        "runner_up": runner_up,
        "correct": pred_label == gt_label,
        "score_A": round(score_a, 6),
        "cutoff_OUT": round(float(cutoff), 6),
        "A_minus_OUT": round(a_minus_out, 6),
        "true_vs_competing_A_or_OUT_margin": round(true_a_out_margin, 6),
        "true_vs_best_any_alternative_margin": round(true_global_margin, 6),
        "best_visible_barrel": best_visible_label,
        "best_visible_score": round(best_visible_score, 6),
        "scores_A_to_H": {rs.LABELS[i]: round(float(scores_a_to_h[i]), 6) for i in range(8)},
    }


def evaluate_single_query_replacement(
    base_matrix: np.ndarray,
    gallery_profiles: np.ndarray,
    view_index: int,
    new_sig: np.ndarray,
    qname: str,
    gt_label: str,
) -> dict:
    row_sim = rs.similarities(new_sig[None, :, :], gallery_profiles)[0]
    mat = base_matrix.copy()
    mat[view_index] = row_sim
    normalized, cutoff = rs.calibrate(mat)
    q_idx = view_index - 48
    q_scores_8 = normalized[48 + q_idx].reshape(8, 6).max(axis=1)
    scores_9 = np.append(q_scores_8, cutoff)
    return summarize_question_row(qname, gt_label, scores_9, cutoff)


def summarize_sweep(records: list[dict]) -> dict:
    a_out_margins = np.array([r["true_vs_competing_A_or_OUT_margin"] for r in records])
    global_margins = np.array([r["true_vs_best_any_alternative_margin"] for r in records])
    a_minus_out = np.array([r["A_minus_OUT"] for r in records])
    correct = np.array([r["correct"] for r in records], dtype=np.float64)
    return {
        "num_trials": len(records),
        "exact_decision_rate": round(float(correct.mean()), 4),
        "A_minus_OUT": {
            "mean": round(float(a_minus_out.mean()), 6),
            "std": round(float(a_minus_out.std()), 6),
            "min": round(float(a_minus_out.min()), 6),
            "max": round(float(a_minus_out.max()), 6),
        },
        "true_vs_A_or_OUT_margin": {
            "mean": round(float(a_out_margins.mean()), 6),
            "std": round(float(a_out_margins.std()), 6),
            "p05": round(float(np.percentile(a_out_margins, 5)), 6),
            "min": round(float(a_out_margins.min()), 6),
            "max": round(float(a_out_margins.max()), 6),
        },
        "true_vs_any_alternative_margin": {
            "mean": round(float(global_margins.mean()), 6),
            "std": round(float(global_margins.std()), 6),
            "p05": round(float(np.percentile(global_margins, 5)), 6),
            "min": round(float(global_margins.min()), 6),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    all_stacks = list(rs.views(args.video))

    with Path(__file__).with_name("measurements.csv").open() as f:
        ledger = {row["view"]: row for row in csv.DictReader(f)}

    # 1. Nominal comparisons across full/even/odd integrable PS vs non-integrable ablations.
    method_summaries = {}
    base_profiles_all = None
    base_matrix_all = None
    target_integrable_fields = {}

    for mode_name, parity in (("integrable_ps_all_18", None), ("integrable_ps_even_9", 0), ("integrable_ps_odd_9", 1)):
        fields = [integrable_field(s, parity) for s in all_stacks]
        profiles = np.stack([rs.extract_signature(f) for f in fields])
        mat = rs.similarities(profiles, profiles[:48])
        norm, cutoff = rs.calibrate(mat)
        q_scores = np.column_stack([norm[48:].reshape(64, 8, 6).max(axis=2), np.full(64, cutoff)])
        method_summaries[mode_name] = {
            "cutoff_OUT": round(float(cutoff), 6),
            "questions": {
                qname: summarize_question_row(qname, info["gt"], q_scores[info["question_index"]], cutoff)
                for qname, info in TARGETS.items()
            },
        }
        if parity is None:
            base_profiles_all = profiles
            base_matrix_all = mat
            for qname, info in TARGETS.items():
                target_integrable_fields[qname] = fields[info["view_index"]]

    # Non-integrable ablations (explaining why omitting curl-free Helmholtz integrability flips Q02/Q16/Q17).
    for abl_name, field_fn in (
        ("glare_masked_irls_without_integrability", non_integrable_irls_field),
        ("unmasked_rank3_svd_without_integrability", lambda s: cv2.GaussianBlur(extract.unmasked_svd(s), (5, 5), 0.83)),
    ):
        profiles = np.stack([rs.extract_signature(field_fn(s)) for s in all_stacks])
        mat = rs.similarities(profiles, profiles[:48])
        norm, cutoff = rs.calibrate(mat)
        pred_cls, _ = rs.classify(mat)
        gt = json.loads((ROOT / "tests" / "gt.json").read_text())["assignments"]
        total_correct = sum(pred_cls["assignments"][k] == v for k, v in gt.items())
        q_scores = np.column_stack([norm[48:].reshape(64, 8, 6).max(axis=2), np.full(64, cutoff)])
        method_summaries[abl_name] = {
            "overall_correct_of_64": total_correct,
            "cutoff_OUT": round(float(cutoff), 6),
            "questions": {
                qname: summarize_question_row(qname, info["gt"], q_scores[info["question_index"]], cutoff)
                for qname, info in TARGETS.items()
            },
        }

    gallery_profiles = base_profiles_all[:48]
    per_question_registration = {}

    rng = np.random.default_rng(20261227)
    internal_jitter_draws = [
        (
            float(rng.uniform(-2.0, 2.0)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(0.98, 1.02)),
        )
        for _ in range(200)
    ]
    stage_jitter_draws = [
        (
            float(rng.uniform(-10.0, 10.0)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(0.975, 1.025)),
        )
        for _ in range(80)
    ]

    for qname, info in TARGETS.items():
        v_idx = info["view_index"]
        gt_lbl = info["gt"]
        field0 = target_integrable_fields[qname]
        raw_stack = all_stacks[v_idx]

        # A. Internal orientation error sweep [-3.0, +3.0] deg (0.5 deg steps)
        orient_records = []
        orient_curve = {}
        for dth in np.arange(-3.0, 3.01, 0.5):
            sig = extract_signature_perturbed(field0, delta_theta_deg=float(dth))
            res = evaluate_single_query_replacement(base_matrix_all, gallery_profiles, v_idx, sig, qname, gt_lbl)
            orient_records.append(res)
            orient_curve[f"{dth:+.1f}deg"] = {
                "score_A": res["score_A"],
                "cutoff_OUT": res["cutoff_OUT"],
                "A_minus_OUT": res["A_minus_OUT"],
                "true_margin": res["true_vs_competing_A_or_OUT_margin"],
                "predicted": res["predicted"],
            }

        # B. Internal rectified translation grid {-6, -3, 0, +3, +6}^2 px (~ +-9.4 um)
        trans_records = []
        for dx in (-6, -3, 0, 3, 6):
            for dy in (-6, -3, 0, 3, 6):
                sig = extract_signature_perturbed(field0, dx_px=dx, dy_px=dy)
                trans_records.append(
                    evaluate_single_query_replacement(base_matrix_all, gallery_profiles, v_idx, sig, qname, gt_lbl)
                )

        # C. Internal scale perturbation [0.96 .. 1.04]
        scale_records = []
        scale_curve = {}
        for sc in (0.96, 0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04):
            sig = extract_signature_perturbed(field0, scale_factor=sc)
            res = evaluate_single_query_replacement(base_matrix_all, gallery_profiles, v_idx, sig, qname, gt_lbl)
            scale_records.append(res)
            scale_curve[f"{sc:.2f}x"] = {
                "score_A": res["score_A"],
                "cutoff_OUT": res["cutoff_OUT"],
                "A_minus_OUT": res["A_minus_OUT"],
                "true_margin": res["true_vs_competing_A_or_OUT_margin"],
                "predicted": res["predicted"],
            }

        # D. 200-trial joint internal registration Monte Carlo jitter
        internal_mc_records = [
            evaluate_single_query_replacement(
                base_matrix_all,
                gallery_profiles,
                v_idx,
                extract_signature_perturbed(field0, dth, dx, dy, sc),
                qname,
                gt_lbl,
            )
            for dth, dx, dy, sc in internal_jitter_draws
        ]

        # E. End-to-end 18-frame raw video stage perturbation before rank-3 IRLS + integrability
        stage_rot_curve = {}
        stage_rot_records = []
        for dth in (-12.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 12.0):
            wstack = raw_stack if dth == 0.0 else warp_raw_stack(raw_stack, dtheta_deg=dth)
            sig = rs.extract_signature(integrable_field(wstack))
            res = evaluate_single_query_replacement(base_matrix_all, gallery_profiles, v_idx, sig, qname, gt_lbl)
            stage_rot_records.append(res)
            stage_rot_curve[f"{dth:+.1f}deg"] = {
                "score_A": res["score_A"],
                "cutoff_OUT": res["cutoff_OUT"],
                "A_minus_OUT": res["A_minus_OUT"],
                "true_margin": res["true_vs_competing_A_or_OUT_margin"],
                "predicted": res["predicted"],
            }

        stage_mc_records = []
        for dth, dx, dy, sc in stage_jitter_draws:
            wstack = warp_raw_stack(raw_stack, dtheta_deg=dth, dx_px=dx, dy_px=dy, scale=sc)
            sig = rs.extract_signature(integrable_field(wstack))
            stage_mc_records.append(
                evaluate_single_query_replacement(base_matrix_all, gallery_profiles, v_idx, sig, qname, gt_lbl)
            )

        meta = ledger[qname]
        per_question_registration[qname] = {
            "provenance": {
                "nist_barrel": meta["barrel"],
                "bullet": meta["bullet"],
                "land": meta["land"],
                "measurement_id": meta["measurement_id"],
                "true_label": gt_lbl,
                "high_run_prediction": info["high_pred"],
            },
            "nominal_all_18_frames": method_summaries["integrable_ps_all_18"]["questions"][qname],
            "nominal_even_9_frames": method_summaries["integrable_ps_even_9"]["questions"][qname],
            "nominal_odd_9_frames": method_summaries["integrable_ps_odd_9"]["questions"][qname],
            "internal_orientation_sweep_pm3deg": {
                "summary": summarize_sweep(orient_records),
                "by_angle": orient_curve,
            },
            "internal_translation_grid_pm6px_25pts": summarize_sweep(trans_records),
            "internal_scale_sweep_0_96_to_1_04": {
                "summary": summarize_sweep(scale_records),
                "by_scale": scale_curve,
            },
            "internal_joint_monte_carlo_200_trials": {
                "distribution": "d_theta ~ U(-2 deg, +2 deg), dx,dy ~ U(-5, +5) px, scale ~ U(0.98, 1.02)",
                "summary": summarize_sweep(internal_mc_records),
            },
            "end_to_end_raw_stage_rotation_pm12deg": {
                "summary": summarize_sweep(stage_rot_records),
                "by_angle": stage_rot_curve,
            },
            "end_to_end_raw_stage_joint_monte_carlo_80_trials": {
                "distribution": "stage d_theta ~ U(-10 deg, +10 deg), dx,dy ~ U(-5, +5) px, scale ~ U(0.975, 1.025) applied to all 18 frames prior to photometric stereo",
                "summary": summarize_sweep(stage_mc_records),
            },
        }

    output = {
        "task_id": "forensics-photometric-toolmark-001",
        "version": "0.2.0",
        "audit_scope": (
            "A-versus-OUT open-set separation audit for Q02 (true A / NIST Barrel 06), "
            "Q16 (true OUT / withheld NIST Barrel 02), and Q17 (true A / NIST Barrel 06) "
            "under plausible registration variations and integrability ablations."
        ),
        "method_comparison_on_Q02_Q16_Q17": method_summaries,
        "registration_variation_by_question": per_question_registration,
    }
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
