#!/usr/bin/env python3
"""Audit outside-+-1 gap margins on all 11 seams, preserving the v0.2.0 4-seam high-run
perturbation analysis alongside the v0.3.0 oblique-pinhole 11-seam perturbation sweep.

Reads only public workspace assets (environment/assets/clip_*.mp4 and queries.json) plus tests/gt.json
for true native-frame blackout durations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import reference_solver as rs

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "environment" / "assets"
OUT_DEFAULT = Path(__file__).with_name("seam_margin_perturbation_audit.json")


def evaluate_rectified_seams(
    t_pts: dict, order: list[str], sc_unit: float, head_feats: dict, tail_feats: dict,
) -> list[dict]:
    """Compute exact 12-gap 2nd-order pure-shear Obrechkoff-Hermite alignment surfaces across [-56, 56]^2 shifts on rectified clouds."""
    offs_s = np.arange(-rs.BOUND_SEAM, rs.BOUND_SEAM + 1) % rs.FFT_SIZE
    results = []
    for s_idx, (a, b) in enumerate(zip(order[:-1], order[1:])):
        best_per_gap, ref_shifts, _, _ = rs.score_seam_matched_hermite(
            t_pts[a], t_pts[b], tail_feats[a], head_feats[b], sc_unit, offs_s,
        )
        shifts = {
            g_i: (round(float(ref_shifts[g_i][0]), 3), round(float(ref_shifts[g_i][1]), 3))
            for g_i in range(len(rs.GAPS))
        }
        results.append({
            "seam_index_zero_based": s_idx,
            "seam_number_one_based": s_idx + 1,
            "left_clip": a,
            "right_clip": b,
            "best_per_gap": best_per_gap,
            "shifts": shifts,
        })
    return results


def summarize_nominal_seam(entry: dict, gt_gap: int, rel_d4_right: int) -> dict:
    gaps_list = list(rs.GAPS)
    g_true_idx = gaps_list.index(gt_gap)
    best_per_gap = entry["best_per_gap"]
    shifts = entry["shifts"]

    g_win_idx = int(np.argmax(best_per_gap))
    s_true = float(best_per_gap[g_true_idx])

    dist = np.abs(np.arange(len(gaps_list)) - g_true_idx)
    adj_indices = np.flatnonzero(dist == 1)
    best_adj_idx = int(adj_indices[np.argmax(best_per_gap[adj_indices])])

    out_indices = np.flatnonzero(dist >= 2)
    best_out_idx = int(out_indices[np.argmax(best_per_gap[out_indices])])
    s_out = float(best_per_gap[best_out_idx])

    pm1_indices = np.flatnonzero(dist <= 1)
    s_best_pm1 = float(best_per_gap[pm1_indices].max())

    return {
        "seam_number_one_based": entry["seam_number_one_based"],
        "seam_index_zero_based": entry["seam_index_zero_based"],
        "pair": [entry["left_clip"], entry["right_clip"]],
        "true_gap": gt_gap,
        "predicted_gap": gaps_list[g_win_idx],
        "right_clip_d4_to_anchor": rel_d4_right,
        "winning_shift_px": list(shifts[g_win_idx]),
        "score_at_true_gap": round(s_true, 6),
        "best_adjacent_pm1_gap": gaps_list[best_adj_idx],
        "score_at_best_adjacent_pm1": round(float(best_per_gap[best_adj_idx]), 6),
        "exact_gap_margin_vs_all_others": round(s_true - float(best_per_gap[dist >= 1].max()), 6),
        "best_competing_gap_outside_pm1": gaps_list[best_out_idx],
        "competing_outside_pm1_shift_px": list(shifts[best_out_idx]),
        "score_at_best_competing_outside_pm1": round(s_out, 6),
        "margin_true_vs_best_outside_pm1": round(s_true - s_out, 6),
        "margin_best_within_pm1_vs_best_outside_pm1": round(s_best_pm1 - s_out, 6),
        "gap_score_profile": {
            str(gap): round(float(best_per_gap[i]), 6) for i, gap in enumerate(gaps_list)
        },
    }


def perturb_observations(t_pts: dict, clips: list[str], sigma: float, rng: np.random.Generator) -> dict:
    return {
        clip: [pts + rng.normal(0.0, sigma, size=pts.shape) for pts in t_pts[clip]]
        for clip in clips
    }


def run_perturbation_sweep(
    t_pts: dict,
    order: list[str],
    gt_gaps: list[int],
    sc_unit: float,
    head_feats: dict,
    tail_feats: dict,
    sigmas: list[float],
    trials_per_sigma: int,
    seed: int = 20261229,
) -> dict:
    gaps_list = list(rs.GAPS)
    g_true_indices = [gaps_list.index(g) for g in gt_gaps]
    sweep = {}

    for s_idx, sigma in enumerate(sigmas):
        base_rng = np.random.default_rng(seed + 1000 * s_idx)
        trial_seeds = base_rng.integers(0, 2**31 - 1, size=trials_per_sigma)

        def one_trial(t_seed: int):
            rng = np.random.default_rng(int(t_seed))
            pert = perturb_observations(t_pts, order, sigma, rng)
            seam_evals = evaluate_rectified_seams(pert, order, sc_unit, head_feats, tail_feats)
            exact_margins = np.zeros(11, dtype=np.float64)
            pm1_margins = np.zeros(11, dtype=np.float64)
            pred_gaps = np.zeros(11, dtype=np.int32)
            best_out_gaps = np.zeros(11, dtype=np.int32)
            for i, entry in enumerate(seam_evals):
                bpg = entry["best_per_gap"]
                gt_i = g_true_indices[i]
                dist = np.abs(np.arange(len(gaps_list)) - gt_i)
                out_idx = np.flatnonzero(dist >= 2)
                best_out = out_idx[np.argmax(bpg[out_idx])]
                best_out_gaps[i] = gaps_list[int(best_out)]
                exact_margins[i] = bpg[gt_i] - bpg[best_out]
                pm1_margins[i] = bpg[dist <= 1].max() - bpg[best_out]
                pred_gaps[i] = gaps_list[int(np.argmax(bpg))]
            return exact_margins, pm1_margins, pred_gaps, best_out_gaps

        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(one_trial, trial_seeds))

        exact_m = np.stack([o[0] for o in outputs])
        pm1_m = np.stack([o[1] for o in outputs])
        preds = np.stack([o[2] for o in outputs])
        outs = np.stack([o[3] for o in outputs])
        gt_arr = np.array(gt_gaps, dtype=np.int32)[None, :]

        within_pm1 = np.abs(preds - gt_arr) <= 1
        exact_hit = preds == gt_arr

        per_seam = {}
        for i in range(11):
            vals, counts = np.unique(outs[:, i], return_counts=True)
            modal_comp = int(vals[np.argmax(counts)])
            per_seam[f"seam_{i+1:02d}"] = {
                "seam_number_one_based": i + 1,
                "true_gap": gt_gaps[i],
                "modal_competing_gap_outside_pm1": modal_comp,
                "exact_hit_rate": round(float(exact_hit[:, i].mean()), 4),
                "within_pm1_pass_rate": round(float(within_pm1[:, i].mean()), 4),
                "margin_true_vs_outside_pm1": {
                    "mean": round(float(exact_m[:, i].mean()), 6),
                    "std": round(float(exact_m[:, i].std()), 6),
                    "p05": round(float(np.percentile(exact_m[:, i], 5)), 6),
                    "min": round(float(exact_m[:, i].min()), 6),
                },
                "margin_best_pm1_vs_outside_pm1": {
                    "mean": round(float(pm1_m[:, i].mean()), 6),
                    "std": round(float(pm1_m[:, i].std()), 6),
                    "p05": round(float(np.percentile(pm1_m[:, i], 5)), 6),
                    "min": round(float(pm1_m[:, i].min()), 6),
                },
            }

        sweep[f"sigma_{sigma:.2f}px"] = {
            "sigma_px": sigma,
            "trials": trials_per_sigma,
            "all_11_seams_within_pm1_joint_pass_rate": round(float(within_pm1.all(axis=1).mean()), 4),
            "all_11_seams_exact_joint_rate": round(float(exact_hit.all(axis=1).mean()), 4),
            "worst_seam_min_pm1_margin_across_all_trials": round(float(pm1_m.min()), 6),
            "all_seams": per_seam,
        }
    return sweep


def estimate_empirical_frame_jitter_px(t_pts: dict, clips: list[str]) -> dict:
    """Measure per-axis single-frame subpixel localization jitter directly from 3rd-order temporal finite
    differences (Delta^3 x / sqrt(20)), which annihilate quadratic grain trajectories within each clip."""
    per_axis_sq = []
    for clip in clips:
        seq = t_pts[clip]
        if len(seq) < 4:
            continue
        for t0 in range(len(seq) - 3):
            p0 = seq[t0]
            tree1, tree2, tree3 = cKDTree(seq[t0 + 1]), cKDTree(seq[t0 + 2]), cKDTree(seq[t0 + 3])
            d1, i1 = tree1.query(p0)
            p1 = seq[t0 + 1][i1]
            d2, i2 = tree2.query(p1)
            p2 = seq[t0 + 2][i2]
            d3, i3 = tree3.query(p2)
            p3 = seq[t0 + 3][i3]
            good = (d1 < 5.0) & (d2 < 5.0) & (d3 < 5.0)
            if np.any(good):
                d3_vec = p3[good] - 3.0 * p2[good] + 3.0 * p1[good] - p0[good]
                per_axis_sq.append((d3_vec**2) / 20.0)
    arr = np.concatenate(per_axis_sq, axis=0)
    return {
        "samples": int(len(arr)),
        "rms_per_axis_px": round(float(np.sqrt(np.mean(arr))), 4),
        "median_per_axis_px": round(float(np.sqrt(np.median(arr))), 4),
        "p90_per_axis_px": round(float(np.sqrt(np.percentile(arr, 90))), 4),
    }


def run_empirical_joint_localization_rectification_sweep(
    rw_pts: dict,
    intr_p3: dict,
    rel_d4: dict,
    anchor: str,
    order: list[str],
    gt_gaps: list[int],
    sc_unit: float,
    head_feats: dict,
    tail_feats: dict,
    sigma_loc_px: float,
    sigma_intr_vec: np.ndarray,
    trials: int,
    seed: int = 20261230,
) -> dict:
    """Perturb BOTH raw clip-space grain centers (N(0, sigma_loc^2 I_2)) AND every oblique clip's 3-parameter
    pinhole rectification homography H_k(log_sc + d_s, tx + d_tx, ty + d_ty) simultaneously."""
    gaps_list = list(rs.GAPS)
    g_true_indices = [gaps_list.index(g) for g in gt_gaps]
    base_rng = np.random.default_rng(seed)
    trial_seeds = base_rng.integers(0, 2**31 - 1, size=trials)

    def one_trial(t_seed: int):
        rng = np.random.default_rng(int(t_seed))
        pert_t_pts = {}
        for clip in order:
            if clip == anchor:
                Hk = np.eye(3, dtype=np.float64)
            else:
                dp = rng.normal(0.0, sigma_intr_vec)
                p3 = intr_p3[clip] + dp
                Hk = rs.intrinsic_rectify_H(float(p3[0]), float(p3[1]), float(p3[2]), rel_d4[clip])
            pert_t_pts[clip] = [
                rs.proj_pts(Hk, pts_rw + rng.normal(0.0, sigma_loc_px, size=pts_rw.shape))
                for pts_rw in rw_pts[clip]
            ]
        seam_evals = evaluate_rectified_seams(pert_t_pts, order, sc_unit, head_feats, tail_feats)
        pm1_margins = np.zeros(11, dtype=np.float64)
        pred_gaps = np.zeros(11, dtype=np.int32)
        for i, entry in enumerate(seam_evals):
            bpg = entry["best_per_gap"]
            gt_i = g_true_indices[i]
            dist = np.abs(np.arange(len(gaps_list)) - gt_i)
            out_idx = np.flatnonzero(dist >= 2)
            best_out = out_idx[np.argmax(bpg[out_idx])]
            pm1_margins[i] = bpg[dist <= 1].max() - bpg[best_out]
            pred_gaps[i] = gaps_list[int(np.argmax(bpg))]
        return pm1_margins, pred_gaps

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(one_trial, trial_seeds))

    pm1_m = np.stack([o[0] for o in outputs])
    preds = np.stack([o[1] for o in outputs])
    gt_arr = np.array(gt_gaps, dtype=np.int32)[None, :]
    within_pm1 = np.abs(preds - gt_arr) <= 1
    exact_hit = preds == gt_arr

    return {
        "trials": trials,
        "sigma_raw_localization_per_axis_px": round(float(sigma_loc_px), 4),
        "sigma_intrinsic_rectification_params": [round(float(v), 5) for v in sigma_intr_vec],
        "all_11_seams_within_pm1_joint_pass_rate": round(float(within_pm1.all(axis=1).mean()), 4),
        "all_11_seams_exact_joint_rate": round(float(exact_hit.all(axis=1).mean()), 4),
        "worst_seam_min_pm1_margin_across_all_trials": round(float(pm1_m.min()), 6),
        "per_seam_within_pm1_pass_rate": {
            f"seam_{i+1:02d}": round(float(within_pm1[:, i].mean()), 4) for i in range(11)
        },
        "per_seam_min_pm1_margin": {
            f"seam_{i+1:02d}": round(float(pm1_m[:, i].min()), 6) for i in range(11)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument(
        "--v020-archive", type=Path,
        default=Path(__file__).resolve().parents[3] / "scratch" / "v020_and_336_seam_audit_backup.json",
    )
    parser.add_argument(
        "--v030-archive", type=Path,
        default=Path(__file__).resolve().parents[3] / "scratch" / "v0.3.0_backup" / "authoring" / "seam_margin_perturbation_audit.json",
    )
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    truth = json.loads((ROOT / "tests" / "gt.json").read_text(encoding="utf-8"))
    gt_gaps = truth["gap_frames"]
    order = truth["ordered_clips"]

    v020_section = None
    v030_section = None
    for src_p in (args.v030_archive, args.out, args.v020_archive):
        if src_p.is_file():
            old = json.loads(src_p.read_text(encoding="utf-8"))
            if v020_section is None and old.get("v0_2_0_high_run_four_missed_seams_audit"):
                v020_section = old["v0_2_0_high_run_four_missed_seams_audit"]
            if v030_section is None and old.get("v0_3_0_oblique_pinhole_304x304_detectors"):
                v030_section = old["v0_3_0_oblique_pinhole_304x304_detectors"]

    report = {
        "task_id": "phys-granular-voronoi-001",
        "version": "0.4.0",
        "v0_2_0_high_run_four_missed_seams_audit": v020_section,
        "v0_3_0_oblique_pinhole_304x304_detectors": v030_section,
        "v0_4_0_hermite_arch_oblique_pinhole_detectors": {},
    }

    det_infos = {}
    sigmas = [0.10, 0.25, 0.50, 0.75, 1.00]
    for detector in ("template", "gaussian"):
        _, info = rs.reconstruct(args.assets, detector)
        det_infos[detector] = info

    # Empirical inter-detector raw center discrepancy and intrinsic rectification parameter discrepancy
    diffs = []
    for clip in order:
        for pt_t, pt_g in zip(det_infos["template"]["rw_pts"][clip], det_infos["gaussian"]["rw_pts"][clip]):
            dists, _ = cKDTree(pt_g).query(pt_t)
            valid = dists < 4.0
            if np.any(valid):
                diffs.append(dists[valid])
    all_d = np.concatenate(diffs)
    inter_rms_axis = float(np.sqrt(np.mean(all_d**2) / 2.0))

    intr_diffs = np.stack([
        np.abs(det_infos["template"]["intr_p3"][k] - det_infos["gaussian"]["intr_p3"][k])
        for k in order[1:]
    ])
    # Empirical 1.0x RMS of inter-detector (log_sc, tx, ty) discrepancy for pinhole rectification perturbation
    sigma_intr_vec = np.sqrt(np.mean(intr_diffs**2, axis=0))

    for detector in ("template", "gaussian"):
        info = det_infos[detector]
        t_pts = info["t_pts"]
        sc_unit = info["sc_unit"]
        pad2 = info["pad2"]
        head_feats = {k: rs.disk_features(info["hf_d"][k], t_pts[k][0] + pad2, sc_unit, info["rw_pts"][k][0]) for k in order[1:]}
        tail_feats = {k: rs.disk_features(info["tf_d"][k], t_pts[k][-1] + pad2, sc_unit, info["rw_pts"][k][-1]) for k in order[:-1]}

        jitter_stats = estimate_empirical_frame_jitter_px(info["rw_pts"], order)
        sigma_loc_emp = jitter_stats["rms_per_axis_px"]

        nominal_raw = evaluate_rectified_seams(t_pts, order, sc_unit, head_feats, tail_feats)
        nominal = [
            summarize_nominal_seam(entry, gt_gaps[i], info["rel_d4"][order[i + 1]])
            for i, entry in enumerate(nominal_raw)
        ]
        pert = run_perturbation_sweep(
            t_pts, order, gt_gaps, sc_unit, head_feats, tail_feats,
            sigmas=sigmas if detector == "template" else [0.10, 0.25, 0.50, 1.00],
            trials_per_sigma=args.trials,
        )
        joint_emp = run_empirical_joint_localization_rectification_sweep(
            info["rw_pts"], info["intr_p3"], info["rel_d4"], info["query"]["anchor"], order,
            gt_gaps, sc_unit, head_feats, tail_feats,
            sigma_loc_px=sigma_loc_emp, sigma_intr_vec=sigma_intr_vec, trials=args.trials,
        )
        report["v0_4_0_hermite_arch_oblique_pinhole_detectors"][detector] = {
            "ordered_clips": order,
            "ground_truth_gaps": gt_gaps,
            "empirical_within_clip_frame_jitter_px": jitter_stats,
            "min_within_pm1_vs_outside_pm1_margin_across_all_11_seams": round(
                min(item["margin_best_within_pm1_vs_best_outside_pm1"] for item in nominal), 6
            ),
            "all_11_seams_nominal": nominal,
            "empirical_joint_localization_and_rectification_perturbation": joint_emp,
            "center_perturbation_stability": pert,
        }

    report["v0_4_0_empirical_inter_detector_discrepancy"] = {
        "center_median_px": round(float(np.median(all_d)), 4),
        "center_rms_per_axis_px": round(inter_rms_axis, 4),
        "center_p90_px": round(float(np.percentile(all_d, 90)), 4),
        "intrinsic_params_rms_diff_logsc_tx_ty": [
            round(float(v), 5) for v in np.sqrt(np.mean(intr_diffs**2, axis=0))
        ],
    }

    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
