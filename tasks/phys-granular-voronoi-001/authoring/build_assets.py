#!/usr/bin/env python3
"""Rebuild from the deposit or audit the packaged oblique-pinhole task offline."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

sys.dont_write_bytecode = True
import recording as source
import reference_solver as ref

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "environment" / "assets"
REFERENCE = ROOT / "authoring" / "reference_solver.py"
AUDIT = ROOT / "authoring" / "uniqueness_audit.json"
GT = ROOT / "tests" / "gt.json"
SCRIPT = ROOT / "solution" / "solve.sh"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle():
    code = REFERENCE.read_text().split("# Standalone entry point")[0]
    return ('''#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"${VLE_PYTHON:-python3}" -I - <<'PYTHON'
''' + code + '''workspace = Path(os.environ.get("VLE_WORKSPACE_DIR", "/workspace"))
solve(workspace, workspace / "answer.json")
PYTHON
''')


def inspect_media():
    paths = sorted(ASSETS.iterdir())
    assert {p.name for p in paths} == {k + ".mp4" for k in source.NAMES} | {"queries.json"}
    assert json.loads((ASSETS / "queries.json").read_text()) == source.questions()
    size = sum(p.stat().st_size for p in paths)
    assert size <= 22 * 1024**2
    files = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in paths}
    for name, shot in zip(source.NAMES, source.SHOTS):
        path = ASSETS / (name + ".mp4")
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-count_frames", "-show_format", "-show_streams",
            "-show_chapters", "-of", "json", path,
        ]))
        stream, = probe["streams"]
        assert stream["codec_type"] == "video" and not probe["chapters"]
        assert stream["width"] == stream["height"] == ref.SIDE
        assert stream["avg_frame_rate"] == "10/1" and stream["start_pts"] == 0
        assert int(stream["nb_read_frames"]) == shot[2] - shot[1] + 1
        assert probe["format"]["tags"] == {
            "major_brand": "isom", "minor_version": "512", "compatible_brands": "isomiso2avc1mp41",
        }
        tags = stream["tags"]
        assert tags["language"] == "und" and tags["handler_name"] == "VideoHandler"
        assert set(tags) <= {"language", "handler_name", "vendor_id"}
        assert tags.get("vendor_id", "[0][0][0][0]") == "[0][0][0][0]"
        assert not stream.get("side_data_list") and b"x264" not in path.read_bytes()
        files[path.name]["frames"] = int(stream["nb_read_frames"])
    return {
        "files": files, "bytes": size, "video_streams": 14, "other_streams": 0,
        "chapters": 0, "non_default_metadata_tags": 0,
        "frames": sum(v.get("frames", 0) for v in files.values()),
    }


def agreement(raw_a, raw_b, table_a=None, table_b=None):
    expected_shape = (sum(s[2] - s[1] + 1 for s in source.SHOTS[:12]), 35, 2)
    assert raw_a.shape == raw_b.shape == expected_shape
    for x, y in zip(raw_a, raw_b):
        d = cdist(x, y)
        assert (d.argmin(0) == np.arange(35)).all() and (d.argmin(1) == np.arange(35)).all()
    diff_raw = np.linalg.norm(raw_a - raw_b, axis=-1)
    assert diff_raw.max() < 4.5
    out = {
        "mutual_nearest": int(diff_raw.size),
        "fraction": 1.0,
        "median_raw_distance_px": float(np.median(diff_raw)),
        "max_raw_distance_px": float(diff_raw.max()),
        "terminal_max_raw_distance_px": float(diff_raw[-1].max()),
    }
    if table_a is not None and table_b is not None:
        assert table_a.shape == table_b.shape == expected_shape
        ta_c = table_a - table_a.mean(axis=1, keepdims=True)
        tb_c = table_b - table_b.mean(axis=1, keepdims=True)
        diff_tab = np.linalg.norm(ta_c - tb_c, axis=-1)
        assert diff_tab.max() < 4.5
        out["median_centered_table_distance_px"] = float(np.median(diff_tab))
        out["max_centered_table_distance_px"] = float(diff_tab.max())
    return out


def describe_detector(result, truth, native):
    prediction, info = result
    query = info["query"]
    edges0 = info["edges0"]
    ranking = info["ranking"]
    rel_d4 = info["rel_d4"]
    intr_p3 = info["intr_p3"]
    seams = info["seams"]
    table_paths = info["table_paths"]
    raw_paths = info["raw_paths"]
    margins = info["track_margins"]
    steps = info["track_steps"]

    assert prediction["ordered_clips"] == truth["ordered_clips"] == source.ORDER
    assert prediction["terminal_positions"] == truth["terminal_positions"]
    assert prediction["neighbor_changes"] == truth["neighbor_changes"]
    assert all(abs(a - b) <= 1 for a, b in zip(prediction["gap_frames"], truth["gap_frames"]))

    grid_c = np.array([[x, y] for x in np.linspace(32, 272, 7) for y in np.linspace(32, 272, 7)])
    intr_errs = {}
    for k_idx, shot in enumerate(source.SHOTS[:12]):
        cname = f"clip_{shot[0]:02}"
        assert rel_d4[cname] == shot[6], (cname, rel_d4[cname], shot[6])
        if k_idx > 0:
            psi, phi = np.radians(shot[8]), np.radians(shot[7])
            H_gt_i = ref.intrinsic_rectify_H(np.log(source.SHOTS[0][5] / shot[5]), phi * np.cos(psi), phi * np.sin(psi), shot[6])
            H_fit_i = ref.intrinsic_rectify_H(*intr_p3[cname], rel_d4[cname])
            df = ref.proj_pts(H_fit_i, grid_c) - ref.proj_pts(H_gt_i, grid_c)
            df -= df.mean(0)
            err_px = float(np.linalg.norm(df, axis=1).max())
            assert err_px < 5.0, (cname, err_px)
            intr_errs[cname] = round(err_px, 3)

    true_tol_margins = []
    for s_idx, sm in enumerate(seams):
        g_true = source.GAPS[s_idx]
        assert abs(sm["gap"] - g_true) <= 1
        gs = np.array([sm["gap_scores"][str(g)] for g in ref.GAPS])
        dist_true = np.abs(np.arange(len(ref.GAPS)) - (g_true - 5))
        tol_m = float(gs[dist_true <= 1].max() - gs[dist_true >= 2].max())
        assert tol_m > 0, (s_idx + 1, sm["pair"], tol_m)
        assert sm["shift_margin"] > 0
        sm["true_gap"] = g_true
        sm["true_pm1_vs_outside_margin"] = round(tol_m, 6)
        true_tol_margins.append(tol_m)

    words = ref.histories(query, table_paths)
    assert words == ref.histories(query, table_paths, 8) == ref.histories(query, table_paths, 18)
    assert margins.min() > 4.0

    forced = {}
    for name in source.NAMES[12:]:
        boosted = {
            k: ref.Join(**{**asdict(v), "score": v.score + 20 * (k[1] == name)})
            for k, v in edges0.items()
        }
        score, path = ref.orderings(query["anchor"], boosted)[0]
        assert name in path and score - 20 < ranking[0][0]
        forced[name] = {"best_score": score - 20, "margin": ranking[0][0] - (score - 20)}

    first = np.cumsum([len(info["t_pts"][k]) for k in source.ORDER])[:-1]
    metrics = {
        "forced_distractor": forced,
        "best_path_score": ranking[0][0],
        "runner_up_score": ranking[1][0],
        "order_margin": ranking[0][0] - ranking[1][0],
        "runner_up_order": ranking[1][1],
        "exact_d4_orientations": 12,
        "intrinsic_rectification_max_distortion_px": intr_errs,
        "seams": seams,
        "exact_gaps": sum(sm["gap"] == g for sm, g in zip(seams, source.GAPS)),
        "within_pm1_gaps": 11,
        "min_within_pm1_vs_outside_pm1_gap_margin": round(min(true_tol_margins), 6),
        "min_blackout_alternative_gap_px": float(margins[first].min()),
        "min_visible_alternative_gap_px": float(np.delete(margins, first, axis=0).min()),
        "max_bridge_residual_px": float(steps[first].max()),
        "min_terminal_rounding_margin_px": float((4.0 - np.abs((raw_paths[-1] + 4.0) % 8.0 - 4.0)).min()),
        "angular_runs_identical_at_8_13_18_degrees": True,
        "passes_official_grader_before_grading": True,
    }
    if native is not None:
        nat_table, nat_raw = native
        metrics["native_comparison"] = agreement(raw_paths, nat_raw, table_paths, nat_table)
    return metrics


def appearance(info):
    rough_counts = info["rough_counts"]
    first = [next(ref.frames(ASSETS / (n + ".mp4"))) for n in source.NAMES]
    tests = {}
    for name, values in [
        ("median_detection_count", [float(np.median(rough_counts[n])) for n in source.NAMES]),
        ("green_mean", [float(f.mean()) for f in first]),
        ("green_std", [float(f.std()) for f in first]),
        ("clip_length", [len(rough_counts[n]) for n in source.NAMES]),
    ]:
        tests[name] = {
            "in_epoch_range": [float(min(values[:12])), float(max(values[:12]))],
            "later_values": [float(v) for v in values[12:]],
        }
    return {"measurements": tests}


def flow_paths(info, order):
    """D4-aligned unrectified pyramidal Lucas-Kanade optical flow with Hungarian snapping across blackouts."""
    rel_d4 = info["rel_d4"]
    rw_pts = info["rw_pts"]
    t_tracks, raw_tracks = [], []
    previous_wf = None
    for k, name in enumerate(order):
        Hk = ref.intrinsic_rectify_H(0.0, 0.0, 0.0, rel_d4[name]) if k > 0 else np.eye(3)
        Hi = np.linalg.inv(Hk)
        yy, xx = np.mgrid[0:ref.SIDE, 0:ref.SIDE].astype(np.float64)
        w = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
        mx = ((Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / w).astype(np.float32)
        my = ((Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / w).astype(np.float32)
        for i, fr in enumerate(ref.frames(ASSETS / (name + ".mp4"))):
            wf = cv2.remap(fr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            cand_rw = rw_pts[name][i]
            cand_t = ref.proj_pts(Hk, cand_rw)
            if not t_tracks:
                pred = np.array(source.SEEDS, dtype=np.float32)
            else:
                old = t_tracks[-1].astype(np.float32)
                pred, valid, _ = cv2.calcOpticalFlowPyrLK(previous_wf, wf, old, None)
                pred = np.where(valid, pred, old)
            indices = linear_sum_assignment(cdist(pred, cand_t))[1]
            t_tracks.append(cand_t[indices])
            raw_tracks.append(cand_rw[indices])
            previous_wf = wf
    return np.array(t_tracks), np.array(raw_tracks)


def unrectified_similarity_baseline(info, order, true_gaps):
    """Ablation keeping true order and D4/scale registration while zeroing 3D pinhole tilt (tx = ty = 0)."""
    intr_sim = {k: np.array([info["intr_p3"][k][0], 0.0, 0.0]) for k in order}
    intr_sim[order[0]] = np.zeros(3)
    t_sim, rw_sim, hf_s, tf_s, pad2 = info["detect_with_intrinsics"](intr_sim)
    sc_unit = info["sc_unit"]
    offs_s = np.arange(-ref.BOUND_SEAM, ref.BOUND_SEAM + 1) % ref.FFT_SIZE
    pred_gaps, seam_shifts = [], []
    for a, b in zip(order[:-1], order[1:]):
        xa, va = ref.endpoint_scaled(t_sim[a][::-1], sc_unit)
        xb, vb = ref.endpoint_scaled(t_sim[b], sc_unit)
        fa = ref.disk_features(tf_s[a], xa + pad2, sc_unit, rw_sim[a][-1])
        fb = ref.disk_features(hf_s[b], xb + pad2, sc_unit, rw_sim[b][0])
        gs, sh_g = [], []
        for gc in ref.GAPS:
            hc = (gc + 1) / 2.0
            spa = ref.multi_spectrum(xa + hc * va, fa, gray_w=0.20)
            spb = ref.multi_spectrum(xb + hc * vb, fb, gray_w=0.20)
            corr = np.fft.irfft2((spa * spb.conj()).sum(0), s=(ref.FFT_SIZE, ref.FFT_SIZE))[offs_s][:, offs_s]
            top_v, sh_sub, _ = ref.subpixel_corr_peak(corr)
            gs.append(top_v)
            sh_g.append(sh_sub)
        wi = int(np.argmax(gs))
        pred_gaps.append(ref.GAPS[wi])
        seam_shifts.append(sh_g[wi])
    t_p, rw_p, _, _ = ref.track_rectified(
        np.array(source.SEEDS, np.float32), order, t_sim, rw_sim, pred_gaps, seam_shifts, sc_unit,
    )
    return pred_gaps, t_p, rw_p


def ablate(result, truth):
    pred_ref, info = result
    query = info["query"]
    order = truth["ordered_clips"]
    gaps = pred_ref["gap_frames"]
    t_pts = info["t_pts"]
    rw_pts = info["rw_pts"]
    seam_shifts = info["seam_shifts"]
    sc_unit = info["sc_unit"]
    raw_ref = info["raw_paths"]
    seeds_arr = np.array(source.SEEDS, dtype=np.float32)

    # 1. Static v=0 baseline (h=0 seam alignment + midpoint gap prior 10)
    offs_s = np.arange(-ref.BOUND_SEAM, ref.BOUND_SEAM + 1) % ref.FFT_SIZE
    static_shifts = []
    for a, b in zip(order[:-1], order[1:]):
        xa, xb = t_pts[a][-1], t_pts[b][0]
        fa = ref.disk_features(info["tf_d"][a], xa + info["pad2"], sc_unit, rw_pts[a][-1])
        fb = ref.disk_features(info["hf_d"][b], xb + info["pad2"], sc_unit, rw_pts[b][0])
        corr = np.fft.irfft2(
            (ref.multi_spectrum(xa, fa) * ref.multi_spectrum(xb, fb).conj()).sum(0),
            s=(ref.FFT_SIZE, ref.FFT_SIZE),
        )[offs_s][:, offs_s]
        dy_i, dx_i = np.unravel_index(int(corr.argmax()), corr.shape)
        static_shifts.append(np.array([float(dx_i - ref.BOUND_SEAM), float(dy_i - ref.BOUND_SEAM)]))
    static_gaps = [10] * 11
    st_t, st_rw, _, _ = ref.track_rectified(
        seeds_arr, order, t_pts, rw_pts, static_gaps, static_shifts, sc_unit, static=True,
    )

    # 2. Camera-rectified pyramidal Lucas-Kanade optical flow + Hungarian snapping
    lk_t, lk_rw = flow_paths(info, order)

    # 3. Unrectified D4 + isotropic scale + shift baseline (omits 3D pinhole tilt tx=ty=0)
    sim_gaps, sim_t, sim_rw = unrectified_similarity_baseline(info, order, truth["gap_frames"])

    # 4. Oracle tracker omitting table-plane pinhole rectification for Delaunay angles
    unrect_del_ans = ref.answer(query, raw_ref, raw_ref[-1], order, gaps)

    # 5. Rectified 1st-order constant-velocity bridging baseline (omits 2nd-order pure-shear Hermite curvature)
    cv_gaps, cv_shifts = [], []
    for a, b in zip(order[:-1], order[1:]):
        xa, va = ref.endpoint_scaled(t_pts[a][::-1], sc_unit)
        xb, vb = ref.endpoint_scaled(t_pts[b], sc_unit)
        fa = ref.disk_features(info["tf_d"][a], xa + info["pad2"], sc_unit, rw_pts[a][-1])
        fb = ref.disk_features(info["hf_d"][b], xb + info["pad2"], sc_unit, rw_pts[b][0])
        gs_cv, sh_cv, _ = ref.score_seam_constellation(xa, va, fa, xb, vb, fb, sc_unit, offs_s)
        wi_cv = int(np.argmax(gs_cv))
        cv_gaps.append(ref.GAPS[wi_cv])
        cv_shifts.append(sh_cv[wi_cv])
    cv_t, cv_rw, _, _ = ref.track_rectified(
        seeds_arr, order, t_pts, rw_pts, cv_gaps, cv_shifts, sc_unit, seam_accels=None,
    )

    cases = {
        "static_no_velocity": ref.answer(query, st_t, st_rw[-1], order, static_gaps),
        "first_order_constant_velocity": ref.answer(query, cv_t, cv_rw[-1], order, cv_gaps),
        "compensated_lucas_kanade": ref.answer(query, lk_t, lk_rw[-1], order, gaps),
        "unrectified_d4_similarity": ref.answer(query, sim_t, sim_rw[-1], order, sim_gaps),
        "unrectified_delaunay_only": unrect_del_ans,
    }
    wrong_lk = np.linalg.norm(lk_rw - raw_ref, axis=2) > 5.0
    wrong_sim = np.linalg.norm(sim_rw - raw_ref, axis=2) > 5.0
    summary = {
        "static_no_velocity": {
            "gaps_within_pm1_of_11": sum(abs(a - b) <= 1 for a, b in zip(static_gaps, truth["gap_frames"])),
        },
        "first_order_constant_velocity": {
            "predicted_gaps": cv_gaps,
            "gaps_within_pm1_of_11": sum(abs(a - b) <= 1 for a, b in zip(cv_gaps, truth["gap_frames"])),
        },
        "compensated_lucas_kanade": {
            "wrong_terminal_ids": int(wrong_lk[-1].sum()),
            "wrong_visible_tag_frames": int(wrong_lk.sum()),
        },
        "unrectified_d4_similarity": {
            "gaps_within_pm1_of_11": sum(abs(a - b) <= 1 for a, b in zip(sim_gaps, truth["gap_frames"])),
            "wrong_terminal_ids": int(wrong_sim[-1].sum()),
            "wrong_visible_tag_frames": int(wrong_sim.sum()),
        },
        "unrectified_delaunay_only": {
            "wrong_neighbor_pairs_of_36": sum(
                unrect_del_ans["neighbor_changes"][k] != truth["neighbor_changes"][k]
                for k in truth["neighbor_changes"]
            ),
        },
    }
    assert summary["static_no_velocity"]["gaps_within_pm1_of_11"] < 11
    assert summary["first_order_constant_velocity"]["gaps_within_pm1_of_11"] < 11
    assert summary["compensated_lucas_kanade"]["wrong_terminal_ids"] >= 5
    assert summary["unrectified_d4_similarity"]["wrong_terminal_ids"] >= 20
    assert summary["unrectified_delaunay_only"]["wrong_neighbor_pairs_of_36"] >= 1
    return summary, cases


def grade(tmp, truth, cases):
    work, logs = tmp / "workspace", tmp / "logs"
    shutil.copytree(ASSETS, work)
    env = dict(
        os.environ, VLE_WORKSPACE_DIR=str(work), VLE_LOG_DIR=str(logs), VLE_PYTHON=sys.executable,
    )
    answer = work / "answer.json"
    results = {}

    def verify(name, expected=0):
        subprocess.run(["bash", ROOT / "tests" / "test.sh"], env=env, check=True, stdout=subprocess.PIPE)
        report = json.loads((logs / "report.json").read_text())
        assert report["reward"] == expected, (name, report)
        assert (logs / "reward.txt").read_bytes() == f"{expected}\n".encode(), name
        results[name] = report

    verify("nop")
    for name, payload in cases.items():
        answer.write_text(json.dumps(payload))
        verify(name, int(name in {"template", "gaussian"}))
    for name, payload in {
        "encoding": b"\xff", "syntax": b'{"ordered_clips":', "non_finite": b'{"a":NaN}',
        "too_long": b" " * 65537, "too_deep": b"[" * 2000 + b"]" * 2000,
        "duplicate": b'{"gap_frames":[],' + json.dumps(truth).encode()[1:],
    }.items():
        answer.write_bytes(payload)
        verify(name)
    for name in (
        "extra", "boolean", "float", "position", "gap_off_two", "gap_off_one",
        "gap_outside", "swap", "wrong_changes", "distractor", "missing_pair",
    ):
        p = deepcopy(truth)
        point, order = p["terminal_positions"]["P01"], p["ordered_clips"]
        if name == "extra":
            p["extra"] = None
        elif name == "boolean":
            p["neighbor_changes"]["E01"][0] = False
        elif name == "float":
            point[0] = float(point[0])
        elif name == "position":
            point[0] += 8
        elif name == "gap_off_two":
            p["gap_frames"][0] -= 2
        elif name == "gap_off_one":
            p["gap_frames"][0] -= 1
        elif name == "gap_outside":
            p["gap_frames"][0] = 17
        elif name == "swap":
            order[1], order[2] = order[2], order[1]
        elif name == "wrong_changes":
            p["neighbor_changes"]["E01"][0] += 1
        elif name == "distractor":
            order[-1] = source.NAMES[-1]
        else:
            del p["neighbor_changes"]["E01"]
        answer.write_text(json.dumps(p))
        verify(name, int(name == "gap_off_one"))
    answer.unlink()
    subprocess.run(["bash", SCRIPT], env=env, check=True, cwd=work)
    verify("oracle", 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="deposited MP4 or verified sparse copy")
    group.add_argument("--audit-only", action="store_true", help="offline public-input tests")
    parser.add_argument("--refresh", action="store_true", help="regenerate labels, oracle and audit")
    args = parser.parse_args()
    if args.audit_only and args.refresh:
        parser.error("refresh requires the native source")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        native = None
        report = {}
        if args.audit_only:
            truth = json.loads(GT.read_text())
        else:
            src, exported = tmp / "source.mp4", tmp / "export"
            source.source_file(src, args.source)
            exported.mkdir()
            source.export(src, exported)
            truth, native, report["native_witness"] = source.native_tracks(src)
            spacings = report["native_witness"]["aperiodic_turning_point_spacings_frames"]
            assert max(spacings) - min(spacings) >= 20
            assert min(report["native_witness"]["camera_geometry"]["keystone_vs_d4_similarity_max_px"].values()) > 20.0
            ASSETS.mkdir(exist_ok=True, parents=True)
            for path in sorted(exported.iterdir()):
                dest = ASSETS / path.name
                shutil.copyfile(path, dest)
                os.utime(dest, (946684800, 946684800))
        report["media"] = inspect_media()
        if args.audit_only:
            assert report["media"] == json.loads(AUDIT.read_text())["media"]
        report["search"] = {
            "anchored_orders": math.perm(13, 11),
            "directed_pairs": 14 * 13,
            "D4": 8,
            "pinhole_focal_length_px": ref.F_CAM,
            "scale_deltas": list(ref.SCALE_DELTAS),
            "stage1_shifts_per_orientation": (2 * ref.BOUND0 + 1) ** 2,
            "stage2_shifts_per_seam": (2 * ref.BOUND_SEAM + 1) ** 2,
            "gap_candidates": list(ref.GAPS),
        }
        a = ref.reconstruct(ASSETS, "template")
        b = ref.reconstruct(ASSETS, "gaussian")
        report["template_hungarian"] = describe_detector(a, truth, native)
        report["gaussian_nearest"] = describe_detector(b, truth, native)
        report["appearance"] = appearance(a[1])
        for measure in report["appearance"]["measurements"].values():
            lo, hi = measure["in_epoch_range"]
            assert all(lo <= v <= hi for v in measure["later_values"])
        report["agreement"] = agreement(
            a[1]["raw_paths"], b[1]["raw_paths"], a[1]["table_paths"], b[1]["table_paths"],
        )
        assert ref.histories(a[1]["query"], a[1]["table_paths"]) == ref.histories(b[1]["query"], b[1]["table_paths"])
        report["agreement"].update({
            "visible_true_frames": len(a[1]["raw_paths"]),
            "terminal_positions": 35,
            "neighbor_pairs": 36,
            "changes": sum(sum(v) for v in truth["neighbor_changes"].values()),
        })
        report["ablations"], cases = ablate(a, truth)
        cases.update(template=a[0], gaussian=b[0])
        if args.refresh:
            SCRIPT.write_text(oracle())
            SCRIPT.chmod(0o755)
            GT.write_text(json.dumps(truth, indent=2) + "\n")
        assert SCRIPT.read_text() == oracle() and json.loads(GT.read_text()) == truth
        report["local_test_sh"] = grade(tmp, truth, cases)
        report["versions"] = {
            "python": sys.version.split()[0], "opencv": cv2.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "imageio_ffmpeg": imageio_ffmpeg.__version__,
        }
        output = json.dumps(report, indent=2) + "\n"
        if args.refresh:
            AUDIT.write_text(output)
        print(output, end="")


if __name__ == "__main__":
    main()
