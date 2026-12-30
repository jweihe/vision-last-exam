#!/usr/bin/env python3
"""Estimate chronology, oblique pinhole camera intrinsics, blackout durations and tagged trajectories from public pixels."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

SIDE = 304
CENTER = (SIDE - 1) / 2
F_CAM = 270.0
GAPS = range(5, 17)
BOUND0 = 68
BOUND_SEAM = 56
FFT_SIZE = 448
SCALE_DELTAS = (0.988, 1.000, 1.012)


def symmetry(code):
    reflection = np.diag([-1, 1]) if code >= 4 else np.eye(2, dtype=int)
    return reflection @ np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), code % 4)


D4 = [symmetry(k) for k in range(8)]


def d4_mat3(code):
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = D4[code].T.astype(np.float64)
    return out


def warp(image, code):
    return np.ascontiguousarray(np.rot90(np.fliplr(image) if code >= 4 else image, code % 4))


def proj_pts(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def intrinsic_rectify_H(log_sc, tx_t, ty_t, rel_code, f_cam=None):
    """Pinhole rectification from clip coordinates around (151.5, 151.5) onto the anchor-oriented horizontal table plane
    up to pure 2D Euclidean translation, decoupling camera pan (cx, cy) from projective keystone distortion."""
    if f_cam is None:
        f_cam = F_CAM
    phi = float(np.hypot(tx_t, ty_t))
    c_p, s_p = (tx_t / phi, ty_t / phi) if phi > 1e-10 else (1.0, 0.0)
    phi_c = min(phi, 0.65)
    sc = np.exp(log_sc)
    T_c = np.array([[sc, 0, -sc * CENTER], [0, sc, -sc * CENTER], [0, 0, 1.0]])
    Rz_psi = np.array([[c_p, -s_p, 0], [s_p, c_p, 0], [0, 0, 1.0]])
    P_tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(phi_c), 0.0], [0.0, np.sin(phi_c) / f_cam, 1.0]])
    T_out = np.array([[1.0, 0, CENTER], [0, 1.0, CENTER], [0, 0, 1.0]])
    H_fwd = T_out @ d4_mat3(rel_code) @ Rz_psi.T @ P_tilt @ Rz_psi @ T_c
    H_inv = np.linalg.inv(H_fwd)
    return H_inv / H_inv[2, 2]


def peaks(score, threshold, offset, min_sep=9):
    y, x = np.where((score == cv2.dilate(score, np.ones((15, 15), np.uint8))) & (score > threshold))
    keep = (y >= 1) & (y < score.shape[0] - 1) & (x >= 1) & (x < score.shape[1] - 1)
    y, x = y[keep], x[keep]
    z = score[y, x]

    def refine(a, b):
        return 0.5 * (a - b) / (a + b - 2 * z - 1e-7)

    points = np.c_[x + refine(score[y, x - 1], score[y, x + 1]),
                   y + refine(score[y - 1, x], score[y + 1, x])] + offset
    if len(points) > 1:
        pairs = cKDTree(points).query_pairs(min_sep, output_type="ndarray")
        if len(pairs):
            i, j = pairs.T
            points = np.delete(points, np.where(z[i] < z[j], i, j), axis=0)
    return points


def gaussian(green):
    field = cv2.GaussianBlur(green.astype(np.float32), (0, 0), 2.6)
    return peaks(field, 85, [0, 0])


cv2.setNumThreads(1)
if hasattr(cv2, "ipp"):
    cv2.ipp.setUseIPP(False)


def frames(path):
    import shutil as _shutil
    import subprocess as _sp
    try:
        import imageio_ffmpeg as _iio
        exe = _iio.get_ffmpeg_exe()
    except Exception:
        exe = _shutil.which("ffmpeg")
    if exe:
        raw = _sp.check_output([
            exe, "-v", "error", "-threads", "1", "-flags", "+bitexact",
            "-i", str(path),
            "-sws_flags", "+bitexact+accurate_rnd+full_chroma_int",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ])
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, SIDE, SIDE, 3)
        for k in range(len(arr)):
            yield arr[k, :, :, 1].copy()
        return
    reader = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            yield frame[:, :, 1].copy()
    finally:
        reader.release()


def first_shell_spacing(pts_list):
    """Estimate isotropic local pixel spacing of the first coordination shell by Gaussian KDE."""
    all_d = []
    for pts in pts_list:
        inside = pts[np.minimum(pts, SIDE - 1 - pts).min(axis=1) > 18]
        if len(inside) >= 20:
            d, _ = cKDTree(inside).query(inside, k=7)
            all_d.append(d[:, 1:7].ravel())
    arr = np.concatenate(all_d)
    d_med = float(np.median(arr))
    sub = arr[(arr > 0.78 * d_med) & (arr < 1.18 * d_med)]
    grid = np.linspace(0.84 * d_med, 1.12 * d_med, 400)
    kde = np.exp(-0.5 * ((grid[:, None] - sub[None, :]) / (0.018 * d_med)) ** 2).sum(axis=1)
    return float(grid[int(np.argmax(kde))])


def disk_features(frame, pts_disp, scale_rho=1.0, raw_pts=None):
    """Scale-, D4-, and linear-exposure-invariant radial per-grain descriptors strictly inside the true camera FOV."""
    if raw_pts is not None:
        valid_mask = np.minimum(raw_pts, SIDE - 1 - raw_pts).min(axis=1) > 14.0
    else:
        valid_mask = np.minimum(pts_disp, SIDE - 1 - pts_disp).min(axis=1) > 12.5 * scale_rho
    feats = np.zeros((len(pts_disp), 3), np.float32)
    if frame is not None:
        f32 = frame.astype(np.float32)
        rad = int(np.ceil(12.0 * scale_rho))
        yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        rr = np.sqrt(xx * xx + yy * yy) / scale_rho
        r0, r1, r2 = 3.89, 7.54, 11.19
        m0 = (rr <= r0).astype(np.float32)
        m0 /= m0.sum()
        m1 = ((rr > r0) & (rr <= r1)).astype(np.float32)
        m1 /= m1.sum()
        m2 = ((rr > r1) & (rr <= r2)).astype(np.float32)
        m2 /= m2.sum()
        sz = 2 * rad + 1
        vals = []
        for idx in np.where(valid_mask)[0]:
            patch = cv2.getRectSubPix(f32, (sz, sz), (float(pts_disp[idx, 0]), float(pts_disp[idx, 1])))
            vals.append((
                idx,
                float((patch * m0).sum() - (patch * m1).sum()),
                float((patch * m1).sum() - (patch * m2).sum()),
            ))
        if vals:
            idxs = [v[0] for v in vals]
            a1 = np.array([v[1] for v in vals], np.float32)
            a2 = np.array([v[2] for v in vals], np.float32)
            feats[idxs, 0] = (a1 - np.median(a1)) / (np.std(a1) + 1e-5)
            feats[idxs, 1] = (a2 - np.median(a2)) / (np.std(a2) + 1e-5)
    if len(pts_disp) >= 6:
        d, _ = cKDTree(pts_disp).query(pts_disp, k=5)
        sp_loc = d[:, 1:5].mean(axis=1) / scale_rho
        sp_in = sp_loc[valid_mask] if valid_mask.any() else sp_loc
        feats[valid_mask, 2] = np.clip((sp_in - np.median(sp_in)) / (np.std(sp_in) + 1e-5), -2.5, 2.5)
    return np.clip(feats, -2.5, 2.5)


def endpoint_scaled(seq, sc_unit=1.0):
    """Four-frame linear velocity toward the blackout interval with local Delaunay regularization."""
    x = seq[0]
    pts = [x]
    for candidates in seq[1:4]:
        pts.append(candidates[cKDTree(candidates).query(pts[-1])[1]])
    v = (1.5 * pts[0] + 0.5 * pts[1] - 0.5 * pts[2] - 1.5 * pts[3]) / 5.0
    ptr, j = Delaunay(x).vertex_neighbor_vertices
    i = np.repeat(np.arange(len(x)), np.diff(ptr))
    valid = (np.linalg.norm(x[i] - x[j], axis=1) < 32.0 * sc_unit) & (np.linalg.norm(v[j], axis=1) < 6.0 * sc_unit)
    i, j = i[valid], j[valid]
    local = np.zeros_like(v)
    np.add.at(local, i, v[j])
    count = np.bincount(i, minlength=len(v))[:, None]
    v = np.where(np.linalg.norm(v, axis=1, keepdims=True) < 6.0 * sc_unit, v, 0.0)
    return x, (6.0 * v + local) / (6.0 + count)


def multi_fields(p, feat, gray_w=0.48):
    """Deposit unit occupancy + radially symmetric per-grain defect signatures at subpixel coordinates."""
    weights = [np.ones(len(p), np.float32), gray_w * feat[:, 0], gray_w * feat[:, 1], 0.38 * feat[:, 2]]
    fields = np.empty((4, FFT_SIZE, FFT_SIZE), np.float32)
    q = p + (FFT_SIZE - SIDE) // 2
    valid = (q[:, 0] >= 1) & (q[:, 0] < FFT_SIZE - 2) & (q[:, 1] >= 1) & (q[:, 1] < FFT_SIZE - 2)
    q = q[valid]
    x, y = q.astype(int).T
    fx, fy = (q - np.c_[x, y]).T
    for c_idx, w_all in enumerate(weights):
        w = w_all[valid]
        field = np.zeros((FFT_SIZE, FFT_SIZE), np.float32)
        for ix, wx in ((x, 1 - fx), (x + 1, fx)):
            for iy, wy in ((y, 1 - fy), (y + 1, fy)):
                np.add.at(field, (iy, ix), w * wx * wy)
        field = cv2.GaussianBlur(field, (15, 15), 1.6)
        fields[c_idx] = field / (cv2.norm(field) + 1e-8)
    return fields


def multi_spectrum(p, feat, gray_w=0.48):
    return np.fft.rfft2(multi_fields(p, feat, gray_w=gray_w))


def subpixel_corr_peak(corr):
    """Parabolic subpixel peak value, floating-point shift, and second-best non-adjacent peak on [-BOUND_SEAM, BOUND_SEAM]^2."""
    flat = corr.ravel()
    idx1 = int(flat.argmax())
    dy_i, dx_i = divmod(idx1, corr.shape[1])
    c0 = float(flat[idx1])
    ddx, ddy, bonus = 0.0, 0.0, 0.0
    if 0 < dx_i < corr.shape[1] - 1:
        cm, cp = float(corr[dy_i, dx_i - 1]), float(corr[dy_i, dx_i + 1])
        den = 2.0 * c0 - cm - cp
        if den > 1e-8:
            ddx = float(np.clip(0.5 * (cp - cm) / den, -0.5, 0.5))
            bonus += 0.5 * ddx * (cp - cm)
    if 0 < dy_i < corr.shape[0] - 1:
        cm, cp = float(corr[dy_i - 1, dx_i]), float(corr[dy_i + 1, dx_i])
        den = 2.0 * c0 - cm - cp
        if den > 1e-8:
            ddy = float(np.clip(0.5 * (cp - cm) / den, -0.5, 0.5))
            bonus += 0.5 * ddy * (cp - cm)
    masked = corr.copy()
    masked[max(0, dy_i - 1) : min(corr.shape[0], dy_i + 2), max(0, dx_i - 1) : min(corr.shape[1], dx_i + 2)] = -1.0
    sec_v = float(masked.max())
    sh = np.array([float(dx_i - BOUND_SEAM) + ddx, float(dy_i - BOUND_SEAM) + ddy])
    return c0 + bonus, sh, sec_v


def score_seam_constellation(xa, va, fa, xb, vb, fb, sc_unit, offs_s):
    """Locate 2D translation via 4-channel FFT cross-correlation, then score interior co-visible
    1-to-1 grain-constellation Gaussian overlap across all 12 candidate blackout gaps."""
    fft_scores = np.empty(len(GAPS), dtype=np.float64)
    fft_shifts = []
    sec_peaks = []
    for gi, gc in enumerate(GAPS):
        hc = (gc + 1) / 2.0
        spa = multi_spectrum(xa + hc * va, fa, gray_w=0.20)
        spb = multi_spectrum(xb + hc * vb, fb, gray_w=0.20)
        corr = np.fft.irfft2((spa * spb.conj()).sum(0), s=(FFT_SIZE, FFT_SIZE))[offs_s][:, offs_s]
        top_v, sh_sub, sec_v = subpixel_corr_peak(corr)
        fft_scores[gi] = top_v
        fft_shifts.append(sh_sub)
        sec_peaks.append(sec_v)

    w0 = int(np.argmax(fft_scores))
    h0 = (GAPS[w0] + 1) / 2.0
    sh0 = fft_shifts[w0]
    d12 = cdist((xb + sh0) + h0 * vb, xa + h0 * va)
    ri, ci = linear_sum_assignment(d12)
    in_a = np.minimum(xa[ci], SIDE - 1 - xa[ci]).min(axis=1) > 14.0
    in_b = np.minimum(xb[ri], SIDE - 1 - xb[ri]).min(axis=1) > 14.0
    kp = (d12[ri, ci] < 3.6 * sc_unit) & in_a & in_b
    if kp.sum() < 25:
        return fft_scores, fft_shifts, sec_peaks

    cik, rik = ci[kp], ri[kp]
    sig2 = (1.35 * sc_unit) ** 2
    comb_scores = np.empty(len(GAPS), dtype=np.float64)
    ref_shifts = []
    for gi, gc in enumerate(GAPS):
        hc = (gc + 1) / 2.0
        da = xa[cik] + hc * va[cik]
        db = xb[rik] + hc * vb[rik]
        raw_d = da - db
        med_sh = np.median(raw_d, axis=0)
        inl = np.linalg.norm(raw_d - med_sh, axis=1) < 3.2 * sc_unit
        sh_g = np.mean(raw_d[inl], axis=0) if inl.sum() >= 15 else med_sh
        sq_err = np.sum((da - (db + sh_g)) ** 2, axis=1)
        ker_score = float(np.mean(np.exp(-0.5 * sq_err / sig2)))
        comb_scores[gi] = 0.35 * fft_scores[gi] + 1.65 * ker_score
        ref_shifts.append(sh_g)
    return comb_scores, ref_shifts, sec_peaks


def track_cohort_in_clip(seq, seed_indices, sc_unit=1.0, max_win=9):
    """Track an endpoint grain cohort backward or forward up to max_win frames via strict mutual nearest neighbors."""
    m_max = min(len(seq), max_win)
    alive = np.ones(len(seed_indices), dtype=bool)
    cur_idx = seed_indices.copy()
    pts = [seq[0][cur_idx]]
    for k in range(1, m_max):
        cand = seq[k]
        prev_all = seq[k - 1]
        d_fwd, idx_fwd = cKDTree(cand).query(prev_all[cur_idx])
        _, idx_bwd = cKDTree(prev_all).query(cand)
        mut = (idx_bwd[idx_fwd] == cur_idx) & (d_fwd < 5.2 * sc_unit)
        alive &= mut
        cur_idx = idx_fwd
        pts.append(cand[cur_idx])
    return np.stack(pts, axis=0), alive


def fit_cohort_deviatoric(Pin, X_ref):
    """Fit 1st- and 2nd-order temporal derivatives of the 2-component traceless symmetric pure-shear tensor
    e(J) = [J_xx - J_yy, J_xy + J_yx]^T on a fixed co-visible grain cohort."""
    m_max = len(Pin)
    pinv_X = np.linalg.pinv(X_ref)
    es = np.empty((m_max, 2), dtype=np.float64)
    P0_c = Pin[0] - Pin[0].mean(0)
    for k in range(m_max):
        JT = pinv_X @ ((Pin[k] - Pin[k].mean(0)) - P0_c)
        es[k] = [JT[0, 0] - JT[1, 1], JT[1, 0] + JT[0, 1]]
    ref_dir = es[min(3, m_max - 1)] - es[0]
    m_use = m_max
    if np.linalg.norm(ref_dir) > 1e-4:
        for k in range(2, m_max - 1):
            if np.dot(es[k + 1] - es[k - 1], ref_dir) < 0.0:
                m_use = k + 1
                break
    ks = np.arange(m_use, dtype=np.float64)
    if m_use >= 8:
        A = np.c_[np.ones(m_use), -ks, 0.5 * ks * ks]
        _, ve2, ae2 = np.linalg.pinv(A) @ es[:m_use]
    else:
        ve2 = np.zeros(2, dtype=np.float64)
        ae2 = np.zeros(2, dtype=np.float64)
    m_lin = min(m_use, 5)
    ks_l = np.arange(m_lin, dtype=np.float64)
    _, ve1 = np.linalg.pinv(np.c_[np.ones(m_lin), -ks_l]) @ es[:m_lin]
    if m_use < 8:
        ve2 = ve1
    return ve1, ve2, ae2


def internal_clip_deviatoric(seq_oriented, sc_unit):
    """Estimate internal 1st/2nd-order pure-shear kinematics strictly within one clip prior to cross-seam pairing."""
    x0 = seq_oriented[0]
    in_r = np.where(np.linalg.norm(x0 - CENTER, axis=1) < 146.0)[0]
    if len(in_r) < 25:
        in_r = np.arange(len(x0))
    P_all, alive = track_cohort_in_clip(seq_oriented, in_r, sc_unit, max_win=9)
    if alive.sum() < 20:
        return np.zeros(2), np.zeros(2), np.zeros(2), x0.mean(0), 60.0
    P = P_all[:, alive, :]
    mu = P[0].mean(0)
    X = P[0] - mu
    rad_rms = float(np.sqrt(np.mean(np.sum(X ** 2, axis=1)) / 2.0))
    ve1, ve2, ae2 = fit_cohort_deviatoric(P, X)
    return ve1, ve2, ae2, mu, rad_rms


def score_seam_matched_hermite(sA, sB, fa, fb, sc_unit, offs_s):
    """Two-point 2nd-order Obrechkoff-Hermite pure-shear + matched-cohort constellation bridging across blackouts."""
    xa, va_4 = endpoint_scaled(sA[::-1], sc_unit)
    xb, vb_4 = endpoint_scaled(sB, sc_unit)
    ve1A_0, _, ae2A_0, muA_0, radA = internal_clip_deviatoric(sA[::-1], sc_unit)
    ve1B_0, _, ae2B_0, muB_0, radB = internal_clip_deviatoric(sB, sc_unit)
    rad0 = 0.5 * (radA + radB)
    u0 = ve1A_0 - ve1B_0
    uh0 = u0 / (np.linalg.norm(u0) + 1e-12)
    aA0 = rad0 * float(np.dot(ae2A_0, uh0))
    aB0 = rad0 * float(np.dot(ae2B_0, -uh0))
    am0 = 0.5 * (aA0 + aB0)
    if aA0 > -0.004 and aB0 > -0.004 and am0 > 0.015:
        aeff0 = float(np.sqrt(aA0 * aB0)) if (aA0 > 0.004 and aB0 > 0.004) else 0.85 * am0
        w0_acc = float(np.clip((aeff0 - 0.014) / 0.009, 0.0, 1.0))
        aeA_i = (w0_acc * aeff0 / rad0) * uh0
        aeB_i = -(w0_acc * aeff0 / rad0) * uh0
    else:
        aeA_i = np.zeros(2, dtype=np.float64)
        aeB_i = np.zeros(2, dtype=np.float64)
    EA0 = np.array([[0.5 * aeA_i[0], 0.5 * aeA_i[1]], [0.5 * aeA_i[1], -0.5 * aeA_i[0]]])
    EB0 = np.array([[0.5 * aeB_i[0], 0.5 * aeB_i[1]], [0.5 * aeB_i[1], -0.5 * aeB_i[0]]])
    aa0 = (xa - muA_0) @ EA0
    ab0 = (xb - muB_0) @ EB0
    va0 = va_4 + 1.5 * aa0
    vb0 = vb_4 + 1.5 * ab0

    fft_scores = np.empty(len(GAPS), dtype=np.float64)
    fft_shifts, sec_peaks = [], []
    for gi, gc in enumerate(GAPS):
        hc = (gc + 1) / 2.0
        pa_h = xa + hc * va0 + 0.295 * (hc ** 2) * aa0
        pb_h = xb + hc * vb0 + 0.295 * (hc ** 2) * ab0
        spa = multi_spectrum(pa_h, fa, gray_w=0.28)
        spb = multi_spectrum(pb_h, fb, gray_w=0.28)
        corr = np.fft.irfft2((spa * spb.conj()).sum(0), s=(FFT_SIZE, FFT_SIZE))[offs_s][:, offs_s]
        top_v, sh_sub, sec_v = subpixel_corr_peak(corr)
        fft_scores[gi] = top_v
        fft_shifts.append(sh_sub)
        sec_peaks.append(sec_v)

    w0 = int(np.argmax(fft_scores))
    h0 = (GAPS[w0] + 1) / 2.0
    sh0 = fft_shifts[w0]
    pa_w0 = xa + h0 * va0 + 0.295 * (h0 ** 2) * aa0
    pb_w0 = (xb + sh0) + h0 * vb0 + 0.295 * (h0 ** 2) * ab0
    d12 = cdist(pb_w0, pa_w0)
    ri, ci = linear_sum_assignment(np.minimum(d12, 4.5 * sc_unit))
    d_matched = d12[ri, ci]
    in_rad = (np.linalg.norm(xa[ci] - CENTER, axis=1) < 146.0) & (np.linalg.norm(xb[ri] - CENTER, axis=1) < 146.0)
    kp = (d_matched < min(2.6 * sc_unit, float(np.median(d_matched)) + 1.8 * sc_unit)) & in_rad
    if kp.sum() < 18:
        kp = d_matched < min(2.8 * sc_unit, float(np.median(d_matched)) + 2.0 * sc_unit)
    cik, rik = ci[kp], ri[kp]

    zero_acc = (xa.mean(0), np.zeros((2, 2)), xb.mean(0), np.zeros((2, 2)))
    if len(cik) < 18:
        return fft_scores, fft_shifts, sec_peaks, zero_acc

    PA_all, alive_A = track_cohort_in_clip(sA[::-1], cik, sc_unit, max_win=9)
    PB_all, alive_B = track_cohort_in_clip(sB, rik, sc_unit, max_win=9)
    both = alive_A & alive_B
    if both.sum() < 18:
        return fft_scores, fft_shifts, sec_peaks, zero_acc

    PA, PB = PA_all[:, both, :], PB_all[:, both, :]
    cik_b, rik_b = cik[both], rik[both]
    X_ref = PA[0] - PA[0].mean(0)
    rad_rms = float(np.sqrt(np.mean(np.sum(X_ref ** 2, axis=1)) / 2.0))
    ve1_A, ve2_A, ae2_A = fit_cohort_deviatoric(PA, X_ref)
    ve1_B, ve2_B, ae2_B = fit_cohort_deviatoric(PB, X_ref)

    u_dir = ve1_A - ve1_B
    u_hat = u_dir / (np.linalg.norm(u_dir) + 1e-12)
    aA_px = rad_rms * float(np.dot(ae2_A, u_hat))
    aB_px = rad_rms * float(np.dot(ae2_B, -u_hat))
    a_mean_px = 0.5 * (aA_px + aB_px)
    if aA_px > -0.004 and aB_px > -0.004 and a_mean_px > 0.015:
        a_eff_px = float(np.sqrt(aA_px * aB_px)) if (aA_px > 0.004 and aB_px > 0.004) else 0.85 * a_mean_px
        w_acc = float(np.clip((a_eff_px - 0.014) / 0.009, 0.0, 1.0))
        ae_A = (w_acc * a_eff_px / rad_rms) * u_hat
        ae_B = -(w_acc * a_eff_px / rad_rms) * u_hat
    else:
        w_acc = 0.0
        ae_A = np.zeros(2, dtype=np.float64)
        ae_B = np.zeros(2, dtype=np.float64)
    ve_A = (1.0 - w_acc) * ve1_A + w_acc * ve2_A
    ve_B = (1.0 - w_acc) * ve1_B + w_acc * ve2_B

    JT_ab = np.linalg.pinv(X_ref) @ ((PB[0] - PB[0].mean(0)) - X_ref)
    e_AB = np.array([JT_ab[0, 0] - JT_ab[1, 1], JT_ab[1, 0] + JT_ab[0, 1]])

    EA_2 = np.array([[0.5 * ae_A[0], 0.5 * ae_A[1]], [0.5 * ae_A[1], -0.5 * ae_A[0]]])
    EB_2 = np.array([[0.5 * ae_B[0], 0.5 * ae_B[1]], [0.5 * ae_B[1], -0.5 * ae_B[0]]])
    mu_A, mu_B = xa[cik_b].mean(0), xb[rik_b].mean(0)
    aa_dev = (xa[cik_b] - mu_A) @ EA_2
    ab_dev = (xb[rik_b] - mu_B) @ EB_2
    va_c = va_4[cik_b] + 1.5 * aa_dev
    vb_c = vb_4[rik_b] + 1.5 * ab_dev

    sig2_dev = (0.42 * sc_unit) ** 2
    comb_scores = np.empty(len(GAPS), dtype=np.float64)
    ref_shifts = []
    v_diff = ve_A - ve_B
    a_diff = ae_A - ae_B
    for gi, gc in enumerate(GAPS):
        hc = (gc + 1) / 2.0
        sig2_ker = (1.25 * sc_unit) ** 2 + ((0.24 * sc_unit) ** 2) * hc
        da = xa[cik_b] + hc * va_c + 0.295 * (hc ** 2) * aa_dev
        db = xb[rik_b] + hc * vb_c + 0.295 * (hc ** 2) * ab_dev
        raw_d = da - db
        med_sh = np.median(raw_d, axis=0)
        inl = np.linalg.norm(raw_d - med_sh, axis=1) < 3.2 * sc_unit
        sh_g = np.mean(raw_d[inl], axis=0) if inl.sum() >= 15 else med_sh
        ker_sc = float(np.mean(np.exp(-0.5 * np.sum((da - (db + sh_g)) ** 2, axis=1) / sig2_ker)))
        slope_h = float(np.dot(v_diff + 0.590 * hc * a_diff, v_diff))
        if slope_h <= 0.15 * float(np.dot(v_diff, v_diff)):
            dev_sc = 0.0
        else:
            e_res = e_AB - (hc * v_diff + 0.295 * (hc ** 2) * a_diff)
            dev_sc = float(np.exp(-0.5 * (rad_rms ** 2 * float(np.sum(e_res ** 2))) / sig2_dev))
        comb_scores[gi] = 0.12 * fft_scores[gi] + 0.28 * ker_sc + 1.60 * dev_sc
        ref_shifts.append(sh_g)
    return comb_scores, ref_shifts, [0.12 * sv for sv in sec_peaks], (mu_A, EA_2, mu_B, EB_2)


@dataclass
class Join:
    score: float
    gap: int
    orientation: int
    shift: tuple
    scale: float
    gap_margin: float
    tolerance_margin: float
    pose_margin: float


def orderings(anchor, edges):
    """Top two simple anchored length-12 paths by exact bitmask dynamic programming."""
    names = sorted({b for _, b in edges} - {anchor})
    m = len(names)
    w = np.full((m, m), -1e9, dtype=np.float64)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                w[i, j] = edges[a, b].score
    w0 = np.array([edges[anchor, b].score for b in names], dtype=np.float64)

    cur_masks = np.array([1 << i for i in range(m)], dtype=np.int32)
    s1 = np.full((m, m), -1e9, dtype=np.float64)
    s2 = np.full((m, m), -1e9, dtype=np.float64)
    for i in range(m):
        s1[i, i] = w0[i]
    layers = [(cur_masks, None, None)]

    for step in range(2, 12):
        all_m = np.arange(1 << m, dtype=np.int32)
        pop = np.zeros(1 << m, dtype=np.int32)
        for bit in range(m):
            pop += (all_m >> bit) & 1
        next_masks = all_m[pop == step]
        idx_of = np.full(1 << m, -1, dtype=np.int32)
        idx_of[cur_masks] = np.arange(len(cur_masks), dtype=np.int32)

        n_next = len(next_masks)
        ns1 = np.full((n_next, m), -1e9, dtype=np.float64)
        ns2 = np.full((n_next, m), -1e9, dtype=np.float64)
        bp1 = np.full((n_next, m, 2), -1, dtype=np.int32)
        bp2 = np.full((n_next, m, 2), -1, dtype=np.int32)

        for nxt in range(m):
            bit = 1 << nxt
            has = np.flatnonzero(next_masks & bit)
            prev_idx = idx_of[next_masks[has] ^ bit]
            c0 = s1[prev_idx] + w[:, nxt][None, :]
            c1 = s2[prev_idx] + w[:, nxt][None, :]
            c0[:, nxt] = -1e9
            c1[:, nxt] = -1e9
            both = np.concatenate([c0, c1], axis=1)
            top2 = np.argpartition(both, -2, axis=1)[:, -2:]
            v_a = both[np.arange(len(has)), top2[:, 0]]
            v_b = both[np.arange(len(has)), top2[:, 1]]
            swap = v_b > v_a
            k1 = np.where(swap, top2[:, 1], top2[:, 0])
            k2 = np.where(swap, top2[:, 0], top2[:, 1])
            ns1[has, nxt] = both[np.arange(len(has)), k1]
            ns2[has, nxt] = both[np.arange(len(has)), k2]
            bp1[has, nxt, 0] = k1 % m
            bp1[has, nxt, 1] = k1 // m
            bp2[has, nxt, 0] = k2 % m
            bp2[has, nxt, 1] = k2 // m

        layers.append((next_masks, bp1, bp2))
        cur_masks, s1, s2 = next_masks, ns1, ns2

    cands = []
    for r in range(len(cur_masks)):
        for last in range(m):
            if s1[r, last] > -1e8:
                cands.append((float(s1[r, last]), r, last, 0))
            if s2[r, last] > -1e8:
                cands.append((float(s2[r, last]), r, last, 1))
    cands.sort(key=lambda z: z[0], reverse=True)

    out = []
    for score, r, node, rk in cands[:2]:
        mask_val = int(cur_masks[r])
        seq = [names[node]]
        for step_idx in range(len(layers) - 1, 0, -1):
            l_masks, l_bp1, l_bp2 = layers[step_idx]
            row_i = int(np.searchsorted(l_masks, mask_val))
            bp = l_bp1[row_i, node] if rk == 0 else l_bp2[row_i, node]
            prev_node, prev_rk = int(bp[0]), int(bp[1])
            mask_val ^= 1 << node
            node, rk = prev_node, prev_rk
            seq.append(names[node])
        out.append((score, [anchor, *seq[::-1]]))
    return out


def opposite_angles(paths, i, j):
    """Sum of the two largest angles, one on each side of the candidate edge."""
    u, v = paths[:, i, None] - paths, paths[:, j, None] - paths
    cross = u[:, :, 0] * v[:, :, 1] - u[:, :, 1] * v[:, :, 0]
    dot = (u * v).sum(axis=2)
    angles = np.degrees(np.arctan2(np.abs(cross), dot))
    angles[:, [i, j]] = 0
    return np.where(cross >= 0, angles, 0).max(1) + np.where(cross <= 0, angles, 0).max(1)


def histories(query, table_paths, margin=13):
    tags = list(query["seeds"])
    words = {}
    for key, pair in query["pairs"].items():
        i, j = map(tags.index, pair)
        angle = opposite_angles(table_paths, i, j)
        states = angle[np.abs(angle - 180) >= margin] < 180
        words[key] = "".join(
            "+" if bit else "-"
            for bit in states[:1].tolist() + states[1:][np.diff(states)].tolist()
        )
    return words


def answer(query, table_paths, terminal_xy, order, gaps):
    words = histories(query, table_paths)
    snapped = (8 * np.floor(terminal_xy / 8.0 + 0.5)).astype(int)
    return {
        "ordered_clips": order,
        "gap_frames": gaps,
        "terminal_positions": dict(zip(query["seeds"], snapped.tolist())),
        "neighbor_changes": {
            key: [word.count("-+"), word.count("+-")] for key, word in words.items()
        },
    }


def track_rectified(
    seeds_arr, ord_pred, t_pts, rw_pts, pred_gaps, seam_shifts, sc_unit,
    greedy=False, static=False, seam_accels=None,
):
    """Track all 35 tagged grains simultaneously on rectified table-plane clouds and raw clip coordinates."""
    t_paths, raw_paths, tr_margins, tr_steps = [], [], [], []
    for ki, name in enumerate(ord_pred):
        seq_t = t_pts[name]
        seq_rw = rw_pts[name]
        for ji, pts_t in enumerate(seq_t):
            if not t_paths:
                d = cdist(seeds_arr.astype(np.float64), pts_t)
            elif ji:
                d = cdist(t_paths[-1], pts_t)
            elif static:
                d = cdist(t_paths[-1], pts_t + seam_shifts[ki - 1])
            else:
                prev_n = ord_pred[ki - 1]
                ae, uv = endpoint_scaled(t_pts[prev_n][::-1], sc_unit)
                bb, vv = endpoint_scaled(seq_t, sc_unit)
                hm = (pred_gaps[ki - 1] + 1) / 2.0
                if seam_accels is not None:
                    mu_A, EA_2, mu_B, EB_2 = seam_accels[ki - 1]
                    aa_all = (ae - mu_A) @ EA_2
                    ab_all = (bb - mu_B) @ EB_2
                    pred_a = ae + hm * (uv + 1.5 * aa_all) + 0.295 * (hm ** 2) * aa_all
                    pred_b = bb + seam_shifts[ki - 1] + hm * (vv + 1.5 * ab_all) + 0.295 * (hm ** 2) * ab_all
                    d = cdist(pred_a[indices], pred_b)
                else:
                    d = cdist((ae + hm * uv)[indices], bb + seam_shifts[ki - 1] + hm * vv)
            indices = d.argmin(axis=1) if greedy else linear_sum_assignment(d)[1]
            rows = np.arange(len(indices))
            cost = d[rows, indices]
            d[rows, indices] = np.inf
            tr_margins.append(d.min(1) - cost)
            tr_steps.append(cost)
            t_paths.append(pts_t[indices])
            raw_paths.append(seq_rw[ji][indices])
    return np.array(t_paths), np.array(raw_paths), np.array(tr_margins), np.array(tr_steps)


def reconstruct(assets, detector="template"):
    query = json.loads((assets / "queries.json").read_text(encoding="utf-8"))
    anchor = query["anchor"]
    seeds_arr = np.array(list(query["seeds"].values()), dtype=np.float32)
    all_frames = {p.stem: list(frames(p)) for p in sorted(assets.glob("clip_*.mp4"))}
    anchor_f0 = all_frames[anchor][0]

    d_anc0 = first_shell_spacing([peaks(cv2.GaussianBlur(anchor_f0.astype(np.float32), (0, 0), 3.4), 82, [0, 0], min_sep=10)])
    sc_unit = d_anc0 / 17.0
    rad_t = max(11, int(round(11.0 * sc_unit)))
    sz_t = 2 * rad_t + 1
    min_sep_d = max(10, int(round(10.5 * sc_unit)))
    sig_g = 3.1 * sc_unit
    spots_anc = peaks(cv2.GaussianBlur(anchor_f0.astype(np.float32), (0, 0), sig_g), 80, [0, 0], min_sep=min_sep_d)
    bias_vec_anc = np.median(spots_anc[cdist(seeds_arr, spots_anc).argmin(1)] - seeds_arr, axis=0)
    bias_mag = float(np.linalg.norm(bias_vec_anc))
    base_tmpl = np.mean([cv2.getRectSubPix(anchor_f0, (sz_t, sz_t), tuple(p)) for p in seeds_arr], axis=0).astype(np.float32)
    base_tmpl_u8 = np.clip(np.rint(base_tmpl), 0, 255).astype(np.uint8)

    # Stage 0: 3-parameter coordination-shell pre-rectification across all 14 clips
    H_rects, shell_p3, shell_bonds, rough_counts = {}, {}, {}, {}
    for k, seq_f in all_frames.items():
        rough = [peaks(cv2.GaussianBlur(fr.astype(np.float32), (0, 0), 3.3), 78, [0, 0], min_sep=9) for fr in seq_f]
        rough_counts[k] = [len(p) for p in rough]
        pi_l, pj_l = [], []
        for pts in rough:
            ins = np.where(np.minimum(pts, SIDE - 1 - pts).min(1) > 22)[0]
            if len(ins) < 15:
                continue
            d, idx = cKDTree(pts).query(pts[ins], k=7)
            ml = np.median(d[:, 1:7], axis=1)
            for ri, si in enumerate(ins):
                for cj in range(1, 7):
                    if 0.76 * ml[ri] < d[ri, cj] < 1.20 * ml[ri]:
                        pi_l.append(pts[si])
                        pj_l.append(pts[idx[ri, cj]])
        Pi, Pj = np.array(pi_l, np.float64), np.array(pj_l, np.float64)
        if len(Pi) > 1200:
            idx_s = np.linspace(0, len(Pi) - 1, 1200, dtype=int)
            shell_bonds[k] = (Pi[idx_s], Pj[idx_s])
        else:
            shell_bonds[k] = (Pi, Pj)
        if k == anchor:
            H_rects[k] = np.eye(3, dtype=np.float64)
            sol_anc = least_squares(
                lambda th: np.linalg.norm(
                    proj_pts(intrinsic_rectify_H(th[0], th[1], th[2], 0), shell_bonds[k][1])
                    - proj_pts(intrinsic_rectify_H(th[0], th[1], th[2], 0), shell_bonds[k][0]),
                    axis=1,
                ) / d_anc0 - 1.0,
                np.zeros(3, dtype=np.float64),
                bounds=([-0.30, -0.50, -0.50], [0.30, 0.50, 0.50]),
                loss="soft_l1", f_scale=0.06, max_nfev=60,
            )
            shell_p3[k] = sol_anc.x.copy()
        else:
            s0 = float(np.median(np.linalg.norm(Pj - Pi, axis=1))) / d_anc0
            best_sol = None
            for tx0, ty0 in ((0.16, 0.16), (-0.16, 0.16), (0.16, -0.16), (-0.16, -0.16)):
                sol_q = least_squares(
                    lambda th: np.linalg.norm(
                        proj_pts(intrinsic_rectify_H(th[0], th[1], th[2], 0), Pj)
                        - proj_pts(intrinsic_rectify_H(th[0], th[1], th[2], 0), Pi),
                        axis=1,
                    ) / d_anc0 - 1.0,
                    np.array([np.log(s0), tx0, ty0]),
                    bounds=([-0.30, -0.50, -0.50], [0.30, 0.50, 0.50]),
                    loss="soft_l1", f_scale=0.06, max_nfev=60,
                )
                if best_sol is None or sol_q.cost < best_sol.cost:
                    best_sol = sol_q
            shell_p3[k] = best_sol.x.copy()
            H_rects[k] = intrinsic_rectify_H(best_sol.x[0], best_sol.x[1], best_sol.x[2], 0)
    d_shell_ref = float(np.mean(np.linalg.norm(shell_bonds[anchor][1] - shell_bonds[anchor][0], axis=1)))

    # Stage 1: Coarse detection on pre-rectified frames + all-pairs 12-gap x 3-scale x 8-D4 FFT + DP ordering
    rect_pts, h_fr, t_fr = {}, {}, {}
    pad1 = 32
    wsz1 = SIDE + 2 * pad1
    for k, seq_f in all_frames.items():
        Hp = np.array([[1.0, 0, pad1], [0, 1.0, pad1], [0, 0, 1.0]]) @ H_rects[k]
        Hi = np.linalg.inv(Hp)
        yy, xx = np.mgrid[0:wsz1, 0:wsz1].astype(np.float64)
        w = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
        mx = ((Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / w).astype(np.float32)
        my = ((Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / w).astype(np.float32)
        vfov = (mx >= 6) & (mx <= SIDE - 7) & (my >= 6) & (my <= SIDE - 7)
        rfs = [cv2.remap(fr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for fr in seq_f]
        h_fr[k], t_fr[k] = rfs[0], rfs[-1]
        if detector == "template":
            vc = vfov[rad_t : wsz1 - rad_t, rad_t : wsz1 - rad_t]
            best_c = max(
                range(8),
                key=lambda c: float(np.partition(cv2.matchTemplate(rfs[0], warp(base_tmpl_u8, c), cv2.TM_CCOEFF_NORMED)[vc].ravel(), -90)[-90:].mean()),
            )
            patch = warp(base_tmpl_u8, best_c)
            pr_l = []
            for rf in rfs:
                p = peaks(cv2.matchTemplate(rf, patch, cv2.TM_CCOEFF_NORMED), 0.48, [rad_t, rad_t], min_sep=min_sep_d)
                pr = proj_pts(Hi, p)
                kp = (pr[:, 0] >= 7) & (pr[:, 0] <= SIDE - 8) & (pr[:, 1] >= 7) & (pr[:, 1] <= SIDE - 8)
                pr_l.append(p[kp] - pad1)
        else:
            rad_p = rad_t + 1
            step_d = max(5, int(round(6.0 * sc_unit)))
            pr_l = []
            for idx_f, rf in enumerate(rfs):
                p = peaks(cv2.GaussianBlur(rf.astype(np.float32), (0, 0), sig_g), 80, [0, 0], min_sep=min_sep_d)
                pr0 = proj_pts(Hi, p)
                kp = (pr0[:, 0] >= 8) & (pr0[:, 0] <= SIDE - 9) & (pr0[:, 1] >= 8) & (pr0[:, 1] <= SIDE - 9)
                p = p[kp]
                if idx_f == 0:
                    inp = p[(p[:, 0] > 24) & (p[:, 0] < wsz1 - 25) & (p[:, 1] > 24) & (p[:, 1] < wsz1 - 25)]
                    avg = np.mean([cv2.getRectSubPix(rf, (2 * rad_p + 1, 2 * rad_p + 1), tuple(v)) for v in inp.astype(np.float32)], axis=0)
                    dirs = np.array([[1, 0], [0, -1], [-1, 0], [0, 1]])
                    ax = max(
                        dirs,
                        key=lambda u: avg[rad_p - step_d * u[1], rad_p - step_d * u[0]]
                        - float(avg[rad_p + step_d * u[1], rad_p + step_d * u[0]]),
                    )
                    cv_b = bias_mag * ax
                pr_l.append((p - cv_b) - pad1)
        rect_pts[k] = pr_l

    scales_r = {k: first_shell_spacing(rect_pts[k]) / d_anc0 for k in rect_pts}
    metric_0 = {k: [(p - CENTER) / scales_r[k] + CENTER for p in seq] for k, seq in rect_pts.items()}
    names_s = sorted(metric_0)
    n_c = len(names_s)
    heads0 = {k: (*endpoint_scaled(metric_0[k], sc_unit), disk_features(h_fr[k], rect_pts[k][0] + pad1, sc_unit * scales_r[k], rect_pts[k][0])) for k in names_s}
    tails0 = {k: (*endpoint_scaled(metric_0[k][::-1], sc_unit), disk_features(t_fr[k], rect_pts[k][-1] + pad1, sc_unit * scales_r[k], rect_pts[k][-1])) for k in names_s}

    surfaces0 = {(a, b): np.full((len(GAPS), 8, 2), -1.0) for a in names_s for b in names_s if a != b}
    shifts0, scales0 = {}, {}
    offs_f = np.arange(-BOUND0, BOUND0 + 1) % FFT_SIZE
    w_roi = len(offs_f)
    for g_i, gap in enumerate(GAPS):
        h = (gap + 1) / 2.0
        end_sp = np.stack([multi_spectrum(tails0[a][0] + h * tails0[a][1], tails0[a][2]) for a in names_s])
        for b_idx, b in enumerate(names_s):
            xb, vb, fb = heads0[b]
            base_b = (xb + h * vb) - CENTER
            for ds in SCALE_DELTAS:
                sc_b = base_b * ds
                st_sp = np.stack([multi_spectrum(sc_b @ m + CENTER, fb) for m in D4])
                prod = np.einsum("acji,kcji->akji", end_sp, st_sp.conj(), optimize=True)
                corrs = np.fft.irfft2(prod, s=(FFT_SIZE, FFT_SIZE))[:, :, offs_f][:, :, :, offs_f]
                flat = corrs.reshape(n_c, 8, w_roi * w_roi)
                bi_f = flat.argmax(axis=2)
                bv_f = np.take_along_axis(flat, bi_f[:, :, None], axis=2)[:, :, 0]
                for a_idx, a in enumerate(names_s):
                    if a_idx == b_idx:
                        continue
                    for kd in range(8):
                        bv = float(bv_f[a_idx, kd])
                        if bv > surfaces0[a, b][g_i, kd, 0]:
                            idx1 = int(bi_f[a_idx, kd])
                            dy, dx = divmod(idx1, w_roi)
                            shifts0[a, b, g_i, kd] = (dx - BOUND0, dy - BOUND0)
                            scales0[a, b, g_i, kd] = float(ds)
                            old_v = flat[a_idx, kd, idx1]
                            flat[a_idx, kd, idx1] = -1.0
                            sec = float(flat[a_idx, kd].max())
                            flat[a_idx, kd, idx1] = old_v
                            surfaces0[a, b][g_i, kd] = [bv, sec]

    edges0 = {}
    for (a, b), sc_m in surfaces0.items():
        s_top = sc_m[:, :, 0]
        gi, kd = np.unravel_index(s_top.argmax(), s_top.shape)
        dist = np.abs(np.arange(len(GAPS)) - gi)
        top = float(s_top[gi, kd])
        edges0[a, b] = Join(
            top, GAPS[gi], int(kd), shifts0[a, b, gi, kd], scales0[a, b, gi, kd],
            top - float(s_top[dist > 0].max()),
            top - float(s_top[dist > 1].max()),
            top - max(float(sc_m[gi, kd, 1]), float(np.delete(s_top[gi], kd).max())),
        )

    ranking = orderings(anchor, edges0)
    ord_pred = ranking[0][1]

    rel_d4 = {anchor: 0}
    for a, b in zip(ord_pred[:-1], ord_pred[1:]):
        mat_b = D4[edges0[a, b].orientation] @ d4_mat3(rel_d4[a])[:2, :2]
        rel_d4[b] = next(i for i in range(8) if np.array_equal(d4_mat3(i)[:2, :2], mat_b))

    intr_p0 = {anchor: np.zeros(3, dtype=np.float64)}
    intr_p3 = {anchor: np.zeros(3, dtype=np.float64)}
    g_c = np.array([[x, y] for x in np.linspace(32, 272, 7) for y in np.linspace(32, 272, 7)])
    T_p = np.array([[1, 0, CENTER], [0, 1, CENTER], [0, 0, 1.0]])
    T_m = np.array([[1, 0, -CENTER], [0, 1, -CENTER], [0, 0, 1.0]])
    anc_bed_inv = np.linalg.inv(intrinsic_rectify_H(0.0, shell_p3[anchor][1], shell_p3[anchor][2], 0))
    for k in ord_pred[1:]:
        H_targ = anc_bed_inv @ T_p @ d4_mat3(rel_d4[k]).T @ T_m @ H_rects[k]
        targ_pts = proj_pts(H_targ / H_targ[2, 2], g_c)
        sol_i = least_squares(
            lambda p3: (proj_pts(intrinsic_rectify_H(p3[0], p3[1], p3[2], rel_d4[k]), g_c) - targ_pts).ravel(),
            np.array([shell_p3[k][0], 0.0, 0.0]),
            bounds=([-0.30, -0.50, -0.50], [0.30, 0.50, 0.50]),
            max_nfev=60,
        )
        intr_p0[k] = sol_i.x.copy()
        intr_p3[k] = sol_i.x.copy()

    # Stage 2: Decoupled 33-intrinsic (log_sc_k, tx_k, ty_k) + 33-seam (dx_s, dy_s, h_s) bundle adjustment
    def detect_with_intrinsics(intr_dict):
        t_pts, rw_pts, hf_d, tf_d = {}, {}, {}, {}
        pad2 = 44
        wsz2 = SIDE + 2 * pad2
        for k in ord_pred:
            Hk = intrinsic_rectify_H(*intr_dict[k], rel_d4[k]) if k != anchor else np.eye(3)
            Hp = np.array([[1.0, 0, pad2], [0, 1.0, pad2], [0, 0, 1.0]]) @ Hk
            Hi = np.linalg.inv(Hp)
            yy, xx = np.mgrid[0:wsz2, 0:wsz2].astype(np.float64)
            w = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
            mx = ((Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / w).astype(np.float32)
            my = ((Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / w).astype(np.float32)
            wfs = [cv2.remap(fr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101) for fr in all_frames[k]]
            hf_d[k], tf_d[k] = wfs[0], wfs[-1]
            pw_l, pr_l = [], []
            for wf in wfs:
                if detector == "template":
                    p = peaks(cv2.matchTemplate(wf, base_tmpl_u8, cv2.TM_CCOEFF_NORMED), 0.48, [rad_t, rad_t], min_sep=min_sep_d)
                else:
                    p = peaks(cv2.GaussianBlur(wf.astype(np.float32), (0, 0), sig_g), 80, [0, 0], min_sep=min_sep_d) - bias_vec_anc
                pr = proj_pts(Hi, p)
                kp = (pr[:, 0] >= 7.5) & (pr[:, 0] <= SIDE - 8.5) & (pr[:, 1] >= 7.5) & (pr[:, 1] <= SIDE - 8.5)
                pw_l.append(p[kp] - pad2)
                pr_l.append(pr[kp])
            t_pts[k] = pw_l
            rw_pts[k] = pr_l
        return t_pts, rw_pts, hf_d, tf_d, pad2

    offs_s = np.arange(-BOUND_SEAM, BOUND_SEAM + 1) % FFT_SIZE
    for ba_iter in range(2):
        t_pts, rw_pts, hf_d, tf_d, pad2 = detect_with_intrinsics(intr_p3)
        raw_head4, raw_tail4 = {}, {}
        for k in ord_pred:
            rseq, wseq = t_pts[k], rw_pts[k]
            idx_h = [np.arange(len(rseq[0]))]
            cur = rseq[0]
            for tj in range(1, 4):
                nn = cKDTree(rseq[tj]).query(cur)[1]
                idx_h.append(nn)
                cur = rseq[tj][nn]
            raw_head4[k] = [wseq[tj][idx_h[tj]] for tj in range(4)]

            idx_t = [np.arange(len(rseq[-1]))]
            cur_t = rseq[-1]
            for tj in range(1, 4):
                nn = cKDTree(rseq[-1 - tj]).query(cur_t)[1]
                idx_t.append(nn)
                cur_t = rseq[-1 - tj][nn]
            raw_tail4[k] = [wseq[-1 - tj][idx_t[tj]] for tj in range(4)]

        seam_matches, dx_init, dy_init, h_init, seam_w = [], [], [], [], []
        for a, b in zip(ord_pred[:-1], ord_pred[1:]):
            xa, va = endpoint_scaled(t_pts[a][::-1], sc_unit)
            xb, vb = endpoint_scaled(t_pts[b], sc_unit)
            fa = disk_features(tf_d[a], xa + pad2, sc_unit, rw_pts[a][-1])
            fb = disk_features(hf_d[b], xb + pad2, sc_unit, rw_pts[b][0])
            gs0, shs0, _ = score_seam_constellation(xa, va, fa, xb, vb, fb, sc_unit, offs_s)
            w0_b = int(np.argmax(gs0))
            g0, sh0 = GAPS[w0_b], shs0[w0_b]
            h0 = (g0 + 1) / 2.0
            d12 = cdist((xb + sh0) + h0 * vb, xa + h0 * va)
            ri, ci = linear_sum_assignment(d12)
            kp0 = d12[ri, ci] < 3.0 * sc_unit
            ci0, ri0 = ci[kp0], ri[kp0]
            raw_d = (xa[ci0] + h0 * va[ci0]) - (xb[ri0] + h0 * vb[ri0])
            sh_ref = np.median(raw_d, axis=0)
            mad = float(np.median(np.linalg.norm(raw_d - sh_ref, axis=1)))
            core = np.linalg.norm(raw_d - sh_ref, axis=1) < max(1.0 * sc_unit, 1.8 * mad)
            if core.sum() >= 15:
                ci0, ri0 = ci0[core], ri0[core]
                sh_ref = np.mean(raw_d[core], axis=0)
            sw = 1.0 / (1.0 + (mad / (0.45 * sc_unit)) ** 2)
            seam_matches.append((a, b, ci0, ri0))
            dx_init.append(float(sh_ref[0]))
            dy_init.append(float(sh_ref[1]))
            h_init.append(h0)
            seam_w.append(sw)

        x0 = np.concatenate([
            *(intr_p3[k] for k in ord_pred[1:]),
            np.array(dx_init),
            np.array(dy_init),
            np.array(h_init),
        ])
        lb = np.concatenate([
            *(np.array([-0.25, -0.50, -0.50]) for _ in range(11)),
            np.array(dx_init) - 25.0,
            np.array(dy_init) - 25.0,
            np.full(11, 2.5),
        ])
        ub = np.concatenate([
            *(np.array([0.25, 0.50, 0.50]) for _ in range(11)),
            np.array(dx_init) + 25.0,
            np.array(dy_init) + 25.0,
            np.full(11, 11.5),
        ])

        def decoupled_ba(vec):
            Hi_d = {anchor: np.eye(3, dtype=np.float64)}
            priors = []
            for ik, k in enumerate(ord_pred[1:]):
                p3 = vec[3 * ik : 3 * (ik + 1)]
                Hk_i = intrinsic_rectify_H(p3[0], p3[1], p3[2], rel_d4[k])
                Hi_d[k] = Hk_i
                Pi_k, Pj_k = shell_bonds[k]
                mean_d = float(np.mean(np.linalg.norm(proj_pts(Hk_i, Pj_k) - proj_pts(Hk_i, Pi_k), axis=1)))
                priors.append(180.0 * (mean_d / d_shell_ref - 1.0))
                priors.append(32.0 * (p3[1] - intr_p0[k][1]))
                priors.append(32.0 * (p3[2] - intr_p0[k][2]))
            dxs = vec[33:44]
            dys = vec[44:55]
            hs = vec[55:66]
            res = []
            for si, (a, b, cik, rik) in enumerate(seam_matches):
                Ha, Hb = Hi_d[a], Hi_d[b]
                at = [proj_pts(Ha, raw_tail4[a][tj][cik]) for tj in range(4)]
                bt = [proj_pts(Hb, raw_head4[b][tj][rik]) for tj in range(4)]
                vak = (1.5 * at[0] + 0.5 * at[1] - 0.5 * at[2] - 1.5 * at[3]) / 5.0
                vbk = (1.5 * bt[0] + 0.5 * bt[1] - 0.5 * bt[2] - 1.5 * bt[3]) / 5.0
                sh = np.array([dxs[si], dys[si]])
                res.append(seam_w[si] * ((bt[0] + sh + hs[si] * vbk) - (at[0] + hs[si] * vak)).ravel())
            res.append(np.array(priors))
            return np.concatenate(res)

        sol_d = least_squares(decoupled_ba, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.22, max_nfev=150)
        for ik, k in enumerate(ord_pred[1:]):
            intr_p3[k] = sol_d.x[3 * ik : 3 * (ik + 1)].copy()

    # Final rectified detections + 2nd-order pure-shear Obrechkoff-Hermite scoring on each consecutive seam
    t_pts, rw_pts, hf_d, tf_d, pad2 = detect_with_intrinsics(intr_p3)
    pred_gaps, seam_shifts, seam_accels, seams_info = [], [], [], []
    for si, (a, b) in enumerate(zip(ord_pred[:-1], ord_pred[1:])):
        xa = t_pts[a][-1]
        xb = t_pts[b][0]
        fa = disk_features(tf_d[a], xa + pad2, sc_unit, rw_pts[a][-1])
        fb = disk_features(hf_d[b], xb + pad2, sc_unit, rw_pts[b][0])
        gs, sh_g, second_sh, acc_info = score_seam_matched_hermite(
            t_pts[a], t_pts[b], fa, fb, sc_unit, offs_s,
        )
        wi = int(gs.argmax())
        dist = np.abs(np.arange(len(GAPS)) - wi)
        pred_gaps.append(GAPS[wi])
        seam_shifts.append(sh_g[wi])
        seam_accels.append(acc_info)
        seams_info.append({
            "pair": [a, b],
            "gap": int(GAPS[wi]),
            "ba_h": round(float(sol_d.x[55 + si]), 4),
            "ba_gap": int(np.clip(np.rint(2.0 * sol_d.x[55 + si] - 1.0), 5, 16)),
            "shift": [float(sh_g[wi][0]), float(sh_g[wi][1])],
            "score": float(gs[wi]),
            "gap_margin": float(gs[wi] - gs[dist > 0].max()),
            "tolerance_margin": float(gs[wi] - gs[dist > 1].max()),
            "shift_margin": float(gs[wi] - second_sh[wi]),
            "gap_scores": {str(GAPS[i]): round(float(gs[i]), 6) for i in range(len(GAPS))},
        })

    t_paths, raw_paths, tr_margins, tr_steps = track_rectified(
        seeds_arr, ord_pred, t_pts, rw_pts, pred_gaps, seam_shifts, sc_unit,
        greedy=(detector == "gaussian"), static=False, seam_accels=seam_accels,
    )
    if tr_margins.min() <= 0 or ranking[0][0] <= ranking[1][0]:
        raise ValueError("ambiguous path")
    prediction = answer(query, t_paths, raw_paths[-1], ord_pred, pred_gaps)
    details = {
        "query": query,
        "rough_counts": rough_counts,
        "edges0": edges0,
        "ranking": ranking,
        "rel_d4": rel_d4,
        "intr_p3": intr_p3,
        "seams": seams_info,
        "seam_shifts": seam_shifts,
        "seam_accels": seam_accels,
        "t_pts": t_pts,
        "rw_pts": rw_pts,
        "hf_d": hf_d,
        "tf_d": tf_d,
        "pad2": pad2,
        "sc_unit": sc_unit,
        "table_paths": t_paths,
        "raw_paths": raw_paths,
        "track_margins": tr_margins,
        "track_steps": tr_steps,
        "detect_with_intrinsics": detect_with_intrinsics,
    }
    return prediction, details


def solve(assets, output, detector="template"):
    prediction, _ = reconstruct(assets, detector)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")


# Standalone entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=("template", "gaussian"), default="template")
    parser.add_argument("--assets", type=Path,
                        default=Path(__file__).resolve().parents[1] / "environment" / "assets")
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("VLE_WORKSPACE_DIR", "/workspace")) / "answer.json")
    args = parser.parse_args()
    solve(args.assets, args.output, args.detector)
