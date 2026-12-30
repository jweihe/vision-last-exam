"""Author-only chirped-drive 10 Hz oblique pinhole shot list, 4x-FFT bandlimited export and 30 Hz witness."""
import hashlib
import json
import subprocess
import urllib.request

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.signal import butter, filtfilt
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist, squareform

from reference_solver import CENTER, D4, F_CAM, SIDE, answer, d4_mat3, gaussian, histories, peaks, proj_pts

URL = "https://zenodo.org/api/records/22117193/files/MVI_0959_prueba1_cutted.mp4/content"
PREFIX = 72_000_000
SHA256 = "a669b5061fabcc2c2275c7cbe162b24151c76055b5fc548f01cc33575f61c828"
# Half-open byte ranges. The first contains the MP4 index and main interval.
RANGES = [
    (0, PREFIX, SHA256),
    (135211037, 143027321, "4fe117cc3803426557f1ccff2fbbc102107e01487bbb7727f7cd3bba8ecacf8a"),
    (180343098, 188158536, "0a6d88defcfb514e57f375515fb0bd02cab53bbc79e978c2f74988ca8f42038f"),
]

F0_MAIN = 48
F1_MAIN = 1360
M_TOT = 359
_M_IDX = np.arange(M_TOT, dtype=np.float64)
KNOTS_M = np.array([
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0,
    14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0,
    28.0, 29.0, 30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0, 41.0,
    42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 48.0, 49.0, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0,
    56.0, 57.0, 58.0, 59.0, 60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0, 68.0, 69.0,
    70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0, 80.0, 81.0, 82.0, 83.0,
    84.0, 85.0, 86.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 93.0, 94.0, 95.0, 96.0, 97.0,
    98.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0,
    112.0, 113.0, 114.0, 115.0, 116.0, 117.0, 118.0, 119.0, 120.0, 121.0, 122.0, 123.0, 124.0, 125.0,
    126.0, 127.0, 128.0, 129.0, 130.0, 131.0, 132.0, 133.0, 134.0, 135.0, 136.0, 137.0, 138.0, 139.0,
    140.0, 141.0, 142.0, 143.0, 144.0, 145.0, 146.0, 147.0, 148.0, 149.0, 150.0, 151.0, 152.0, 153.0,
    154.0, 155.0, 156.0, 157.0, 158.0, 159.0, 160.0, 161.0, 162.0, 163.0, 164.0, 165.0, 166.0, 167.0,
    168.0, 169.0, 170.0, 171.0, 172.0, 173.0, 174.0, 175.0, 176.0, 177.0, 178.0, 179.0, 180.0, 181.0,
    182.0, 183.0, 184.0, 185.0, 186.0, 187.0, 188.0, 189.0, 190.0, 191.0, 192.0, 193.0, 194.0, 195.0,
    196.0, 197.0, 198.0, 199.0, 200.0, 201.0, 202.0, 203.0, 204.0, 205.0, 206.0, 207.0, 208.0, 209.0,
    210.0, 211.0, 212.0, 213.0, 214.0, 215.0, 216.0, 217.0, 218.0, 219.0, 220.0, 221.0, 222.0, 223.0,
    224.0, 225.0, 226.0, 227.0, 228.0, 229.0, 230.0, 231.0, 232.0, 233.0, 234.0, 235.0, 236.0, 237.0,
    238.0, 239.0, 240.0, 241.0, 242.0, 243.0, 244.0, 245.0, 246.0, 247.0, 248.0, 249.0, 250.0, 251.0,
    252.0, 253.0, 254.0, 255.0, 256.0, 257.0, 258.0, 259.0, 260.0, 261.0, 262.0, 263.0, 264.0, 265.0,
    266.0, 267.0, 268.0, 269.0, 270.0, 271.0, 272.0, 273.0, 274.0, 275.0, 276.0, 277.0, 278.0, 279.0,
    280.0, 281.0, 282.0, 283.0, 284.0, 285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.0, 292.0, 293.0,
    294.0, 295.0, 296.0, 297.0, 298.0, 299.0, 300.0, 301.0, 302.0, 303.0, 304.0, 305.0, 306.0, 307.0,
    308.0, 309.0, 310.0, 311.0, 312.0, 313.0, 314.0, 315.0, 316.0, 317.0, 318.0, 319.0, 320.0, 321.0,
    322.0, 323.0, 324.0, 325.0, 326.0, 327.0, 328.0, 329.0, 330.0, 331.0, 332.0, 333.0, 334.0, 335.0,
    336.0, 337.0, 338.0, 339.0, 340.0, 341.0, 342.0, 343.0, 344.0, 345.0, 346.0, 347.0, 348.0, 349.0,
    350.0, 351.0, 352.0, 353.0, 354.0, 355.0, 356.0, 357.0,
], dtype=np.float64)
KNOTS_V = np.array([
    2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6, 2.6,
    2.6, 2.6, 2.6, 2.6, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167,
    3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167,
    3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167,
    3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167, 3.9167,
    1.127, 2.3956, 3.2593, 3.7181, 5.459, 2.1664, 1.6056, 1.7424, 1.8065, 1.912,
    2.0278, 1.9777, 1.7248, 1.325, 1.1778, 1.3321, 1.6306, 1.8079, 2.1642, 2.8801,
    3.1579, 2.9618, 3.2524, 3.6075, 4.1973, 4.7223, 6.1826, 6.7945, 4.7408, 3.588,
    2.8518, 3.4247, 3.9705, 3.2359, 2.7997, 2.3155, 1.8957, 1.5452, 1.2808, 1.0067,
    0.8548, 0.8411, 0.8463, 0.8728, 0.9134, 0.9393, 0.9299, 0.9035, 0.8888, 0.8937,
    0.9568, 1.048, 1.1303, 1.1747, 1.1545, 1.0857, 1.0609, 1.0683, 1.0971, 1.1319,
    1.2102, 1.4323, 1.79, 1.9303, 1.8101, 1.8973, 6.8666, 3.9867, 3.3487, 2.306,
    0.8586, 2.3138, 2.556, 2.7461, 2.884, 3.1871, 2.9309, 2.5307, 2.0582, 1.6913,
    1.5747, 1.4575, 1.3922, 1.3851, 1.338, 1.2137, 1.1093, 1.0503, 1.0344, 1.0559,
    1.1256, 1.2391, 1.3144, 1.2963, 1.3007, 1.5105, 1.7947, 2.0972, 2.4507, 2.4675,
    2.9374, 3.5768, 4.2625, 4.7322, 4.8209, 5.5547, 4.4118, 3.206, 2.7647, 3.0141,
    3.2176, 2.9073, 2.6351, 2.444, 2.2366, 1.9224, 1.6117, 1.3331, 1.057, 0.8358,
    0.7474, 0.7702, 0.8055, 0.8353, 0.8674, 0.9069, 0.9411, 0.946, 0.911, 0.8634,
    0.8688, 0.9047, 0.9694, 1.0603, 1.2379, 1.381, 1.4109, 1.3953, 1.4464, 1.5555,
    1.6413, 1.7304, 3.7164, 3.1045, 2.8628, 2.5041, 2.0286, 2.9311, 2.7074, 2.5132,
    2.3483, 2.0903, 2.0425, 1.8972, 1.7922, 1.7843, 1.84, 1.5364, 1.3362, 1.3348,
    1.4185, 1.4353, 1.4228, 1.4423, 1.5355, 1.6491, 1.5742, 1.4087, 1.2737, 1.2209,
    1.3724, 1.6439, 1.8442, 2.0499, 2.3392, 2.7436, 2.7903, 3.0791, 3.4041, 3.5045,
    3.3673, 3.3277, 3.6569, 3.9042, 3.9389, 3.1361, 2.8327, 2.6862, 2.2367, 1.9486,
    1.7529, 1.5198, 1.3886, 1.2668, 1.0657, 0.9762, 1.0198, 1.0575, 1.0782, 1.0777,
    1.0553, 1.0228, 1.0008, 1.0073, 1.0585, 1.1633, 1.2906, 1.3147, 1.2338, 1.1459,
    1.0953, 1.0945, 1.1891, 1.4075, 1.7596, 2.6348, 8.4819, 4.1617, 3.3293, 2.2088,
    0.8003, 2.8217, 2.6762, 2.5522, 2.4499, 2.2791, 2.1101, 2.1136, 2.2063, 2.132,
    1.8753, 1.8133, 1.781, 1.5655, 1.4769, 1.4459, 1.3459, 1.18, 1.0448, 0.9841,
    0.9878, 1.0459, 1.1526, 1.2486, 1.2162, 1.1385, 1.1195, 1.3284, 1.6937, 1.9419,
    2.1257, 2.486, 2.9393, 3.1988, 3.1104, 3.0331, 2.7335, 2.5111, 3.3091, 3.7359,
    5.0374, 5.2788, 3.6425, 3.2605, 3.0915, 2.7711, 2.4936, 2.1804, 1.8644, 1.5354,
    1.2544, 0.9976, 0.8682, 0.8629, 0.8623, 0.8653, 0.8662, 0.8638, 0.8609, 0.8618,
    0.775, 0.7952, 0.8363, 0.8941, 0.9636, 1.025, 1.0749, 1.1537, 1.3284, 1.886,
    1.8749, 1.5721, 1.4161, 1.3825, 1.4906, 1.7068, 2.0955, 2.3512, 2.5142, 2.7065,
    2.9281, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5,
], dtype=np.float64)
DTAU = PchipInterpolator(KNOTS_M, KNOTS_V)(_M_IDX)
T_NAT = 376.6 + np.concatenate([[0.0], np.cumsum(DTAU[:-1])])

# (cid, first_master_m, last_master_m, cx, cy, s_crop, d4_code, tilt_deg, azim_deg, gain, offset)
# Aperiodic C^1 PCHIP drive-rate profile DTAU(m) parameterized in pure-shear strain arc-length with
# four convex mid-stroke quadratic drive-rate arches (Seams 1, 4, 7, 10) and seven mid-stroke plateaus. F_CAM = 270.0 px.
SHOTS = [
    (9, 64, 73, 265.0, 248.0, 214.0, 0, 0.0, 0.0, 0.95, -3),
    (1, 82, 99, 262.02, 241.01, 205.5, 5, 21.5, 28.0, 1.04, 4),
    (11, 106, 130, 250.53, 251.5, 215.5, 7, 23.0, 115.0, 1.02, -5),
    (8, 137, 153, 266.89, 254.0, 204.8, 3, 21.0, 210.0, 0.95, 6),
    (5, 162, 179, 270.83, 243.42, 214.6, 2, 20.6, 305.0, 1.06, 2),
    (12, 186, 205, 255.72, 250.5, 204.2, 4, 23.5, 62.0, 0.99, 4),
    (6, 212, 228, 260.2, 253.31, 214.2, 6, 21.0, 154.0, 0.97, 5),
    (14, 237, 254, 269.35, 249.19, 205.2, 1, 22.5, 248.0, 1.07, -3),
    (7, 261, 281, 273.09, 234.82, 215.0, 0, 23.5, 332.0, 0.96, -5),
    (2, 289, 305, 260.63, 246.91, 205.8, 7, 20.5, 85.0, 1.01, 1),
    (4, 314, 330, 266.57, 254.0, 213.8, 3, 23.0, 178.0, 1.05, -6),
    (10, 339, 347, 258.0, 243.0, 210.5, 5, 22.5, 272.0, 0.93, 5),
    (13, 0, 11, 256.8, 251.0, 210.5, 4, 22.0, 130.0, 1.0, 1),
    (3, 0, 15, 268.5, 251.5, 205.4, 2, 21.5, 225.0, 0.99, -1),
]
SEEDS = [
    [252, 182], [251, 96], [250, 44], [240, 205], [239, 22], [239, 117], [228, 227],
    [227, 183], [226, 96], [225, 43], [214, 74], [214, 117], [192, 248], [179, 226],
    [177, 96], [177, 140], [173, 48], [154, 227], [153, 96], [142, 206], [130, 270],
    [129, 184], [117, 206], [116, 78], [105, 99], [105, 227], [80, 53], [80, 142],
    [80, 227], [79, 184], [69, 120], [68, 205], [57, 142], [55, 185], [35, 167],
]
PAIRS = [
    [25, 27], [24, 31], [11, 19], [15, 17], [28, 35], [33, 34], [26, 30], [23, 29], [18, 23],
    [20, 26], [9, 10], [1, 3], [1, 4], [1, 5], [1, 6], [1, 8], [1, 9], [1, 10],
    [1, 11], [1, 13], [1, 14], [1, 15], [1, 17], [1, 18], [1, 19], [1, 20], [1, 21],
    [1, 22], [1, 23], [1, 24], [1, 25], [1, 26], [1, 27], [1, 28], [1, 29], [1, 30],
]
NAMES = [f"clip_{s[0]:02}" for s in SHOTS]
ORDER = NAMES[:12]
GAPS = [b[1] - a[2] - 1 for a, b in zip(SHOTS[:11], SHOTS[1:12])]


def questions():
    return {
        "anchor": ORDER[0],
        "seeds": {f"P{i:02}": v for i, v in enumerate(SEEDS, 1)},
        "pairs": {f"E{i:02}": [f"P{a:02}", f"P{b:02}"] for i, (a, b) in enumerate(PAIRS, 1)},
    }


def make_H_d4(shot):
    """Exact pinhole forward homography from native table coordinates to 304x304 clip coordinates."""
    _, _, _, cx, cy, s_crop, code, tilt_deg, azim_deg, _, _ = shot
    sc = SIDE / float(s_crop)
    T_src = np.array([[sc, 0, -sc * cx], [0, sc, -sc * cy], [0, 0, 1.0]])
    psi, phi = np.radians(azim_deg), np.radians(tilt_deg)
    Rz_psi = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1.0]])
    P_tilt = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(phi), 0.0], [0.0, np.sin(phi) / F_CAM, 1.0]])
    T_out = np.array([[1.0, 0, CENTER], [0, 1.0, CENTER], [0, 0, 1.0]])
    H = T_out @ d4_mat3(code) @ Rz_psi.T @ P_tilt @ Rz_psi @ T_src
    return H / H[2, 2]


def camera_distortion_summary():
    """Measure non-affine projective keystone distortion across the 13 oblique views vs the overhead anchor."""
    H_anc = make_H_d4(SHOTS[0])
    grid = np.array([[x, y] for x in np.linspace(32, 272, 7) for y in np.linspace(32, 272, 7)])
    sim_errs, aff_errs = {}, {}
    for s in SHOTS[1:]:
        name = f"clip_{s[0]:02}"
        Hk_t = H_anc @ np.linalg.inv(make_H_d4(s))
        pts_tab = proj_pts(Hk_t, grid)
        best_sim = 1e9
        for c_d4 in range(8):
            g_rot = (grid - CENTER) @ D4[c_d4] + CENTER
            mu_s, mu_d = g_rot.mean(0), pts_tab.mean(0)
            sc_f = np.sum((g_rot - mu_s) * (pts_tab - mu_d)) / np.sum((g_rot - mu_s) ** 2)
            pred_s = (g_rot - mu_s) * sc_f + mu_d
            best_sim = min(best_sim, float(np.linalg.norm(pred_s - pts_tab, axis=1).max()))
        A_aff = np.c_[grid, np.ones(len(grid))]
        W_aff, _, _, _ = np.linalg.lstsq(A_aff, pts_tab, rcond=None)
        sim_errs[name] = round(best_sim, 3)
        aff_errs[name] = round(float(np.linalg.norm(A_aff @ W_aff - pts_tab, axis=1).max()), 3)
    return {
        "focal_length_px": F_CAM,
        "principal_point_px": [CENTER, CENTER],
        "keystone_vs_d4_similarity_max_px": sim_errs,
        "keystone_vs_6dof_affine_max_px": aff_errs,
    }


def source_file(path, local_source):
    """Build a sparse MP4 with the original chunk offsets and checked samples."""
    with path.open("wb") as dest:
        for start, stop, expected in RANGES:
            if local_source:
                with local_source.open("rb") as f:
                    f.seek(start)
                    data = f.read(stop - start)
            else:
                data = bytearray()
                for a in range(start, stop, 1_000_000):
                    b = min(a + 1_000_000, stop) - 1
                    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(req, timeout=480) as r:
                        if r.status != 206 or not r.headers["Content-Range"].startswith(f"bytes {a}-{b}/"):
                            raise ValueError("invalid source byte range")
                        data.extend(r.read(b - a + 1))
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"checksum mismatch for range [{start}, {stop})")
            dest.seek(start)
            dest.write(data)


def stabilize_interval(cap, f0, f1, tmpl=None):
    """Remove >1.56 Hz rigid table-shaker crystal-clock jitter continuously at 30 Hz
    before slicing or censoring, preserving cyclic shear kinematics."""
    if f0:
        assert cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raw = []
    for n in range(f0, f1 + 1):
        ok, frame = cap.read()
        assert abs(cap.get(cv2.CAP_PROP_POS_MSEC) * 0.03 - n) < 0.01
        assert ok and frame.shape == (480, 640, 3)
        raw.append(frame)
    if tmpl is None:
        g0 = raw[min(28, len(raw) - 1)][:, :, 1]
        pts0 = gaussian(g0[110:390, 130:370]) + [130, 110]
        patches = [cv2.getRectSubPix(g0, (19, 19), tuple(p)) for p in pts0[:40].astype(np.float32)]
        tmpl = np.mean(patches, axis=0).round().astype(np.uint8)
    b_lp_j, a_lp_j = butter(4, 0.052 / 0.5, btype="low")
    total_jitter = np.zeros((len(raw), 2))
    cur = raw
    for _ in range(2):
        prev = None
        traj = []
        for f in cur:
            field = cv2.matchTemplate(f[:, :, 1], tmpl, cv2.TM_CCOEFF_NORMED)
            pts = peaks(field, 0.51, [9, 9])
            if prev is None:
                prev = pts[(pts[:, 0] > 135) & (pts[:, 0] < 365) & (pts[:, 1] > 115) & (pts[:, 1] < 385)]
            _, idx = cKDTree(pts).query(prev, k=1)
            prev = pts[idx]
            traj.append(prev)
        disp = np.vstack([np.zeros((1, 2)), np.cumsum(np.diff(np.array(traj), axis=0).mean(axis=1), axis=0)])
        clean = filtfilt(b_lp_j, a_lp_j, disp, axis=0) if len(disp) > 20 else disp
        total_jitter += disp - clean
        total_jitter -= total_jitter.mean(axis=0, keepdims=True)
        cur = [
            cv2.warpAffine(
                f,
                np.float32([[1, 0, -jx], [0, 1, -jy]]),
                (f.shape[1], f.shape[0]),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for f, (jx, jy) in zip(raw, total_jitter)
        ]
    return cur, tmpl


def flat_deflicker_per_frame_2d(frames_bgr, target_mean=136.0):
    """Per-frame 2D spatial illumination dome normalization + high-frequency contrast stabilization,
    eliminating both AC lamp flicker and 3.20 Hz shaker-induced spatial rocking illumination gradients."""
    y0, y1, x0, x1 = 84, 412, 104, 426
    hf_rms = np.empty(len(frames_bgr), np.float64)
    flat_f = []
    for idx, f in enumerate(frames_bgr):
        f32 = f.astype(np.float32)
        dome = cv2.GaussianBlur(f32, (0, 0), 32.0)
        normed = f32 * (target_mean / (dome + 1e-4))
        flat_f.append(normed)
        roi_g = normed[y0:y1, x0:x1, 1]
        hi = roi_g - cv2.GaussianBlur(roi_g, (0, 0), 2.2)
        hf_rms[idx] = float(np.sqrt(np.mean(hi * hi) + 1e-6))
    b_lp, a_lp = butter(2, 0.025 / 0.5, btype="low")
    sm_hf = filtfilt(b_lp, a_lp, hf_rms) if len(hf_rms) > 15 else np.full_like(hf_rms, hf_rms.mean())
    out = []
    for idx, normed in enumerate(flat_f):
        lo = cv2.GaussianBlur(normed, (0, 0), 2.2)
        clean = np.clip(np.rint(lo + (normed - lo) * float(sm_hf[idx] / (hf_rms[idx] + 1e-6))), 0, 255).astype(np.uint8)
        out.append(clean)
    return out


def sample_continuous_lagrangian(frames_bgr, f0, t_targets):
    """Continuous-time Lagrangian Kaiser-sinc anti-aliased resampling at fractional native timestamps t_targets.
    Uses a compact symmetric 7-tap (+-3 native frame) support so consecutive clips >=20 native frames apart
    share zero overlapping source frames across blackouts."""
    y0, y1, x0, x1 = 76, 420, 96, 436
    h, w = y1 - y0, x1 - x0
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    yy_r, xx_r = np.mgrid[0:h, 0:w].astype(np.float32)
    rois_f = [f[y0:y1, x0:x1].astype(np.float32) for f in frames_bgr]
    raw_low = np.array([
        np.clip(np.rint(cv2.resize(cv2.GaussianBlur(f[:, :, 1], (0, 0), 4.0), (w // 2, h // 2))), 0, 255).astype(np.uint8)
        for f in rois_f
    ])
    out = []
    for t_val in t_targets:
        u = float(t_val) - f0
        n0 = int(np.floor(u))
        alpha = float(u - n0)
        nc = int(np.rint(u))
        ks = np.arange(nc - 3, nc + 4)
        dt = ks - u
        win = np.i0(4.5 * np.sqrt(np.maximum(0.0, 1.0 - (dt / 3.6) ** 2))) / np.i0(4.5)
        wt_arr = np.sinc(0.46 * dt) * win
        wt_arr /= wt_arr.sum()

        i_a = int(np.clip(n0, 0, len(rois_f) - 1))
        i_b = int(np.clip(n0 + 1, 0, len(rois_f) - 1))
        fl_ab = cv2.GaussianBlur(dis.calc(raw_low[i_a], raw_low[i_b], None) * 2.0, (0, 0), 11.0)
        fl_ab_full = cv2.resize(fl_ab, (w, h), interpolation=cv2.INTER_LINEAR)

        acc = np.zeros_like(rois_f[0])
        for k_idx, wt in zip(ks, wt_arr):
            ik = int(np.clip(k_idx, 0, len(rois_f) - 1))
            if ik == i_a:
                fl_a_to_k = np.zeros((h, w, 2), np.float32)
            elif ik == i_b:
                fl_a_to_k = fl_ab_full
            else:
                fl_s = cv2.GaussianBlur(dis.calc(raw_low[i_a], raw_low[ik], None) * 2.0, (0, 0), 11.0)
                fl_a_to_k = cv2.resize(fl_s, (w, h), interpolation=cv2.INTER_LINEAR)
            fl_u_to_k = fl_a_to_k - alpha * fl_ab_full
            warped = cv2.remap(
                rois_f[ik], xx_r + fl_u_to_k[:, :, 0], yy_r + fl_u_to_k[:, :, 1],
                cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
            )
            acc += float(wt) * warped
        full = frames_bgr[i_a].copy()
        full[y0:y1, x0:x1] = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
        out.append(full)
    return out


def fft_upsample_4x(roi_f32):
    """C^inf 2D trigonometric 4x bandlimited sinc upsampling eliminating source-pixel spline derivative kinks."""
    pad = 16
    padded = cv2.copyMakeBorder(roi_f32, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    h, w, ch = padded.shape
    up = np.empty((4 * h, 4 * w, ch), dtype=np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    lp = np.exp(-0.5 * (np.sqrt(fx * fx + fy * fy) / 0.34) ** 6).astype(np.float32)
    h2 = h // 2
    for c in range(ch):
        spec = np.fft.rfft2(padded[:, :, c]) * lp
        spec4 = np.zeros((4 * h, 2 * w + 1), dtype=np.complex64)
        spec4[:h2, : w // 2 + 1] = spec[:h2]
        spec4[-h2:, : w // 2 + 1] = spec[-h2:]
        up[:, :, c] = np.fft.irfft2(spec4, s=(4 * h, 4 * w)) * 16.0
    return up[4 * pad : 4 * (h - pad), 4 * pad : 4 * (w - pad)]


def warp_oblique_bandlimited(img, H, rng):
    """Optically continuous 4x-FFT bandlimited pinhole resampling with diffraction PSF and sensor shot noise."""
    y0, y1, x0, x1 = 76, 420, 96, 436
    roi = cv2.GaussianBlur(img[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.35)
    up4 = fft_upsample_4x(roi)
    Hi = np.linalg.inv(H)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float64)
    w = Hi[2, 0] * xx + Hi[2, 1] * yy + Hi[2, 2]
    mx = (Hi[0, 0] * xx + Hi[0, 1] * yy + Hi[0, 2]) / w
    my = (Hi[1, 0] * xx + Hi[1, 1] * yy + Hi[1, 2]) / w
    assert mx.min() >= 102 and mx.max() <= 426 and my.min() >= 82 and my.max() <= 414
    mx4 = ((mx - x0) * 4.0 + 1.5).astype(np.float32)
    my4 = ((my - y0) * 4.0 + 1.5).astype(np.float32)
    out = cv2.remap(up4, mx4, my4, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    out = cv2.GaussianBlur(out, (0, 0), 0.62) + rng.normal(0.0, 0.55, size=out.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def encode(path, images):
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{SIDE}x{SIDE}", "-r", "10", "-i", "-",
            "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_metadata:s:v", "-1",
            "-map_chapters", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
            "-c:v", "libx264", "-threads", "1", "-preset", "medium", "-qp", "13", "-bf", "0",
            "-pix_fmt", "yuv420p", "-bsf:v", "filter_units=remove_types=6",
            "-metadata:s:v:0", "encoder=", "-movflags", "+faststart", str(path),
        ],
        input=np.array(images).tobytes(),
        check=True,
    )


def export(src, dest):
    cap = cv2.VideoCapture(str(src))
    try:
        main30, tmpl = stabilize_interval(cap, F0_MAIN, F1_MAIN)
        d1_30, _ = stabilize_interval(cap, 3190, 3270, tmpl)
        d2_30, _ = stabilize_interval(cap, 4254, 4340, tmpl)
    finally:
        cap.release()
    main30 = flat_deflicker_per_frame_2d(main30)
    d1_30 = flat_deflicker_per_frame_2d(d1_30)
    d2_30 = flat_deflicker_per_frame_2d(d2_30)
    for name, shot in zip(NAMES, SHOTS):
        cid, m0, m1 = shot[0], shot[1], shot[2]
        gain, offset = shot[9], shot[10]
        H_s = make_H_d4(shot)
        if cid == 13:
            t_list = 3202.0 + 2.75 * np.arange(m1 - m0 + 1, dtype=np.float64)
            base_imgs = sample_continuous_lagrangian(d1_30, 3190, t_list)
        elif cid == 3:
            t_list = 4266.0 + 2.65 * np.arange(m1 - m0 + 1, dtype=np.float64)
            base_imgs = sample_continuous_lagrangian(d2_30, 4254, t_list)
        else:
            t_list = T_NAT[m0 : m1 + 1]
            base_imgs = sample_continuous_lagrangian(main30, F0_MAIN, t_list)
        lut = np.clip(np.rint((np.arange(256) - 128) * gain + 128 + offset), 0, 255).astype("uint8")
        images = [
            cv2.LUT(warp_oblique_bandlimited(im, H_s, np.random.default_rng(100000 * cid + idx_f)), lut)
            for idx_f, im in enumerate(base_imgs)
        ]
        encode(dest / (name + ".mp4"), images)
    (dest / "queries.json").write_text(json.dumps(questions(), indent=2) + "\n")


def native_tracks(source):
    """Link continuously at 30 Hz before temporal censoring, oblique pinhole warps or H.264 video export."""
    Hs = [make_H_d4(s) for s in SHOTS]
    H_anc = Hs[0]
    cap = cv2.VideoCapture(str(source))
    try:
        main30, _ = stabilize_interval(cap, F0_MAIN, F1_MAIN)
    finally:
        cap.release()
    main30 = flat_deflicker_per_frame_2d(main30)
    g_start = main30[137 - F0_MAIN][:, :, 1]
    pts_init = gaussian(g_start[86:408, 106:420]) + [106, 86]
    patches = [cv2.getRectSubPix(g_start, (19, 19), tuple(p)) for p in pts_init[:40].astype(np.float32)]
    template = np.mean(patches, axis=0).round().astype("uint8")
    paths, steps, margins = [], [], []
    previous = pts_init
    for n in range(F0_MAIN, F1_MAIN + 1):
        field = cv2.matchTemplate(main30[n - F0_MAIN][:, :, 1], template, cv2.TM_CCOEFF_NORMED)
        pts = peaks(field, 0.51, [9, 9])
        if n == F0_MAIN:
            previous = np.vstack([previous, pts[cdist(pts, previous).min(1) > 7]])
        d, idx = cKDTree(pts).query(previous, k=2)
        previous = pts[idx[:, 0]]
        paths.append(previous)
        margins.append(d[:, 1] - d[:, 0])
        steps.append(d[:, 0])
    paths, steps, margins = map(np.array, (paths, steps, margins))
    good = (steps.max(0) < 4) & (margins.min(0) > 5)
    good_paths = paths[:, good]
    d137 = squareform(pdist(good_paths[137 - F0_MAIN]))
    keep_u = []
    for i_g in range(good_paths.shape[1]):
        if all(d137[i_g, j_g] > 9.0 for j_g in keep_u):
            keep_u.append(i_g)
    good_paths = good_paths[:, keep_u]
    good_idx = np.flatnonzero(good)[keep_u]
    sep = min(pdist(p).min() for p in good_paths)
    assert 2 * steps[1:, good_idx].max() < sep

    pm_all = CubicSpline(np.arange(F0_MAIN, F1_MAIN + 1, dtype=np.float64), good_paths, axis=0)(T_NAT)

    y0_c = pm_all[0, :, 1] - pm_all[0, :, 1].mean()
    rates = np.array([float(np.dot(y0_c, pm_all[m + 1, :, 0] - pm_all[m, :, 0]) / np.dot(y0_c, y0_c)) for m in range(len(pm_all) - 1)])
    turns = []
    for m in range(1, len(rates)):
        if rates[m - 1] * rates[m] <= 0 and (not turns or m - turns[-1] > 5):
            turns.append(m)
    turn_spacings = np.diff(turns).tolist()

    anc0 = proj_pts(H_anc, pm_all[SHOTS[0][1]])
    d_seed, chosen = cKDTree(anc0).query(np.array(SEEDS, dtype=np.float64), k=1)
    assert len(set(chosen.tolist())) == 35 and float(d_seed.max()) < 2.5

    table_selected = np.concatenate([
        np.array([proj_pts(H_anc, pm_all[m, chosen]) for m in range(s[1], s[2] + 1)])
        for s in SHOTS[:12]
    ], axis=0)
    raw_selected = np.concatenate([
        np.array([proj_pts(Hs[k], pm_all[m, chosen]) for m in range(s[1], s[2] + 1)])
        for k, s in enumerate(SHOTS[:12])
    ], axis=0)
    assert np.minimum(raw_selected, SIDE - 1 - raw_selected).min() > 13.5
    assert (4.0 - np.abs((raw_selected[-1] + 4.0) % 8.0 - 4.0)).min() > 1.35

    query = questions()
    truth = answer(query, table_selected, raw_selected[-1], ORDER, GAPS)
    assert histories(query, table_selected, 7) == histories(query, table_selected, 19)
    metrics = {
        "native_frames": len(good_paths),
        "master_10hz_timeline_frames": int(SHOTS[11][2] - SHOTS[0][1] + 1),
        "drive_rate_native_frames_per_step_range": [round(float(DTAU.min()), 3), round(float(DTAU.max()), 3)],
        "aperiodic_turning_points_master_m": turns,
        "aperiodic_turning_point_spacings_frames": turn_spacings,
        "continuous_cohort": int(good_paths.shape[1]),
        "min_separation_px": float(sep),
        "max_native_step_px": float(steps[1:, good_idx].max()),
        "min_alternative_margin_px": float(margins[1:, good_idx].min()),
        "min_tag_border_distance_px": float(np.minimum(raw_selected, SIDE - 1 - raw_selected).min()),
        "min_terminal_rounding_margin_px": float((4.0 - np.abs((raw_selected[-1] + 4.0) % 8.0 - 4.0)).min()),
        "tagged_native_transitions": (len(good_paths) - 1) * 35,
        "camera_geometry": camera_distortion_summary(),
        "blackouts": [],
    }
    for k, gap in enumerate(GAPS):
        ma, mb = SHOTS[k][2], SHOTS[k + 1][1]
        p, q = proj_pts(Hs[k], pm_all[ma]), proj_pts(Hs[k + 1], pm_all[mb])
        visible = np.minimum.reduce([p, q, SIDE - 1 - p, SIDE - 1 - q]).min(1) > 12
        a, b = pm_all[ma, visible], pm_all[mb, visible]
        ac, bc = a - a.mean(0), b - b.mean(0)
        u, _, vt = np.linalg.svd(ac.T @ bc)
        rotation = u @ vt
        assert np.linalg.det(rotation) > 0
        aligned = ac @ rotation + b.mean(0)
        displacement = np.linalg.norm(bc - ac, axis=1)
        rigid_err = np.linalg.norm(b - aligned, axis=1)

        def misses(pred):
            return int((cKDTree(b).query(pred)[1] != np.arange(len(b))).sum())

        metrics["blackouts"].append({
            "gap": gap,
            "master_endpoints": [ma, mb],
            "native_time_span_frames": round(float(T_NAT[mb] - T_NAT[ma]), 3),
            "co_visible": int(len(a)),
            "travel_0.5_to_1.3_diameters_after_translation": int(((displacement >= 8.0) & (displacement <= 20.8)).sum()),
            "travel_0.5_to_1.3_diameters_after_rigid": int(((rigid_err >= 8.0) & (rigid_err <= 20.8)).sum()),
            "translation_nn_wrong": misses(ac + b.mean(0)),
            "rigid_nn_wrong": misses(aligned),
        })
    return truth, (table_selected, raw_selected), metrics
