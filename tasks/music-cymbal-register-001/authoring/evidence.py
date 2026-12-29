"""Test exact cover of independently measured audiovisual contacts. Public files only.

Video decoding uses explicit ITU-R BT.601 studio-swing (TV -> PC range) YUV420p-to-RGB24
conversion via FFmpeg (`scale=in_color_matrix=bt601:in_range=tv:out_color_matrix=bt601:out_range=pc`)
so decoded pixel intensities are bit-identical across OpenCV / libswscale versions.
"""

import argparse
import itertools
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

DELAYS = range(-6, 6)
CANONICAL_TOL = 0.49
PERTURBATION_BOUND = 0.03
BT601_FILTER = "scale=in_color_matrix=bt601:in_range=tv:out_color_matrix=bt601:out_range=pc"


def pair_mean(a):
    return 0.5 * (a[1:] + a[:-1])


def visual_contact(red):
    """Scale- and shift-adaptive contact response for hand-held vs stand mechanisms."""
    x = red.astype(np.float32)
    stand = float(x[:, :36].mean()) < 15.0
    if stand:
        row_energy = gaussian_filter1d(np.percentile(x[:, 34:124], 88, axis=(0, 2)), 2.5)
        y_pk = 34 + int(np.argmax(row_energy))
        y0, y1 = max(32, y_pk - 10), min(127, y_pk + 11)
        rim = x[:, y0:y1, 36:220]
        motion = abs(np.diff(rim, axis=0)).mean((1, 2))
        smoothed = np.convolve(motion, [0.25, 0.5, 0.25], mode="valid")
        past = np.convolve(motion, np.ones(5) / 5, mode="valid")[:-3]
        response = (smoothed[5:] - past) / (past + 1.3)
        peak = response[1:-2].argmax() + 1
        a, b, c = response[peak - 1 : peak + 2]
        t_est = float(peak + 6.5 + 0.5 * (c - a) / (2 * b - a - c + 1e-8) + 0.72)
    else:
        plates = x[:, :114, 18:-18]
        area = pair_mean((plates - 45).clip(0).mean((1, 2)))
        change = abs(np.diff(plates, axis=0)).mean((1, 2))
        speed = pair_mean(change)
        closing = area[1:-6] - area[5:-2]
        response = (
            np.convolve(change, [0.25] * 4, "valid")[1:-3]
            - 1.2 * speed[:-6]
            + 0.65 * closing
            + 0.55 * speed[2:-4]
            - 0.38 * speed[3:-3]
            + 0.2 * speed[4:-2]
        )
        sub = response[2:-2]
        pks = find_peaks(sub, height=0.91 * sub.max(), distance=6)[0]
        j = (int(pks[0]) + 2) if len(pks) else (int(sub.argmax()) + 2)
        left, mid, right = map(float, response[j - 1 : j + 2])
        t_est = float(5 + j + 0.5 * (right - left) / (2 * mid - left - right + 1e-8) + 0.5)
    return t_est, bool(stand)


def _resolve_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            "Explicit ITU-R BT.601 decoding of wall.avi requires `ffmpeg` on PATH or `imageio-ffmpeg`."
        ) from exc


def decode_bt601_red(video_path: Path) -> np.ndarray:
    """Decode 240x384x1024 red channel using explicit ITU-R BT.601 studio-range (TV -> PC) matrix."""
    ff = _resolve_ffmpeg()
    raw = subprocess.check_output(
        [
            ff,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            BT601_FILTER,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    expected_bytes = 240 * 384 * 1024 * 3
    assert len(raw) == expected_bytes, f"Expected {expected_bytes} RGB24 bytes, got {len(raw)}"
    return np.frombuffer(raw, dtype=np.uint8).reshape(240, 384, 1024, 3)[:, :, :, 0].copy()


def picture(folder):
    red_frames = decode_bt601_red(folder / "wall.avi")
    t = np.empty((12, 4))
    rigs = np.empty((12, 4), dtype=bool)
    for w in range(4):
        frames = red_frames[60 * w : 60 * (w + 1)]
        grid = frames.reshape(60, 3, 128, 4, 256).transpose(1, 3, 0, 2, 4)
        for p, cell in enumerate(grid.reshape(12, 60, 128, 256)):
            t[p, w], rigs[p, w] = visual_contact(cell)
    return t, rigs


def waveform(folder):
    x, sr = sf.read(folder / "room_mono.wav")
    assert sr == 22050 and x.ndim == 1
    return x.reshape(4, 44100)


def acoustic_contacts(x, max_peaks=12):
    win, hop, step = 280, 21, 9
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    z = abs(np.fft.rfft(frames * np.hanning(win)))[:, 2:120] ** (2 / 3)
    env = gaussian_filter1d(z / np.sqrt(z.mean(0)), 4, axis=0)
    diff = env[step:] - env[:-step]
    novelty = (diff + diff.clip(0)).mean(1) / (env[:-step].mean(1) + 0.25 * env.mean()) ** 0.86
    peaks = find_peaks(novelty, distance=46)[0]
    order = peaks[np.argsort(-novelty[peaks])]
    assert len(order) > max_peaks
    top = np.sort(order[:max_peaks])
    t = ((top + step / 2) * hop + win / 2) / 735
    return t, float(novelty[order[max_peaks - 1]] / novelty[order[max_peaks]])


def audio(folder):
    hits, ratios = zip(*(acoustic_contacts(x) for x in waveform(folder)))
    return np.array(hits), np.array(ratios)


def certificate(video, sound, tol, max_choices=50):
    """Enumerate all complete 12-panel edits over delays -6..+5 and candidate sound peaks."""
    m_peaks = sound.shape[1]
    assert sound.shape == (4, m_peaks) and m_peaks >= 9
    near = (
        abs(
            video[:, :, None, None, None]
            + np.array(DELAYS)[None, None, :, None, None]
            - sound[None, None, None, :, :]
        )
        <= tol
    )
    opt = {}
    for p, t, d, j, m in zip(*(a.tolist() for a in np.nonzero(near))):
        opt.setdefault((p, t, d, j), []).append(m)
    panel_opts = [[] for _ in range(12)]
    triples = list(itertools.combinations(range(4), 3))
    total_rows = 0
    for p, d, ts, js in itertools.product(range(12), range(12), triples, triples):
        d_bit = 1 << d
        for slots in itertools.permutations(js):
            domains = [opt.get((p, t, d, j), ()) for t, j in zip(ts, slots)]
            if not all(domains):
                continue
            for peaks_m in itertools.product(*domains):
                pk_mask = 0
                for j, m in zip(slots, peaks_m):
                    pk_mask |= 1 << (j * m_peaks + m)
                panel_opts[p].append((d_bit, DELAYS[d], js, list(zip(ts, slots, peaks_m)), pk_mask))
                total_rows += 1
    if any(len(opts) == 0 for opts in panel_opts):
        return [], {
            "tolerance_frames": tol,
            "candidate_rows": total_rows,
            "search_nodes": 0,
            "complete_edits": 0,
        }
    order_p = sorted(range(12), key=lambda p: len(panel_opts[p]))
    choices = []
    nodes = 0

    def visit(idx, used_d, used_pk, c0, c1, c2, c3, chosen):
        nonlocal nodes
        nodes += 1
        rem = 12 - idx
        if c0 > 9 or c1 > 9 or c2 > 9 or c3 > 9:
            return
        if c0 + rem < 9 or c1 + rem < 9 or c2 + rem < 9 or c3 + rem < 9:
            return
        if idx == 12:
            rows = [[0, [0], [0], [0], [0]] for _ in range(12)]
            slot_hits = [[] for _ in range(4)]
            for p, d_val, triples_pwm in chosen:
                rows[p][0] = d_val
                for w, j, m in triples_pwm:
                    slot_hits[j].append((m, p, w))
            for j in range(4):
                slot_hits[j].sort()
                for rk, (_, p, w) in enumerate(slot_hits[j], 1):
                    rows[p][w + 1] = [j + 1, rk]
            choices.append({"panels": rows})
            return
        p = order_p[idx]
        for d_bit, d_val, js, triples_pwm, pk_mask in panel_opts[p]:
            if (used_d & d_bit) or (used_pk & pk_mask):
                continue
            visit(
                idx + 1,
                used_d | d_bit,
                used_pk | pk_mask,
                c0 + (0 in js),
                c1 + (1 in js),
                c2 + (2 in js),
                c3 + (3 in js),
                chosen + [(p, d_val, triples_pwm)],
            )
            if max_choices and len(choices) >= max_choices:
                return

    visit(0, 0, 0, 0, 0, 0, 0, [])
    return choices, {
        "tolerance_frames": tol,
        "candidate_rows": total_rows,
        "search_nodes": nodes,
        "complete_edits": len(choices),
    }


def stability_certificate(
    video: np.ndarray,
    sound: np.ndarray,
    tol: float = CANONICAL_TOL,
    delta: float = PERTURBATION_BOUND,
    monte_carlo_trials: int = 200,
) -> dict:
    """Certify simultaneous existence and uniqueness at a single consistent tolerance `tol`
    for ALL adversarial timing perturbations bounded by ||dv||_inf <= delta and ||da||_inf <= delta.
    Uses only public measurements (video, sound).
    """
    choices_nom, rep_nom = certificate(video, sound, tol)
    assert len(choices_nom) == 1, f"Expected unique solution at tol={tol}, got {len(choices_nom)}"
    nominal_solution = choices_nom[0]

    # Exact existence threshold r_max: smallest tolerance admitting >= 1 complete edit
    lo_r, hi_r = 0.35, tol
    for _ in range(36):
        mid = 0.5 * (lo_r + hi_r)
        ch_m, _ = certificate(video, sound, mid, max_choices=1)
        if len(ch_m) >= 1:
            hi_r = mid
        else:
            lo_r = mid
    r_max = hi_r

    # Exact uniqueness threshold c_min: smallest tolerance admitting >= 2 complete edits
    ch_hi, _ = certificate(video, sound, 0.58, max_choices=2)
    assert len(ch_hi) >= 2
    lo_c, hi_c = tol, 0.58
    for _ in range(36):
        mid = 0.5 * (lo_c + hi_c)
        ch_m, _ = certificate(video, sound, mid, max_choices=2)
        if len(ch_m) >= 2:
            hi_c = mid
        else:
            lo_c = mid
    c_min = hi_c

    min_adj_audio_gap = float(np.min(np.diff(sound, axis=1)))
    worst_true = r_max + 2.0 * delta
    worst_competing = c_min - 2.0 * delta
    existence_margin = tol - worst_true
    uniqueness_margin = worst_competing - tol
    assert existence_margin > 0.0, f"Existence fails worst-case ±{delta} at tol={tol}: {worst_true}"
    assert uniqueness_margin > 0.0, f"Uniqueness fails worst-case ±{delta} at tol={tol}: {worst_competing}"
    assert min_adj_audio_gap > 2.0 * delta

    # Explicit check on reviewer adversarial 4-entry perturbation (zero-based indices)
    v_adv = video.copy()
    a_adv = sound.copy()
    v_adv[2, 1] -= delta
    a_adv[1, 2] += delta
    v_adv[7, 2] += delta
    a_adv[3, 1] -= delta
    ch_adv, rep_adv = certificate(v_adv, a_adv, tol)
    assert ch_adv == [nominal_solution]

    # Empirical Monte Carlo confirmation at fixed tolerance `tol`
    rng = np.random.default_rng(20261230)
    mc_pass = 0
    for _ in range(monte_carlo_trials):
        vp = video + rng.uniform(-delta, delta, size=video.shape)
        ap = sound + rng.uniform(-delta, delta, size=sound.shape)
        ch_mc, _ = certificate(vp, ap, tol, max_choices=2)
        if ch_mc == [nominal_solution]:
            mc_pass += 1
    assert mc_pass == monte_carlo_trials

    return {
        "video_decoding": f"ffmpeg -vf {BT601_FILTER} -pix_fmt rgb24",
        "canonical_tolerance_frames": tol,
        "perturbation_bound_frames": delta,
        "unperturbed_at_canonical_tol": rep_nom,
        "unperturbed_existence_threshold_r_max_frames": round(r_max, 9),
        "unperturbed_competing_threshold_c_min_frames": round(c_min, 9),
        "unperturbed_uniqueness_interval_frames": [round(r_max, 6), round(c_min, 6)],
        "worst_case_perturbed_true_residual_frames": round(worst_true, 9),
        "worst_case_perturbed_competing_residual_frames": round(worst_competing, 9),
        "consistent_tolerance_interval_under_perturbation_frames": [
            round(worst_true, 6),
            round(worst_competing, 6),
        ],
        "existence_margin_at_canonical_tol_frames": round(existence_margin, 9),
        "uniqueness_margin_at_canonical_tol_frames": round(uniqueness_margin, 9),
        "max_simultaneous_perturbation_bound_at_canonical_tol_frames": round(
            0.5 * min(tol - r_max, c_min - tol), 9
        ),
        "min_adjacent_candidate_audio_peak_gap_frames": round(min_adj_audio_gap, 6),
        "reviewer_four_entry_adversarial_perturbation_at_canonical_tol": rep_adv,
        "monte_carlo_uniform_perturbation_trials_at_canonical_tol": {
            "trials": monte_carlo_trials,
            "unique_ground_truth_passes": mc_pass,
            "pass_rate": round(mc_pass / monte_carlo_trials, 6),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("assets", type=Path)
    cli.add_argument("--tol", type=float, default=CANONICAL_TOL)
    cli.add_argument("--verify-stability", action="store_true")
    args = cli.parse_args()
    v, _ = picture(args.assets)
    a, ratios = audio(args.assets)
    choices, report = certificate(v, a, args.tol)
    assert len(choices) == 1
    payload = {"measurement": report, "reconstruction": choices[0]}
    if args.verify_stability:
        payload["stability"] = stability_certificate(v, a, tol=args.tol)
    print(json.dumps(payload, indent=2))
