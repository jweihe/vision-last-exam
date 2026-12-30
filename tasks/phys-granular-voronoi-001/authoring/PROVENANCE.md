# Granular shear reconstruction, version 4 (`v0.4.0`)

## 1. Recording and attribution

Cecilio Tapia Ignacio, Ruben Fossion, Donato Valdez-Perez, Martha Galaz Larios and Francisco López González (2026). *Experimental data on the structural order of soft particles for vibrated granular systems subjected to cyclic shear (shear frequency of 0.1 Hz and vibrated reference without shear).* [Zenodo, version DOI 10.5281/zenodo.22117193](https://doi.org/10.5281/zenodo.22117193). The recording and this cropped adaptation are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors have no implied involvement in or endorsement of this benchmark.

The record links to C. Tapia-Ignacio, R. Y. M. Fossion and F. López-González, [Mechanical annealing in a soft granular layer under cyclic shear at varying frequencies](https://doi.org/10.1038/s41598-026-39600-6), *Scientific Reports* **16**, 9067 (2026). Section 5 of the dataset README identifies the 30 fps recording used for the paper's accelerated supplementary movie. The full-rate recording supplies the 30 Hz native identity witness. The task clips sample a smoothly varying-rate interval at 10 Hz. Published particle coordinates and triangulations play no role in the answers.

The source is [MVI_0959_prueba1_cutted.mp4](https://zenodo.org/records/22117193/files/MVI_0959_prueba1_cutted.mp4), 1,935,478,380 bytes. Zenodo lists MD5 `48afc57ef508dc99a0da21d4a21b7f81` for the complete file. The builder (`authoring/recording.py`) validates the three byte ranges it actually uses by SHA-256.

## 2. Variable-rate `10 Hz` oblique pinhole export (`v0.4.0`)

The frame numbers in `recording.py` are zero-based and inclusive. Before slicing, `stabilize_interval` removes `> 1.56 Hz` rigid table-shaker crystal-clock jitter continuously at `30 Hz`, `flat_deflicker_per_frame_2d` normalizes per-frame 2D spatial illumination domes (`σ = 32 px`) and high-frequency contrast across the pure-interior grain bed `[84..412, 104..426]` (eliminating both AC lamp flicker and `3.20 Hz` shaker-induced spatial rocking illumination gradients), and `sample_continuous_lagrangian` resamples the stabilized `30 Hz` stream at fractional native timestamps using a compact symmetric 7-tap (`±3` native frame) Kaiser–sinc optical-flow Lagrangian filter so consecutive clips separated by blackouts share zero overlapping source frames.

- **Aperiodic pure-shear $C^1$ variable-rate `10 Hz` timeline with convex mid-stroke arches**: `DTAU(m)` is a $C^1$ monotone-piecewise-cubic Hermite (`PchipInterpolator`) drive-rate schedule parameterized in pure-shear strain arc-length across `M_TOT = 359` master frames (`T_NAT` starting at native frame `376.6`, `DTAU ∈ [0.747, 8.482]` native `30 Hz` frames per `10 Hz` sample, aperiodic turning points `m = [14, 51, 121, 197, 271, 351]` with irregular spacings `[37, 70, 76, 74, 80]` frames). The `12` main-interval clips span master indices `m = 64..347` (`284` master frames), omitting `77` frames across `11` blackouts (`[8, 6, 6, 8, 6, 6, 8, 6, 7, 8, 8]`) — combining **four convex mid-stroke quadratic drive-rate arches** (`Seams 1, 4, 7, 10`, all `gt = 8`) with **seven mid-stroke plateaus** (`Seams 2, 3, 5, 6, 8, 9, 11`) — and retaining `207` visible frames (`10` frames in overhead anchor `clip_09`, `17–25` frames across the `10` interior clips, and `9` frames in terminal `clip_10`) with **only `3` visible shear-reversal turning points** (`m = 121, 197, 271`).
- **Later-cycle distractors**: `clip_13` (`12` frames) and `clip_03` (`16` frames), totaling `235` frames (`23.5 s` at `10 fps`, `2,851,250` bytes / `2.72 MiB` total across all `15` workspace files).
- **Optically continuous oblique pinhole cameras (`F_CAM = 270.0 px`, zero source-lattice moiré)**:
  - `anchor` (`clip_09`) views the horizontal shear table straight down (`tilt = 0°`, `d4_code = 0`, square isotropic pixels).
  - All `13` other clips image the horizontal grain bed through fixed oblique pinhole cameras with focal length `F_CAM = 270.0 px` and principal point `(151.5, 151.5)` (`304 × 304`), with optical-axis tilt `20.5°–23.5°` in arbitrary `0°–360°` azimuths (zero torsion around the viewing axis), all `8` discrete `D4` sensor orientations, camera distance/zoom variations (`s_crop ∈ [204.2, 215.5]`), lateral camera pan, and linear contrast/brightness changes.
  - Prior to projective resampling, each native ROI is upsampled `4×` via $C^\infty$ 2D real-FFT zero-padded bandlimited trigonometric interpolation (`fft_upsample_4x`) followed by a `σ = 0.62 px` optical diffraction PSF and deterministic `σ = 0.55` DN per-frame sensor shot noise, eliminating bicubic source-pixel spline derivative kinks.
  - Relative to the overhead anchor plane, the `13` oblique views introduce **`28.02–56.21 px` non-similarity projective keystone distortion** (`27.32–47.09 px` non-affine quadratic keystone bow even against an unconstrained `6-DoF` affine fit), while `100%` of every camera's footprint remains strictly inside the pure-interior grain bed (`mx ∈ [102, 426]`, `my ∈ [82, 414]`, zero apparatus wall, zero bare floor, `strict_zero_face`).
  - All four simple clip-level summary statistics (`median_detection_count`, `green_mean`, `green_std`, `clip_length`) of both later-cycle distractors lie strictly inside the `[min, max]` range of the `12` main-interval clips.

## 3. Full-rate `30 Hz` identity check

`native_tracks` tracks the stabilized `30 Hz` recording continuously across all `1,313` native frames (`48..1360`) prior to temporal censoring, oblique projective warping, or H.264 encoding:

- **Continuous deduplicated cohort**: `382` tracked grains with maximum single-frame step `3.368 px` (`< 4 px`), minimum inter-grain separation `13.300 px` (`2 × max_step < min_sep`), and minimum nearest-alternative margin `10.448 px`.
- **Tagged subset (`P01`–`P35`)**: minimum clip-border clearance `14.933 px` across all `207` visible frames, and minimum terminal `8 px`-grid rounding clearance `1.391 px` in the final frame of `clip_10`.
- **Queried Delaunay pairs (`E01`–`E36`)**: evaluated on horizontal table-plane coordinates (`8` recorded gain/loss transitions across `36` pairs), producing identical collapsed `"+/-"` histories across the entire angular hysteresis band `margin ∈ [7°, 19°]` (nominal specification `13°`, i.e., `<= 167°` present / `>= 193°` absent).

## 4. Public-asset reconstruction and ablations (`uniqueness_audit.json`)

Because each oblique pinhole inverse homography factors around the principal point `(151.5, 151.5)` as $H_k^{-1} = T_{\text{pan}}(\Delta c_{x,k}, \Delta c_{y,k}) \cdot H_{\text{intrinsic}}(\log s_k, t_{x,k}, t_{y,k}, \text{code}_k)$ up to a constant 2D table-plane shift, camera pan decouples from projective keystone rectification. `authoring/reference_solver.py` reconstructs the full answer from the public `/workspace/` files alone using two independent grain detectors (`template` normalized cross-correlation with Hungarian assignment, and `gaussian` green-peak centroiding with greedy nearest assignment):

1. **Stage 0 & Stage 1 (Coordination-shell pre-rectification & chronology DP)**: Fits a 3-parameter single-clip first-shell isotropic spacing rectifier per clip, extracts radial per-grain disk descriptors strictly inside the true camera FOV, searches all `14 × 13` directed pairs over `12` gaps × `3` scales × `8` `D4` symmetries × `137 × 137` shifts via 4-channel FFT cross-correlation, and solves exact subset dynamic programming over all `3,113,510,400` anchored length-12 paths:
   - **Chronology margin**: **`+0.6637` (`template`) and `+0.5880` (`gaussian`)**; forced-distractor exclusion margins **`+1.6937` / `+1.6767` (`template`)** and **`+1.7085` / `+1.6519` (`gaussian`)**.
   - **Exact discrete `D4` recovery**: `12 / 12` clips on both detectors.
2. **Stage 2 (MAD-weighted non-plastic core decoupled `33`-intrinsic + `33`-seam bundle adjustment & 2nd-order pure-shear Obrechkoff–Hermite pre-bridging)**: Using cross-architecture bit-exact FFmpeg frame decoding (`-flags +bitexact -sws_flags +bitexact+accurate_rnd+full_chroma_int`) and portable single-threaded OpenCV kernels (`IPP` disabled), `reconstruct` jointly refines `(log_sc_k, tx_k, ty_k)` for the `11` oblique main clips and `(dx_s, dy_s, h_s)` across the `11` seams using MAD-trimmed non-plastic core grain correspondences, suppressing `28.0–56.2 px` keystone distortion down to **`<= 2.018 px` (`template`) and `<= 3.468 px` (`gaussian`)**. Across each seam, `score_seam_matched_hermite` first estimates internal per-clip pure-shear kinematics strictly within each clip to 2nd-order pre-bridge the 12-gap 4-channel FFT and radius-capped (`4.5 × sc_unit`, `r < 146 px`) Hungarian cohort assignment, fits the 2D deviatoric pure-shear boundary velocity and boundary acceleration fields over the last/first `8` frames of the matched co-visible cohort, and bridges candidate blackout durations $h = g + 1$ via the 2nd-order Obrechkoff–Hermite rule $\Delta\mathbf{x}(h) = \tfrac{1}{2} h (\mathbf{v}_L + \mathbf{v}_R) + c_2 h^2 (\mathbf{a}_L - \mathbf{a}_R)$ (`c2 = 0.295` accounting for 7-tap Kaiser–sinc boundary smoothing):
   - **Blackout durations**: **`11 / 11` within `±1` frame** on both detectors (`template`: `[9, 5, 5, 7, 6, 6, 9, 5, 6, 8, 8]`, `gaussian`: `[9, 6, 5, 8, 5, 5, 7, 5, 7, 8, 8]` vs `[8, 6, 6, 8, 6, 6, 8, 6, 7, 8, 8]`; **`Seam 1` nominal outside-`±1` margin `+0.2694` on `template` and `+0.6252` on `gaussian`**; minimum outside-`±1` margin across all `11` seams **`+0.0680` on `template` and `+0.0928` on `gaussian`**).
   - **Tracking & scoring**: `100%` mutual nearest-neighbor agreement across all `7,245` (`207 × 35`) visible tag observations (`median raw distance = 0.365 px`, `terminal max raw distance = 1.195 px`), minimum blackout identity margin **`11.132 px` (`template`) / `9.245 px` (`gaussian`)**, exact `35 / 35` terminal positions, and exact `36 / 36` Delaunay neighbor-change pairs (`reward = 1` on both detectors).
3. **Diagnostic ablations (`reward = 0`)**:
   - `first_order_constant_velocity` (full 3D pinhole rectification + exact order + per-grain linear velocity bridging, omitting 2nd-order pure-shear Hermite acceleration bridging across the 4 convex drive-rate arches): `7 / 11` gaps within `±1` (`[10, 5, 5, 11, 5, 6, 5, 6, 6, 9, 6]` vs `[8, 6, 6, 8, 6, 6, 8, 6, 7, 8, 8]`, failing Seams 1, 4, 7, and 11 by `2–3` frames), `reward = 0`.
   - `unrectified_d4_similarity` (omits 3D pinhole tilt `tx = ty = 0` while keeping velocity bridging, optimal `D4`, isotropic scale, and 2D shift): `2 / 11` gaps within `±1`, `32 / 35` wrong terminal IDs (`6,294 / 7,245` wrong tag-frames), `reward = 0`.
   - `unrectified_delaunay_only` (oracle order, oracle gaps, and oracle 35-grain trajectories, omitting table-plane pinhole rectification only when computing Delaunay angles): `9 / 36` wrong neighbor-change pairs, `reward = 0`.
   - `compensated_lucas_kanade` (`D4`-aligned pyramidal Lucas–Kanade optical flow with Hungarian snapping across blackouts): `34 / 35` wrong terminal IDs (`6,094 / 7,245` wrong tag-frames), `reward = 0`.
   - `static_no_velocity` (`v = 0` seam alignment + midpoint gap prior `10`): `0 / 11` gaps within `±1`, `reward = 0`.

## 5. Outside-`±1` competing-gap margins and center-perturbation stability (`seam_margin_perturbation_audit.json`)

### 5.1 Archived `v0.2.0` audit on the four seams missed by `gpt-6.3-astra (high)`

In the `v0.2.0` overhead `gpt-6.3-astra (high)` run (`reward = 0`, `ordered_clips: 12/12`, `terminal_positions: 35/35`, `neighbor_changes: 36/36`), the model overestimated four blackout durations by `+2` frames (`1`-based Seams `2, 4, 7, 10`, predicting `[13, 13, 14, 15]` vs ground truth `[11, 11, 12, 13]`) because it inferred gap durations from a global 1D sinusoidal shear-phase curve rather than 2D non-affine velocity-bridged constellation correlation. Across `100` Monte Carlo trials per `σ` (`v0_2_0_high_run_four_missed_seams_audit` in `authoring/seam_margin_perturbation_audit.json`):

| Seam (`1`-based) | Clip pair | True gap `g*` | `high`-run prediction | Best competing gap outside `±1` (`template` / `gaussian`) | Outside-`±1` margin (`template` / `gaussian`) | `σ = 0.10 px` `±1` pass rate | `σ = 0.25 px` `±1` pass rate | `σ = 0.50 px` `±1` pass rate (`template`) |
|---:|---|---:|---:|---|---:|---:|---:|---:|
| **Seam 2** | `clip_01 -> clip_11` | `11` | `13` (`+2`) | **`13` / `13`** | **`+0.044432` / `+0.041319`** | `100%` | `100%` | `100%` |
| **Seam 4** | `clip_08 -> clip_05` | `11` | `13` (`+2`) | **`9` / `9`** | **`+0.036890` / `+0.040908`** | `100%` | `100%` | `98%` |
| **Seam 7** | `clip_06 -> clip_14` | `12` | `14` (`+2`) | **`14` / `10`** | **`+0.078415` / `+0.080668`** | `100%` | `100%` | `100%` |
| **Seam 10** | `clip_02 -> clip_04` | `13` | `15` (`+2`) | **`15` / `15`** | **`+0.041335` / `+0.042719`** | `100%` | `100%` | `92%` |

### 5.2 Archived `v0.3.0` 11-seam perturbation audit (identifying the Seam 1 bottleneck)

On `v0.3.0` (`v0_3_0_oblique_pinhole_304x304_detectors` in `authoring/seam_margin_perturbation_audit.json`, `25` trials per `σ`), `Seam 1` (`clip_09 -> clip_01`, `gt = 8`, 6-frame overhead anchor across a PCHIP drive-rate minimum) had a tight nominal outside-`±1` margin of `+0.0090` (`template`) / `+0.0103` (`gaussian`) and passed `88% / 88%` at `σ = 0.10 px` but only `16% / 8%` (`4/25` and `2/25`) at `σ = 0.25 px`, motivating the `v0.4.0` clip-window expansion (`10`-frame overhead anchor `clip_09`, `207` main frames) and 2nd-order pure-shear Hermite arch schedule.

### 5.3 Hardened `v0.4.0` pure-shear Hermite-arch 11-seam competing gaps, `σ` sweeps, and empirical joint `(localization + rectification)` perturbation stability

In `v0.4.0` (`v0_4_0_hermite_arch_oblique_pinhole_detectors` in `authoring/seam_margin_perturbation_audit.json`, `100` Monte Carlo trials per setting), `seam_margin_audit.py` evaluates both:
1. **Isotropic table-plane center-noise sweeps** (`σ ∈ {0.10, 0.25, 0.50, 0.75, 1.00} px` injected independently into every grain center in every frame prior to cohort tracking, pure-shear velocity/acceleration fitting, and 2nd-order Hermite FFT scoring); and
2. **Empirically calibrated joint `(localization + rectification)` perturbation** (`100` trials simultaneously injecting the measured within-clip raw detector localization jitter `σ_loc = 0.1097 px` per axis on `template` / `0.0947 px` on `gaussian` across `28,023` / `28,832` track residuals **and** independent per-clip 3-parameter oblique-pinhole intrinsic perturbations `Δ(log s, t_x, t_y) ~ N(0, diag([0.00166, 0.00178, 0.00265]²))` calibrated from the empirical RMS discrepancy between `template` and `gaussian` intrinsic bundle-adjustment solutions):

| Seam (`1`-based) | Clip pair | True gap `g*` | Predicted gap (`template` / `gaussian`) | Competing gap outside `±1` (`template` / `gaussian`) | Nominal `±1` vs outside-`±1` margin (`template` / `gaussian`) | `σ = 0.10 px` `±1` pass rate (`template` / `gaussian`) | `σ = 0.25 px` `±1` pass rate (`template` / `gaussian`) | Empirical joint `(loc + rect)` `±1` pass rate (`template` / `gaussian`) |
|---:|---|---:|---|---|---:|---:|---:|---:|
| **Seam 1** | `clip_09 -> clip_01` | `8` | `9` / `9` | `10` / `10` | **`+0.2694` / `+0.6252`** | **`100%` / `100%`** | **`85%` / `99%`** | **`98%` / `100%`** |
| **Seam 2** | `clip_01 -> clip_11` | `6` | `5` / `6` | `8` / `8` | `+0.2927` / `+0.1515` | `100%` / `100%` | `100%` / `99%` | `100%` / `98%` |
| **Seam 3** | `clip_11 -> clip_08` | `6` | `5` / `5` | `8` / `8` | `+0.4753` / `+0.4243` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` |
| **Seam 4** | `clip_08 -> clip_05` | `8` | `7` / `8` | `6` / `6` | `+0.8124` / `+1.2803` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` |
| **Seam 5** | `clip_05 -> clip_12` | `6` | `6` / `5` | `8` / `8` | `+0.1959` / `+0.4277` | `100%` / `100%` | `99%` / `100%` | `99%` / `100%` |
| **Seam 6** | `clip_12 -> clip_06` | `6` | `6` / `5` | `8` / `8` | `+0.2439` / `+0.4177` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` |
| **Seam 7** | `clip_06 -> clip_14` | `8` | `9` / `7` | `10` / `6` | `+0.7412` / `+0.6405` | `95%` / `94%` | `70%` / `50%` | `89%` / `71%` |
| **Seam 8** | `clip_14 -> clip_07` | `6` | `5` / `5` | `8` / `8` | `+0.4457` / `+0.4553` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` |
| **Seam 9** | `clip_07 -> clip_02` | `7` | `6` / `7` | `5` / `5` | `+0.0680` / `+0.0928` | `100%` / `100%` | `94%` / `92%` | `89%` / `98%` |
| **Seam 10** | `clip_02 -> clip_04` | `8` | `8` / `8` | `6` / `6` | `+1.2023` / `+1.1624` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` |
| **Seam 11** | `clip_04 -> clip_10` | `8` | `8` / `8` | `6` / `10` | **`+0.1822` / `+0.1918`** | **`99%` / `100%`** | **`94%` / `98%`** | **`94%` / `91%`** |

Compared with `v0.3.0`, **Seam 1 (`clip_09 -> clip_01`)** improves its nominal outside-`±1` margin by **`30×–60×`** (`+0.0090 / +0.0103` -> **`+0.2694 / +0.6252`**), raises its `σ = 0.25 px` `±1` pass rate from `16% / 8%` to **`85% / 99%`**, and passes **`98% / 100%`** of trials under empirically calibrated joint raw-localization + 3-parameter pinhole-rectification uncertainty (`95% / 94%` all-11-seam joint pass rate at `σ = 0.10 px`, and `73% / 64%` all-11-seam joint pass rate under empirical joint perturbation). On **Seam 11 (`clip_04 -> clip_10`, `gt = 8`)** — the sole seam missed by `gpt-6.3-astra (xhigh)` on `v0.4.0` (`pred = 6`) — both public detectors recover the exact duration (`template = 8`, `gaussian = 8`) with nominal outside-`±1` margins **`+0.1822` / `+0.1918`**, **`99%` / `100%`** `±1` pass rates at `σ = 0.10 px`, **`94%` / `98%`** at `σ = 0.25 px`, and **`94%` / `91%`** under empirical joint `(localization + rectification)` perturbation.

## 6. Offline `gpt-6.3-astra (xhigh, web_search="disabled")` blind evaluation (`§2.2`)

An isolated offline `gpt-6.3-astra (xhigh)` trial on frozen `v0.4.0` (`codex exec --skip-git-repo-check --ephemeral --no-subagents -s workspace-write -m gpt-6.3-astra -c 'model_reasoning_effort="xhigh"' -c 'web_search="disabled"'`, `0` web searches, `0` accesses outside the sterile workspace containing only `clip_01.mp4`..`clip_14.mp4` and `queries.json`, `75` shell commands over `20m19s`) was graded with `tests/test.sh`:

- **Submitted answer**: `authoring/blind_astra_xhigh_answer.json` (`3,113` bytes, SHA-256 `0521cbb1aa0b4945a6e67fcc8ea8fbc09f69facaf501678afbd5eb0e9e35692a`)
- **Official verifier report**: `authoring/blind_astra_xhigh_report.json` (`{"reward": 0, "correct": {"ordered_clips": 12, "gap_frames": 10, "terminal_positions": 35, "neighbor_changes": 36}}`)
- **Visual and kinematic error explanation**:
  - `xhigh` solved all `11` oblique pinhole camera poses (`F_CAM = 270 px`, principal point `(151.5, 151.5)`), `D4` orientations, distractor exclusions and chronology (`12/12`), tracked all `35` seeded grains across every blackout to their exact rounded terminal positions (`35/35`), and computed exact table-plane rectified Delaunay opposite-angle hysteresis transitions (`36/36`).
  - Its initial 1st-order constant-velocity probe predicted `gaps = [10, 6, 6, 10, 6, 6, 10, 5, 6, 8, 6]` (`7/11` within `±1`, failing `Seams 1, 4, 7, 11` by `±2` frames across the convex mid-stroke drive-rate arches — matching our `first_order_constant_velocity` ablation).
  - To bridge drive-rate curvature across the arches, `xhigh` replaced discrete per-grain constellation bridging with a **1D stationary Gaussian-Process speed-interpolation solver** over dense pyramidal Lucas–Kanade optical-flow speed norms (`19×19`, `27×27`, and `35×35` windows) conditioned on a constant global mean speed prior of `0.115`. While this pulled `Seams 1–10` within `±1` frame (`[7, 7, 7, 7, 6, 6, 8, 6, 7, 7]` vs `[8, 6, 6, 8, 6, 6, 8, 6, 7, 8]`, including revised `Seam 1` at `pred = 7` vs `gt = 8`), it failed on **Seam 11 (`clip_04 -> clip_10`, `pred = 6` vs `gt = 8`, `-2` frames -> `reward = 0`)** for two coupled visual-kinematic reasons:
    1. Large-window (`27×27` and `35×35`) pyramidal Lucas–Kanade spatial averaging across the `9`-frame terminal clip `clip_10` (`m = 339..347`, ending `4` frames before the `m = 351` shear-reversal turning point and overlapping `clip_04` on an eccentric `~35`-grain subfield across opposing `23.0°` vs `22.5°` oblique tilts) distorted its cross-clip scale correction by `-1.95%` and collapsed its raw step estimate $t = g + 1$ from `7.07` (at `19×19`) down to `5.59–6.21` (at `35×35`); and
    2. Stationary GP mean-reversion toward the global positive speed prior `0.115` overestimated blackout speed as `clip_10` decelerated into the `m = 351` turning point, pulling $\Delta t = d / \bar{u}$ down to `gap = 6` (outside accepted `7–9`), whereas both discrete subpixel 2nd-order pure-shear Hermite grain-constellation solvers (`template = 8` exact, `gaussian = 8` exact) score `reward = 1`.
  - *(Historical traceability)* The earlier `v0.2.0` (`gpt-6.3-astra high`, `7/11` gaps, `reward = 0`) and `v0.3.0` (`gpt-6.3-astra xhigh`, `10/11` gaps, `Seam 1` `pred = 6` vs `gt = 8`, `reward = 0`, commit `a4b1f244a2b514ab6394d03e7faecb986d56f053`) runs remain archived in `authoring/blind_astra_eval.json`.

## 7. Reproduction

Use Python 3.11 with NumPy, SciPy, OpenCV headless, imageio-ffmpeg and ffprobe on `PATH`:

```bash
python3 authoring/build_assets.py --audit-only
python3 -I authoring/reference_solver.py --output /tmp/template.json
python3 -I authoring/reference_solver.py --detector gaussian --output /tmp/gaussian.json
python3 authoring/seam_margin_audit.py --trials 100
```

To rebuild all 14 oblique-pinhole clips, native `30 Hz` witness tracks, self-contained `solution/solve.sh`, `tests/gt.json`, and `authoring/uniqueness_audit.json` from the deposited Zenodo recording:

```bash
python3 authoring/build_assets.py --source /path/to/MVI_0959_prueba1_cutted.mp4 --refresh
```
