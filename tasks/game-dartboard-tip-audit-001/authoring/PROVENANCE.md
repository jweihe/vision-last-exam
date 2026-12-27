# Provenance & Verification Notes — `vle/game-dartboard-tip-audit-001`

## 1. Source Attribution & License

- **Dataset:** DeepDarts Dataset (`DOI: 10.21227/be3t-1m42`, https://ieee-dataport.org/open-access/deepdarts-dataset)
- **Authors:** William McNally, Pascale Walters, Kanav Vats, Alexander Wong, and John McPhee (University of Waterloo)
- **Reference Paper:** *"DeepDarts: Modeling Keypoints as Objects for Automatic Scorekeeping in Darts using a Single Camera"*, IEEE/CVF CVPRW 2021 (`DOI: 10.1109/CVPRW53098.2021.00574`)
- **Official Keypoint Annotations:** `dataset/labels.pkl` from https://github.com/wmcnally/deep-darts
- **Public Cropped-Image Mirror:** https://huggingface.co/datasets/bhabha-kapil/Dartboard-Detection-Dataset
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**, https://creativecommons.org/licenses/by/4.0/)

## 2. Physical Curation & Anti-Leakage Construction

1. **Session Disjointness (`28` distinct physical sessions):** Each of the `28` images (`01.png`–`28.png`) comes from a distinct capture session (`15` `d2_*` mirrorless/DSLR oblique sessions on an EastPoint Derbyshire board and `13` `d1_*` overhead/oblique sessions on a Winmau Blade 5 board, including rotated sisal logo orientations). No two windows share a background frame, preventing cross-image background differencing.
2. **Native-Scale Partial Windowing & `D4` Symmetries:** Each `500 × 500` window was cut directly from the native `800 × 800` photograph without interpolation or resizing, then transformed by a deterministic `D4` rotation/reflection (`14` mirrored, `14` unmirrored across all `8` dihedral elements). All embedded darts and at least four consecutive outer rim wire numerals lie inside each window, while `84` of the `112` outer-double calibration anchors (`top_20_5`, `bottom_17_3`, `left_11_8`, `right_13_6`) project outside `[0, 499] × [0, 499]`.
3. **Wire-Clearance & Native-Resolution Visual Audit (`v0.2.0`):** Every selected dart tip is derived directly by inverting the saved window's four outer-double reference anchors (`99°, 279°, 189°, 9°`) under the `±9°` radial-wire convention (`(theta - 9.0) % 360.0 // 18.0`, verified identical to clockwise angular indexing from `top_20_5` and to `annotate.py`'s `transform(xy, angle=0)`), with `0 / 69` anchor-to-bed discrepancies and minimum true wire clearance `3.341 mm` across all non-bull throws (`2.640 mm` for the `DB` inner-bull throw). All `28` windows and all `69` needle-entry punctures were visually audited at `400%` zoom to confirm direct needle-sisal visibility, zero faces/PII (`strict_zero_face`), and pure `IHDR`/`IDAT`/`IEND` lossless PNG encoding with zero EXIF or ancillary metadata chunks.
4. **Measurement-Uncertainty Validation & Capability Classification (`III. Super-Decoding`):**
   - **Capability (`III. Super-Decoding`):** Aligned `[metadata].capability` in `task.toml` to `III. Super-Decoding`, reflecting the task's core bottleneck of decoding hidden 8-DOF planar projective homography (with `84 / 112` off-frame outer-double calibration anchors), `D4` mirror chirality, 3D barrel-to-needle sisal puncture parallax, and regulation bed scoring from cropped photographs.
   - **Quantitative Keypoint Uncertainty Validation (`authoring/keypoint_uncertainty_audit.py` -> `authoring/keypoint_uncertainty_audit.json`):** Reference keypoints originate from single-pixel-nudged manual annotations (`adjust_xy` in DeepDarts `annotate.py`). Across all `28` released windows:
     1. Overdetermined 5-point coplanar projective check: fitting the 4-point planar homography `H_4` from the four outer-double rim wire intersections alone (`top_20_5`, `bottom_17_3`, `left_11_8`, `right_13_6`) and intersecting the orthogonal `P^2` spider-wire diameters matches the stored `bull` center to `0.0003 px` RMS (`0.0006 px` max).
     2. Simultaneous Monte Carlo perturbation audit (`500` trials each, independently perturbing all `140` reference anchors and all `69` dart needle punctures): at `sigma = 1.0 px` (`~1.25 px` mean 2D radial jitter, matching DeepDarts single-pixel `adjust_xy` precision), **`100.0%` (`34,500 / 34,500`)** of perturbed dart evaluations preserve the exact regulation `bed` token and **`100.0%` (`500 / 500`)** of full 28-window submissions pass the verifier (`worst-trial anchor RMS = 1.67 px <= 5.0 px`, `worst-trial tip error = 4.79 px <= 8.0 px`); even at `sigma = 1.5 px`, bed invariance remains **`99.97%` (`34,490 / 34,500`)** and verifier pass rate remains **`98.0%`**, while barrel-nose parallax clicks (`16–35 px` offset), isotropic circle fits, mirror-chirality inversions, and all `10` classical CV baselines score `reward = 0` (`uniqueness_audit.json`).

## 3. Sterile Airgapped Frontier Evaluations (`TASK_DESIGN.md §2.2`)

All blind runs exposed only `instruction.md` and `environment/assets/boards/01.png`–`28.png` in an isolated workspace with `web_search` disabled (`0` web searches verified across the execution trace), withholding `tests/`, `solution/`, `authoring/`, `task.toml`, and `NOTICE`:

| Model | Effort / Mode | Anchor RMS (`<= 5.0 px`) | Anchor Max (`<= 9.0 px`) | Exact Visits / 28 | Exact `visit_score` / 28 | Matched Darts / 69 | Reward |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (`solution/solve.sh`) | Reference | `0.000 px` | `0.000 px` | `28` | `28` | `69` | `1` |
| `gpt-6.3-astra` | `xhigh`, `web_search=0` | `1.816 px` | `6.675 px` | `25` | `27` | `66` | `0` |
| `gpt-6.3-astra` | `high`, `web_search=0` | `2.099 px` | `5.538 px` | `22` | `25` | `64` | `0` |
| `gemini-4-neon` | `high`, `web_search=0` | `1.712 px` | `4.767 px` | `18` | `27` | `57` | `0` |

- **Reproducible `xhigh` artifacts:** `authoring/blind_astra_xhigh_answer.json` (`SHA-256: 78eda9370d47677af991aff2e38fa70d6a80de329c96902f50ac2ff54930a039`), `authoring/blind_astra_xhigh_report.json`, and `authoring/blind_astra_eval.json`.
- **Visual & geometric failure attribution (`gpt-6.3-astra xhigh`):** Increasing reasoning effort from `high` to `xhigh` improved projective homography accuracy (`1.816 px` RMS across all `140` anchors including `84` off-frame outer-double intersections) and eliminated `high`'s 2-dart shadow false positive (`06.png`) and flight-wing latch (`10.png`), yielding `69` detected darts (`27 / 28` exact `visit_score` totals, `66 / 69` matched tips). However, `xhigh` still scored **`reward = 0`** on three visits dominated by 3D barrel occlusion and oblique needle parallax: (1) **`22.png`** (`47` predicted vs `95` GT; `21.26 px` error shifting an occluded `T19` needle `[219.05, 274.24]` along the overlapping shaft into `T3` `[220, 253]`), (2) **`07.png`** (`11.55 px > 8.0 px` barrel-nose foreshortening bias on a stacked double-`OB` throw), and (3) **`25.png`** (`11.68 px > 8.0 px` oblique barrel-cone taper offset on `S6`).
