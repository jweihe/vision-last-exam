# Reconstructing air hockey returns from event-camera recordings

## Source and rights

Luna Gava, Italian Institute of Technology, released [PUCK: Parallel Surface and Convolution-kernel Tracking for Event-Based Cameras](https://zenodo.org/records/11371798) on 28 May 2024 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [record metadata](https://zenodo.org/api/records/11371798) lists Marco Monforte and Massimiliano Iacono as contributors and Arren Glover and Chiara Bartolozzi as supervisors. The DOI in this record, [10.48550/arXiv.2205.07657](https://doi.org/10.48550/arXiv.2205.07657), identifies the related paper. The source identifier for the data is Zenodo record 11371798. See the root NOTICE for attribution and changes.

A real 640 × 480 event camera on an iCub recorded a puck sent across an air hockey table by a human player. The input uses seven of the static-camera recordings, numbered 3 through 9. There are no simulated trajectories, rendered objects, drawn outlines or interpolated frames. The time bins below display the measured sensor changes directly. The pair of source platform and identifier is absent from the 122 manifests in the frozen v0.1 registry.

## From events to the video

Download [air-hockey-datasets.zip](https://zenodo.org/records/11371798/files/air-hockey-datasets.zip?download=1). Zenodo reports 791,392,590 bytes and MD5 `d9622cffd9101e1e674e652dbf15d6b4`. For this build, HTTP ranges supplied the ZIP directory and the complete selected members. ZIP CRC and the 14 member-level SHA-256 values in `build_assets.py` verify the actual inputs. The builder accepts the complete archive.

1. Each `static_camera/<recording>/data/data.log` contains YARP address-event packets. The builder unquotes the binary payloads and interprets each four-byte little-endian word. The low bit is polarity, bits 1–10 are the sensor column, bit 11 is constant, and bits 12–21 carry the row. Use each packet's arrival stamp relative to the first packet in its recording.
2. Tick n contains packets in the half-open interval from (n − 0.5)/100 to (n + 0.5)/100 seconds. Only sensor rows 80 through 351 and columns 0 through 639 are retained. Each pixel records its last observed polarity in that interval, with 0 and 255 for the two polarities and 127 for an inactive address. Packet timing limits sub-frame precision. This is a 100 Hz presentation of asynchronous recordings.
3. `CUTS` lists recording number, last approach tick and omitted count for each of the 32 returns. `UNMATCHED` identifies first departure ticks from eight additional returns. A fixed random seed independently shuffles the 32 approaches and 40 departures. All windows are eight ticks long. All 1,148 source ticks are disjoint, including 572 hidden ticks. The video contains no intact turn. Four of the selected returns hit the left side before the lower end. Their missing intervals cover both contacts. Candidate windows were screened for visible motion, consistent source annotations and stable reconstruction. The eight extra departures were selected for their proximity to other trajectories. Performance figures describe this selection.
4. The only agent asset is a silent, lossless H.264 MP4, 640 × 272 at 100 fps, lasting 5.76 seconds. All 576 decoded frames were distinct and each matched its sensor bin pixel for pixel. The build strips metadata and SEI. ffprobe found one video stream with only structural container fields for brands, handler, vendor and undefined language. A second build reproduced the 142,995-byte MP4, key and oracle byte for byte. Video SHA-256 is `ed084e6aafc5c13c424620d142357e762114a1191abf8c32e369c8caa5531a6a`.
5. Face review covered every output frame. Four ordered contact sheets showed a 100 × 100 neighborhood around the median active location of each frame. At most one active pixel per frame lay more than 45 pixels from that median. The full-frame union and all peripheral activity were also checked. The fixed crop contains the playing surface and no human faces. For physical review, seven-tick strips at all 32 turns and the complete bank sequences were examined in the uncut recordings.

## Independent target

The answer comes from source chronology and `ground_truth.csv`. These files contain six columns. The first is time, the next two give row limits, the following two give column limits, and the last is unused. The row and column convention was checked on all 1,148 selected ticks against actual event positions. Median center discrepancy was 1.81 pixels, rising to 222.09 pixels if the axes were exchanged.

For each uncut sequence, the target is the first maximum of the mean of the row limits. Thirty returns have a unique maximum and two have a two-tick plateau. The earliest-maximum rule resolves both. The horizontal target is the mean of the column limits at that tick, rounded half up. The ground truth is a discrete image-plane reversal as defined in the task. Packet timing and the spatial distribution of the edge events limit measurement precision. For example, a check using the uncut frames and a simple mean of the two event lobes locates 31 peaks within one tick of the annotation. For recording 3, tick 623, this particular detector reaches its peak two ticks late. The independent reconstruction from the separated fragments stays within tolerance for all 32.

The missing lengths and correspondence follow directly from the original disjoint time intervals. The builder computes the labels independently from the visual fit. The static oracle writes those labels. The verifier reads the key outside the agent workspace and requires every constraint to hold.

## Video-only reconstruction

The independent solver reads only `input.mp4`. It estimates puck positions by giving the two polarity lobes equal weight. Each fragment is indexed from the end nearest the missing interval. Motion toward the camera produces substantial changes in projected speed. Across a reversal the impulse also changes the velocity.

For image point (x, y), the solver fits a straight track in coordinates proportional to (x − 320, y − 220) / (h + y) separately on each side. Each track is extrapolated to an effective turn locus y = c − k ((x − 320) / 300)². The apparent intersection can lie below the observed center peak because the puck reverses over a finite portion of its trajectory. A leftward continuation beyond column zero predicts a bank. The model folds its horizontal overshoot back with a fitted scale and adds a fitted travel-time offset. These two empirical quantities describe the observed transfer at the side. Neither an exact coefficient of restitution nor an individual spin estimate is required.

Let Δx be the discrepancy between the predicted turn columns of the two fragments. Let Δt be their summed predicted transit times minus the proposed frame separation, which equals one plus the missing count. Each candidate triple has cost (Δx / w)² + (Δt / 0.95)². The horizontal scale w is 4 pixels for a direct return and 8 for a bank, allowing for additional uncertainty at the unobserved side contact.

All five parameters are estimated jointly across the blinded fragments. The search starts at 16 combinations of side transfer and time offset. Each searches 14 horizon values and 22 end positions, reselecting durations and assignments at every evaluation. The three best settings per initialization alternate least squares and discrete assignment until stable or eight updates. Seven of the 16 initializations found the same lowest-cost ledger. The fitted values were h = 272.734, c = 235.503, k = 5.480, transfer = 0.508 and extra time = 1.086 ticks. The next distinct ledger across the refits cost 3.915 more. Tick and column predictions use the mean of the two side estimates after enforcing the selected duration.

## Uniqueness checks

- **Constructive elimination.** Of 6,400 possible approach, departure and duration triples, 38 satisfy |Δx| ≤ 1.5w and |Δt| ≤ 1.1 ticks. An approach with only one feasible triple must take it. Removing its approach and departure repeatedly forces all 32 choices, leaving eight unused departures. The audit gives the elimination order. The largest selected discrepancies are 4.379 pixels and 0.966 ticks.
- **Assignment certificate.** After minimizing over durations for each pair, solve the rectangular linear assignment. Every other injection omits at least one winning edge. Forbidding each winning edge and solving again gives a smallest cost increase of 4.359. Holding the assignment fixed, the cheapest alternative duration raises the cost by 10.119. The nearest duration boundary is 1.035 ticks away.
- **Perturbation bound.** A competitor differing in m associations can gain at most 2mε if every triple cost changes by at most ε. Increasing each selected pair cost by 2ε and resolving the assignment tests every such competitor simultaneously. The original assignment remains unique for ε below 1.134. The fixed-assignment duration margin also exceeds twice that bound.

The two discrete tests certify uniqueness conditional on the fitted model. The extra starts test the continuous fit empirically. The physical targets are fixed independently by source chronology and annotations. Monocular fragments alone cannot establish uniqueness over arbitrary unobserved forces. The scoring tolerances intentionally accept nearby estimates.

## Checks and reproduction

Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, OpenCV 5.1.0, imageio-ffmpeg 0.8.2 and FFmpeg 9.0 were used. From the task root, run the following with those packages installed. The last line optionally rebuilds from the archive into a separate directory.

```sh
work=$(mktemp -d)
cp authoring/reference_solver.py environment/assets/input.mp4 "$work/"
(cd "$work" && python3 reference_solver.py --assets . --audit fit.json --controls controls --ablation ablation.json)
export VLE_WORKSPACE_DIR="$work" VLE_LOG_DIR="$work/logs"
bash tests/test.sh
for f in "$work"/controls/*.json
do
    cp "$f" "$work/answer.json"
    bash tests/test.sh
done
python3 authoring/build_assets.py /path/to/air-hockey-datasets.zip --output "$work/rebuilt"
```

The isolated solver recovered all 32 pairings and durations, with 25 exact ticks, maximum tick error 1 and maximum column error 6. Three independent reorderings and four simultaneous perturbations to h and c all passed. The test script gave the static oracle 1 and a missing answer 0. Malformed inputs yielded a single zero and newline, exit status zero and no reward JSON. Boundary checks and the other local runs are recorded in `uniqueness_audit.json`.

All eleven heuristic controls scored 0. Fitting perspective without the bank correction paired 28 of 32 correctly. Linear and quadratic extrapolation paired 16 and 15 respectively. Raw centroids with a linear fit paired 16, Hough circles 17, Hough lines 1, frame differences 3 and dense optical flow 2. Endpoint centroids, event counts and a seeded random injection each paired zero. The polynomial tests search all legal turn ticks and durations with the fitted end height provided. Matching-only controls still get the full time and position estimator after fixing their associations. A separate ablation kept the complete multiple-start motion model and replaced only the detector with raw centroids. It passed with 24 exact ticks and a maximum column error of 8. The difficulty is joint trajectory and timing reconstruction.

## Annotation and localization uncertainty on left-banked return A13

Because the sterile `gpt-6.3-astra (high)` trial recovered `32/32` pairings, `32/32` blackout gaps, and `32/32` turn ticks within `±1`, missing only the 25-tick double-collision return `A13` (`B10`, PUCK `static_camera/3`, approach end tick `464`, hidden ticks `465..489`, lower-end reversal tick `476` / relative `t = 12`) by `1` pixel beyond the pre-frozen `±11`-column threshold (`predicted x = 29` vs `GT x = 41`, accepted interval `[30, 52]`), `a13_uncertainty_and_timesurface.py` (`a13_uncertainty_audit.json`) quantifies both source-annotation uncertainty and blinded-fragment localization uncertainty, and renders the diagnostic time-surface figure [`a13_left_bank_timesurface.png`](a13_left_bank_timesurface.png):

![A13 Left-Bank + Lower-End Return Time-Surface & Uncertainty Audit](a13_left_bank_timesurface.png)

1. **Source annotation and 10 ms sensor-binning uncertainty at `A13` (`static_camera/3`, tick `476`, relative `t = 12`):**
   - At the lower-end reversal (`t = 12`), the author bounding box in `ground_truth.csv` spans `x ∈ [16.0, 65.0]` (`width = 49.0 px`) and `y_sensor ∈ [283.0, 309.0]` (`height = 26.0 px`), with exact midpoint **`x_ROI = 40.5 px`** (rounded half-up to **`41`**).
   - Across `t ∈ {11, 12, 13}` (`475..477`), `x_ROI` moves rightward after the earlier left-rail bank (`t = 4`, where uncut balanced-polarity lobe center reaches its local horizontal minimum `x = 36.86 px` at `y_crop = 147.5 px`) from `36.5 -> 40.5 -> 47.0 px` (`+5.25 px/tick`), so a `±0.5`-tick (`±5 ms`) temporal quantization shift corresponds to **`±2.63 px`** horizontally.
   - At uncut reversal tick `t = 12` (`304` raw events in the 10 ms window, raw-event interquartile column span `[33.0, 54.0]`), the uncut balanced-polarity lobe center is **`36.48 px`** (`-4.02 px` vs `x_ROI = 40.5`) and the uncut active-event centroid is **`42.52 px`** (`+2.02 px` vs `x_ROI = 40.5`), both comfortably inside the `±11 px` (`[30, 52]`) acceptance band (dataset-wide median 2D event-to-ROI discrepancy across all `1,148` selected ticks is `1.81 px`).
2. **Blinded video-only localization uncertainty (`input.mp4` only, 25 hidden ticks covering both collisions):**
   - The unsupervised five-parameter solver fits lateral left-rail rebound transfer `0.5079` and transit offset `+1.0859` ticks across the population, projecting `A13`'s unfolded approach intercept `-73.19 px` to folded `x_A = 37.18 px` and `B10`'s departure to `x_B = 32.97 px` (`|x_A - x_B| = 4.21 px`), giving midpoint **`35.07 px -> 35`** (`-6 px` error, **`5 px` inside `[30, 52]`**).
   - Replacing only the point detector while retaining the same unsupervised physical model gives **`x = 34`** (`-7 px`, raw event centroid) and **`x = 39`** (`-2 px`, active-pixel median) — all well inside `[30, 52]`.
   - Across all `16` leave-one-frame-out jackknife subsets (dropping each of the 8 `A13` approach or 8 `B10` departure frames), `x_hat` has mean **`35.08 ± 0.14 px`** (`range [34.64, 35.24]`, **`16/16` within `[30, 52]`**). Under `200`-trial 2D observation-noise bootstrap refits (`σ = 1.28 px/axis`, matching `1.81 / √2 px`), `x_hat` has mean **`35.72 ± 4.74 px`** (`89.0%` within `[30, 52]`, fitted transfer `0.529 ± 0.070`).
   - Why fixed isotropic mirror-reflection heuristics miss `A13`: oblique side-rail friction and tangential puck spin attenuate horizontal rebound speed (`transfer ≈ 0.51` vs specular `0.74–1.00`); fixing uncalibrated restitution without fitting effective transfer across the population shifts all four banked returns systematically (`A13` landing at `29 px`, `-12 px` vs `41`).

## Airgapped `gpt-6.3-astra (xhigh, web_search=0)` blind evaluation (§2.2)

Archived in [`blind_astra_xhigh_answer.json`](blind_astra_xhigh_answer.json) and [`blind_astra_xhigh_report.json`](blind_astra_xhigh_report.json) (`SHA-256: 04...` recorded in `blind_astra_xhigh_report.json`):
- **Harness:** Strictly airgapped workspace containing only `input.mp4` and `instruction.md` (`codex exec --model gpt-6.3-astra --effort xhigh --web-search disabled --no-read-memories --no-subagents`, verified `0` `web_search` events and `0` outside reads across `146` `exec` + `12` `view_image` calls, `1,316 s`).
- **Official `tests/test.sh` verdict:** **`reward = 0`** (`valid = true`, `pairs_correct = 29/32`, `gaps_correct = 30/32`, `ticks_within_one = 31/32`, `ticks_exact = 25/32`, `columns_within_eleven = 30/32`, `max_tick_error = 7`, `max_column_error = 46 px`).
- **Visual & physical error attribution:** The `xhigh` agent solved **all `28 / 28` direct non-banked returns** with exact `B` pairings, exact blackout durations, turn ticks within `±1`, and columns within `±11 px`, ruling out any prompt, coordinate, or formatting ambiguity. Every error occurred exclusively on **`3` of the `4` hidden left-cushion + lower-end double-collision returns** (`A02`, `A13`, `A24` out of `{A02, A13, A24, A28}`): failing to jointly decouple the side-rail transit delay (`+1.09` ticks) from the attenuated lateral rebound transfer (`0.508`) mis-ranked the space-time assignment matrix on the banked subset, pairing `A13 -> B21` at `gap = 17` (instead of true `B10` at `gap = 25`), shifting `A24 -> B27` (`column error = +14 px > 11 px`), and forcing `A02 -> unmatched distractor B37` at `gap = 25` (`tick error = +7`, `column error = +46 px`).
