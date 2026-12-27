# Dartboard Window & Steel-Tip Audit

Twenty-eight `500 × 500` RGB photographs in `/workspace/boards/`, named
`01.png` through `28.png`, show partial cropped windows of physical
steel-tip bristle dartboards from twenty-eight distinct camera setups.
Each window was cropped at native pixel scale without resizing, then
independently rotated by a multiple of `90°` and optionally mirrored
horizontally (`D4` dihedral transform). Each visit contains between `0`
and `3` embedded steel-tip darts (`0` to `3` inclusive), all piercing the
board inside the visible `500 × 500` window, while parts of the outer
double ring and wire number ring lie outside the window.

For every image, recover:

1. The five canonical coplanar dartboard projective anchors in the saved
   PNG's extended pixel coordinate system (including off-frame anchors
   outside `[0, 499] × [0, 499]`).
2. Every embedded dart's steel-needle sisal puncture coordinate, its
   regulation scoring bed, and the total visit score.

## Regulation Board Geometry & Definitions

All boards follow standard BDO/WDF regulation dimensions on the flat
sisal scoring plane:

- **Sector order:** Around an unmirrored upright board starting at the top
  sector (`20`) and proceeding **clockwise**, the twenty equal `18°`
  sectors are:
  `20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5`.
  Radial spider wires sit `9°` to either side of each sector centerline.
  Under a `D4` mirror reflection, this cyclic order appears
  counter-clockwise in the saved PNG.
- **Concentric wire radii** measured on the board plane from the geometric
  center (`bull`):
  - `DB` (inner bull, `50` points): `0 <= r <= 6.35 mm`
  - `OB` (outer bull, `25` points): `6.35 < r <= 15.9 mm`
  - `S<n>` (inner single of sector `n`, `n` points): `15.9 < r <= 97.4 mm`
  - `T<n>` (treble ring of sector `n`, `3 * n` points): `97.4 < r <= 107.4 mm`
  - `S<n>` (outer single of sector `n`, `n` points): `107.4 < r <= 160.0 mm`
  - `D<n>` (double ring of sector `n`, `2 * n` points): `160.0 < r <= 170.0 mm`
  - `OUT` (outside the outer edge of the double wire, `0` points): `r > 170.0 mm`
- **Five canonical projective anchors (`anchors`):**
  - `"bull"`: geometric center `(0, 0)` of the scoring plane (the
    projective intersection of the `top_20_5`–`bottom_17_3` diameter and
    the `left_11_8`–`right_13_6` diameter).
  - `"top_20_5"`: intersection of the `20 | 5` radial wire with the
    **outside edge of the double wire** (`r = 170.0 mm`).
  - `"bottom_17_3"`: antipodal intersection of the `17 | 3` radial wire
    with the outside edge of the double wire (`r = 170.0 mm`).
  - `"left_11_8"`: intersection of the `11 | 8` radial wire with the
    outside edge of the double wire (`r = 170.0 mm`, five sectors from
    `20 | 5` toward `5, 12, 9, 14, 11`).
  - `"right_13_6"`: antipodal intersection of the `13 | 6` radial wire
    with the outside edge of the double wire (`r = 170.0 mm`, five sectors
    from `20 | 5` toward `20, 1, 18, 4, 13`).
- **Steel-tip puncture (`tip`):** Report `[x, y]` where the thin **steel
  needle enters the sisal board surface**—not the brass/tungsten barrel
  nose, shaft, flight, or cast shadow tip.
- **Pixel coordinate frame:** `(0, 0)` is the center of the top-left pixel
  of the saved `500 × 500` PNG, with `x` increasing rightward and `y`
  increasing downward. Extend this grid linearly beyond `[0, 499]` without
  clipping for off-frame `anchors` (negative coordinates and coordinates
  `>= 500` are valid).

## Output Format

Write a single UTF-8 JSON object to `/workspace/answer.json` matching this
exact schema for all twenty-eight filenames (`"01.png"` through `"28.png"`):

```json
{
  "visits": {
    "<filename>": {
      "anchors": {
        "bull": [<int>, <int>],
        "top_20_5": [<int>, <int>],
        "bottom_17_3": [<int>, <int>],
        "left_11_8": [<int>, <int>],
        "right_13_6": [<int>, <int>]
      },
      "darts": [
        {"tip": [<int>, <int>], "bed": "<bed_token>"}
      ],
      "visit_score": <int>
    }
  }
}
```

### Schema & Grading Rules

- `/workspace/answer.json` must be a regular file of at most `262,144`
  bytes (`256 KiB`) with no duplicate JSON keys at any level and no extra
  or missing fields. Floats, booleans, `null`, `NaN`, and `Infinity` are
  rejected.
- `"visits"` must contain exact keys `"01.png"` through `"28.png"`.
- Each anchor coordinate `[x, y]` must be a two-element list of integers
  in `[-2048, 2048]`.
- `"darts"` must be a list of `0` to `3` objects (`[]` when no dart is
  present). Ordering inside `"darts"` does not matter. Each `"tip"` must
  be a two-element list of integers in `[0, 499]`. Each `"bed"` must be
  one of the `63` canonical tokens: `"DB"`, `"OB"`, `"OUT"`, `"S1"`..`"S20"`,
  `"D1"`..`"D20"`, or `"T1"`..`"T20"`.
- `"visit_score"` must be an integer in `[0, 180]` equal to the sum of the
  dart scores in that visit (`0` for an empty visit).
- Reference anchor and tip coordinates are stored to three decimal places
  (`0.001` px). Reward is `1` if and only if:
  1. Over all `140` projective anchors (`28 × 5`), the root-mean-square
     Euclidean error is at most **`5.0` pixels** and every individual
     anchor Euclidean error is at most **`9.0` pixels**; and
  2. Every one of the `28` visits has the exact `"visit_score"`, exact dart
     count, and a one-to-one matching between predicted and reference darts
     in which every matched pair has the identical `"bed"` token and
     Euclidean tip distance at most **`8.0` pixels**.
  All other submissions receive reward `0`.
