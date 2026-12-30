# Grain rearrangements under cyclic shear

A vibrating horizontal layer of yellow grains is being sheared back and forth at a smoothly varying drive rate. Reconstruct one interrupted recording across oblique camera changes, follow 35 individual grains and measure how their neighbors change on the horizontal table plane.

## Recordings

The files `/workspace/clip_01.mp4` through `/workspace/clip_14.mp4` are silent 304 × 304 videos. Twelve belong to one continuous interval of the experiment. The other two come from later cycles and must be excluded. Use the filename stem, including the two digits, as the clip ID. The `anchor` in `/workspace/queries.json` names the first clip of the interval.

Each clip plays forward at 10 frames per second. Between each pair of successive clips in the interval, 5 to 16 frames of that same 10 Hz recording are missing. Count only the missing frames. If the last visible frame is numbered t and the next visible frame is numbered t + 10, the gap is 9.

The anchor clip views the flat horizontal grain layer straight down with square isotropic pixels. Every other clip images the same horizontal layer through a fixed pinhole camera with focal length 270 pixels and principal point at the displayed image center (151.5, 151.5). Between clips, camera aim and distance above the table vary, the optical axis tilts up to 25 degrees from the table normal in an arbitrary azimuth without twisting around the viewing axis, the sensor may be reflected left to right and rotated by a multiple of 90 degrees, and linear contrast and brightness vary. Within each clip the camera pose and exposure settings stay fixed.

## Grains

The `seeds` in `/workspace/queries.json` give approximate centers [x, y] for tags P01 through P35 in the first frame of the anchor. Each tag identifies the closest grain. All 35 tagged grains stay visible in every frame of all twelve clips in the interval. Use the geometric centers of these same grains throughout. Other grains can enter and leave the view.

Displayed pixel coordinates are local to each clip: the upper-left pixel center is (0, 0), the lower-right pixel center is (303, 303), x increases to the right and y increases downward. For `terminal_positions`, take each tag's local displayed [x, y] center in the last frame of the last selected clip and round x and y independently to the nearest multiple of 8 pixels, rounding ties up (`8 * floor(v / 8 + 0.5)`).

## Delaunay neighbor changes

For each tag pair A, B listed under `pairs` (E01 through E36), count how often the pair becomes neighbors and how often it stops being neighbors. Use only the 35 tagged grains, using unrounded centers rectified onto the horizontal table plane (matching the overhead metric geometry of the anchor; any global Euclidean translation, rotation, reflection or uniform scaling of the table plane preserves all angles). Process every visible frame of the twelve selected clips in chronological order, with no inserted frames or resets at gaps.

Use the following angular definition of Delaunay adjacency with a margin for nearly tied configurations.

1. For each other tag C, measure the smaller angle ACB in degrees on the horizontal table plane, with vertex at C.
2. On each side of the infinite line AB, take the largest such angle. Use zero for an empty side. A tag exactly on the line contributes its angle to both sides.
3. Add the two maxima. At a sum of **167 degrees or less**, record that the pair is present. At **193 degrees or more**, record that it is absent. Otherwise skip this frame for this pair.
4. In the remaining sequence, count absent-to-present transitions as gains and present-to-absent transitions as losses. The first recorded state contributes neither. For example, absent, skipped, present, present, absent gives [1, 1]. Fewer than two recorded states gives [0, 0].

## Submission

Write one UTF-8 JSON object to `/workspace/answer.json` of at most 65,536 bytes. Use exactly the four keys below. Include every required ID once, respecting case, with no extra or duplicate keys. Object key order is immaterial.

- `ordered_clips` is an array of 12 distinct clip IDs in chronological order, starting with the anchor.
- `gap_frames` is an array of 11 integers from 5 through 16, one for each consecutive pair in that order.
- `terminal_positions` maps all 35 P IDs to rounded integer pairs [x, y] in the last frame of the last selected clip.
- `neighbor_changes` maps all 36 E IDs to nonnegative integer pairs [gains, losses].

Each missing-frame count may differ from its true value by at most one. The clip order, all positions and all neighbor counts must match exactly. Meeting every condition scores 1. Any other result scores 0.
