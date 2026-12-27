#!/usr/bin/env python3
"""Offline deterministic binary verifier for vle/game-dartboard-tip-audit-001."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import stat
from pathlib import Path
from typing import Any

MAX_PRED_BYTES = 262_144
EXPECTED_FILENAMES = tuple(f"{i:02d}.png" for i in range(1, 29))
ANCHOR_KEYS = ("bull", "top_20_5", "bottom_17_3", "left_11_8", "right_13_6")

ANCHOR_RMS_LIMIT_PX = 5.0
ANCHOR_RMS_SQ_LIMIT = 25.0
ANCHOR_MAX_LIMIT_PX = 9.0
ANCHOR_MAX_SQ_LIMIT = 81.0
TIP_MAX_LIMIT_PX = 8.0
TIP_MAX_SQ_LIMIT = 64.0

BED_POINTS: dict[str, int] = {"DB": 50, "OB": 25, "OUT": 0}
for _n in range(1, 21):
    BED_POINTS[f"S{_n}"] = _n
    BED_POINTS[f"D{_n}"] = 2 * _n
    BED_POINTS[f"T{_n}"] = 3 * _n


class SchemaError(ValueError):
    """Raised when a submission violates strict JSON or schema constraints."""


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _reject_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if not isinstance(k, str) or k in out:
            raise SchemaError(f"Duplicate or non-string JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite(token: str) -> Any:
    raise SchemaError(f"Non-finite constant forbidden: {token!r}")


def _reject_float(token: str) -> Any:
    raise SchemaError(f"Floating-point number forbidden in submission: {token!r}")


def load_strict_submission(pred_path: Path) -> dict[str, Any]:
    try:
        st = os.lstat(pred_path)
    except OSError as exc:
        raise SchemaError(f"Missing submission file: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise SchemaError("Submission must be a regular file (not symlink/FIFO/directory)")
    if st.st_size <= 0 or st.st_size > MAX_PRED_BYTES:
        raise SchemaError(f"Submission byte size {st.st_size} outside [1, {MAX_PRED_BYTES}]")
    try:
        raw = pred_path.read_bytes().decode("utf-8")
    except Exception as exc:
        raise SchemaError(f"UTF-8 decode failed: {exc}") from exc
    try:
        obj = json.loads(
            raw,
            object_pairs_hook=_reject_dup_pairs,
            parse_constant=_reject_nonfinite,
            parse_float=_reject_float,
        )
    except SchemaError:
        raise
    except Exception as exc:
        raise SchemaError(f"Invalid JSON syntax: {exc}") from exc
    if not isinstance(obj, dict) or set(obj.keys()) != {"visits"}:
        raise SchemaError("Top-level JSON object must contain exclusively 'visits'")
    visits = obj["visits"]
    if not isinstance(visits, dict) or set(visits.keys()) != set(EXPECTED_FILENAMES):
        raise SchemaError("visits must contain exact keys '01.png' through '28.png'")
    return visits


def _validate_pair(val: Any, lo: int, hi: int, label: str) -> tuple[int, int]:
    if not isinstance(val, list) or len(val) != 2:
        raise SchemaError(f"{label} must be a 2-element integer list")
    x, y = val[0], val[1]
    if not (_is_strict_int(x) and _is_strict_int(y)):
        raise SchemaError(f"{label} coordinates must be strict integers")
    if not (lo <= x <= hi and lo <= y <= hi):
        raise SchemaError(f"{label}=[{x}, {y}] outside [{lo}, {hi}]")
    return x, y


def _best_board_dart_match(
    pred_darts: list[tuple[tuple[int, int], str]],
    gt_darts: list[dict[str, Any]],
) -> tuple[bool, int, float]:
    """Return (all_valid_match, best_matched_count, min_max_sq_err_for_full_match)."""
    m = len(gt_darts)
    n = len(pred_darts)
    if m == 0 and n == 0:
        return True, 0, 0.0

    # Since m, n <= 3, exact permutation enumeration over max(m, n) <= 3 (at most 6 permutations!)
    # guarantees 100% deterministic optimal 1-to-1 assignment without third-party dependencies.
    best_valid_count = 0
    best_full_max_sq = float("inf")
    full_ok = False

    if n == m:
        for perm in itertools.permutations(range(n)):
            cnt = 0
            cur_max_sq = 0.0
            all_ok = True
            for gi, pi in enumerate(perm):
                (px, py), pbed = pred_darts[pi]
                gx, gy = gt_darts[gi]["tip"]
                gbed = gt_darts[gi]["bed"]
                sq = (px - gx) * (px - gx) + (py - gy) * (py - gy)
                if pbed == gbed and sq <= TIP_MAX_SQ_LIMIT:
                    cnt += 1
                    if sq > cur_max_sq:
                        cur_max_sq = sq
                else:
                    all_ok = False
            if cnt > best_valid_count:
                best_valid_count = cnt
            if all_ok:
                full_ok = True
                if cur_max_sq < best_full_max_sq:
                    best_full_max_sq = cur_max_sq
    else:
        # Partial diagnostic count for report.json when count mismatches (cannot pass binary gate)
        k = min(m, n)
        if k > 0:
            for g_sub in itertools.combinations(range(m), k):
                for p_perm in itertools.permutations(range(n), k):
                    cnt = 0
                    for gi, pi in zip(g_sub, p_perm):
                        (px, py), pbed = pred_darts[pi]
                        gx, gy = gt_darts[gi]["tip"]
                        sq = (px - gx) * (px - gx) + (py - gy) * (py - gy)
                        if pbed == gt_darts[gi]["bed"] and sq <= TIP_MAX_SQ_LIMIT:
                            cnt += 1
                    if cnt > best_valid_count:
                        best_valid_count = cnt

    return full_ok, best_valid_count, (best_full_max_sq if full_ok else float("inf"))


def evaluate(gt_data: dict[str, Any], pred_path: Path) -> tuple[int, dict[str, Any]]:
    try:
        visits = load_strict_submission(pred_path)
    except SchemaError as exc:
        return 0, {"reward": 0, "valid_schema": False, "error": str(exc)}

    gt_visits = gt_data["visits"]
    anchor_sq_errors: list[float] = []
    per_board_anchor_max: dict[str, float] = {}
    exact_visit_scores = 0
    exact_dart_boards = 0
    matched_darts_total = 0
    gt_darts_total = 0
    worst_matched_tip_sq = 0.0

    try:
        for fname in EXPECTED_FILENAMES:
            entry = visits[fname]
            if not isinstance(entry, dict) or set(entry.keys()) != {"anchors", "darts", "visit_score"}:
                raise SchemaError(f"{fname} must contain exact keys anchors, darts, visit_score")

            anc = entry["anchors"]
            if not isinstance(anc, dict) or set(anc.keys()) != set(ANCHOR_KEYS):
                raise SchemaError(f"{fname}.anchors must contain exact keys {ANCHOR_KEYS}")

            vscore = entry["visit_score"]
            if not _is_strict_int(vscore) or not (0 <= vscore <= 180):
                raise SchemaError(f"{fname}.visit_score must be an integer in [0, 180]")

            raw_darts = entry["darts"]
            if not isinstance(raw_darts, list) or len(raw_darts) > 3:
                raise SchemaError(f"{fname}.darts must be a list of 0 to 3 items")

            parsed_darts: list[tuple[tuple[int, int], str]] = []
            for idx, item in enumerate(raw_darts):
                if not isinstance(item, dict) or set(item.keys()) != {"tip", "bed"}:
                    raise SchemaError(f"{fname}.darts[{idx}] must have exact keys tip and bed")
                pt = _validate_pair(item["tip"], 0, 499, f"{fname}.darts[{idx}].tip")
                bed = item["bed"]
                if not isinstance(bed, str) or bed not in BED_POINTS:
                    raise SchemaError(f"{fname}.darts[{idx}].bed invalid token: {bed!r}")
                parsed_darts.append((pt, bed))

            gt_entry = gt_visits[fname]
            board_anc_max_sq = 0.0
            for akey in ANCHOR_KEYS:
                px, py = _validate_pair(anc[akey], -2048, 2048, f"{fname}.anchors.{akey}")
                gx, gy = gt_entry["anchors"][akey]
                sq = (px - gx) * (px - gx) + (py - gy) * (py - gy)
                anchor_sq_errors.append(sq)
                if sq > board_anc_max_sq:
                    board_anc_max_sq = sq
            per_board_anchor_max[fname] = round(math.sqrt(board_anc_max_sq), 6)

            if vscore == gt_entry["visit_score"]:
                exact_visit_scores += 1

            gt_darts = gt_entry["darts"]
            gt_darts_total += len(gt_darts)
            board_ok, cnt, board_tip_sq = _best_board_dart_match(parsed_darts, gt_darts)
            matched_darts_total += cnt
            if board_ok and vscore == gt_entry["visit_score"]:
                exact_dart_boards += 1
                if board_tip_sq > worst_matched_tip_sq:
                    worst_matched_tip_sq = board_tip_sq
    except SchemaError as exc:
        return 0, {"reward": 0, "valid_schema": False, "error": str(exc)}

    mean_anc_sq = sum(anchor_sq_errors) / len(anchor_sq_errors)
    max_anc_sq = max(anchor_sq_errors)
    anchors_pass = (mean_anc_sq <= ANCHOR_RMS_SQ_LIMIT) and (max_anc_sq <= ANCHOR_MAX_SQ_LIMIT)
    darts_pass = exact_dart_boards == len(EXPECTED_FILENAMES)
    reward = 1 if (anchors_pass and darts_pass) else 0

    report = {
        "reward": reward,
        "valid_schema": True,
        "anchors_pass": anchors_pass,
        "anchor_rms_px": round(math.sqrt(mean_anc_sq), 6),
        "anchor_max_px": round(math.sqrt(max_anc_sq), 6),
        "darts_pass": darts_pass,
        "exact_boards": exact_dart_boards,
        "exact_visit_scores": exact_visit_scores,
        "matched_darts": matched_darts_total,
        "total_gt_darts": gt_darts_total,
        "worst_matched_tip_px": round(math.sqrt(worst_matched_tip_sq), 6) if exact_dart_boards > 0 else None,
        "per_board_anchor_max_px": per_board_anchor_max,
    }
    return reward, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt_data = json.loads(args.gt.read_text(encoding="utf-8"))
    reward, report = evaluate(gt_data, args.pred)

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{reward}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_board_anchor_max_px"}, sort_keys=True))


if __name__ == "__main__":
    main()
