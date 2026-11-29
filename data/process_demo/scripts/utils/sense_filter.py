#!/usr/bin/env python3
"""
Two-stage siRNA/mRNA matching and 63 nt window extraction utility.

Overall principle
-----------------
Matching is always anchored by the first 19 nt of the sense strand (target19).
The *final* output window is 63 nt = upstream-21 + center-21 + downstream-21.
The center-21 nt is the matched 19 nt position extended by 2 nt downstream.

Stage 1 – target-centered 63 nt
  Class 1  Direct exact match of target19 on mRNA.
           First hit is used; multiple hits are not disambiguated.
  Class 2  Exact match fails → fuzzy match (≤6 mismatches) generates
           candidate positions → each expanded to 63 nt → filtered by
           antisense 2-11 nt (revcomp, exact) → first passing candidate kept.

Stage 2 – seed-centered 63 nt  (applied to every Stage-1 survivor)
  1. Extract a 93 nt window (36 + 21 + 36) around the Stage-1 sense_start.
  2. Search revcomp(antisense[1:12]) — 11 nt corresponding to sense[9:20]
     (0-based, 21 nt duplex model) — in the 93 nt window (exact).
  3. If not found, retry with fuzzy ≤3-mismatch across the full mRNA.
  4. Infer new center-21 nt: new_sense_start = hit_mRNA_pos − 9.
  5. Build new 63 nt window around new_sense_start.
  Stage-1 rows that fail both Stage-2 attempts are discarded.

Final output: Stage-2 matched rows with seed-centered 63 nt window.
Rows are counted and reported at each stage.

Usage (standalone)
------------------
python sense_filter.py --input MIB_ss.csv --output CMsiRNA_paired.csv \\
    [--sense_col Sense_seqence] [--antisense_col Antisense_seqence]
    [--mrna_col mRNA_sequence]
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FLANK_21 = 21          # upstream / downstream flank for 63 nt window
CORE_21 = 21           # center core length
WINDOW_63 = FLANK_21 * 2 + CORE_21      # 63 nt

WIDE_FLANK = 36        # wider flank for Stage-2 93 nt window
WINDOW_93 = WIDE_FLANK * 2 + CORE_21    # 93 nt

SPOT_FLANK_200 = 200        # flank used for the 463 nt SPOT-RNA fragment
SPOT_WINDOW_463 = SPOT_FLANK_200 * 2 + WINDOW_63  # 463 nt = 200 + 63 + 200

CLASS2_MAX_MISMATCH = 6    # fuzzy tolerance for sense target in Class 2
STAGE2_MAX_MISMATCH = 3    # fuzzy tolerance for seed in Stage-2 fallback

# Antisense slice for Class-2 filter: positions 2-11 (1-based) → 10 nt
# revcomp → sense[10:20] (0-based, 21 nt duplex)
_C2_ANTI_SLICE = slice(1, 11)

# Antisense slice for Stage-2 seed: positions 2-12 (1-based) → 11 nt
# revcomp → sense[9:20] (0-based, 21 nt duplex)
_S2_ANTI_SLICE = slice(1, 12)
_S2_SEED_OFFSET = 9    # sense[9] aligns to the found position

_RNA_COMPLEMENT = str.maketrans("AUGCaugc", "UACGuacg")


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _norm(seq: str) -> str:
    """Normalise to RNA (T→U) upper-case."""
    return seq.replace("T", "U").upper()


def _revcomp_rna(seq: str) -> str:
    """Reverse complement of an RNA sequence (A↔U, G↔C)."""
    return seq.translate(_RNA_COMPLEMENT)[::-1]


def _pad_window(raw_start: int, raw_end: int, mrna: str) -> str:
    """
    Extract mrna[raw_start:raw_end] and pad with 'X' where out-of-bounds.
    Always returns (raw_end - raw_start) characters.
    Returns "" only when raw_start >= raw_end.
    """
    if raw_start >= raw_end:
        return ""
    left_pad = max(0, -raw_start)
    right_pad = max(0, raw_end - len(mrna))
    cs = max(0, raw_start)
    ce = min(len(mrna), raw_end)
    if cs >= ce:
        return "X" * (raw_end - raw_start)
    return "X" * left_pad + mrna[cs:ce] + "X" * right_pad


def _build_window_63(sense_start: int, mrna: str) -> str:
    """Build 63 nt window: upstream-21 + center-21 + downstream-21."""
    return _pad_window(sense_start - FLANK_21, sense_start + CORE_21 + FLANK_21, mrna)


def _build_window_93(sense_start: int, mrna: str) -> str:
    """Build 93 nt window: upstream-36 + center-21 + downstream-36."""
    return _pad_window(sense_start - WIDE_FLANK, sense_start + CORE_21 + WIDE_FLANK, mrna)


def build_spot_window_463_sliding(
    new_sense_start: int,
    mrna_raw: str,
) -> Tuple[str, int]:
    """Build a 463 nt fragment, or use the actual full mRNA when shorter.

    SPOT-RNA-specific helper; not used by the regular two-stage sense
    matching pipeline. The naming and the ``SPOT_`` prefix on the
    associated constants are intentional, so that adding 463 nt support
    here does not leak SPOT semantics into other consumers of this
    module (e.g. ``preprocess_from_csv_sense.py``,
    ``filter_unmatched_rows.py``).

    Layout (ideal): 200 upstream + 63 center + 200 downstream.

    - The central 63 nt window is the same one used by the model input
      (built via :func:`_build_window_63`); if it falls near the 5'/3'
      ends of the mRNA, X-padding is applied inside the 63 nt as usual.
    - When one of the 200 nt flanks cannot be fully filled with real
      mRNA bases, the deficit is taken from the *other* flank (sliding),
      so the total fragment length is always 463.
    - For mRNA shorter than 463 nt, return the actual full sequence without
      padding. Its window offset may be negative; feature extraction pads
      only model-window positions outside the real transcript.

    Parameters
    ----------
    new_sense_start :
        0-based mRNA index of position 0 of the 21 nt center of the
        Stage-2 refined window (i.e. the value returned by
        :func:`stage2_refine_pos`).
    mrna_raw :
        Full-length mRNA sequence (will be normalised internally with
        ``T -> U`` upper-case so coordinates match the Stage-1/Stage-2
        match output).

    Returns
    -------
    fragment :
        The fragment string, or actual full sequence when shorter than 463.
        Supplied X is preserved; the long-fragment legacy path also adds X
        in the central window when it spills past mRNA ends.
    offset :
        0-based index of the 63 nt window inside ``fragment``.
        For long fragments, equivalent to ``len(left_flank)``. For short
        transcripts, use bounds-aware extraction rather than Python's
        negative slice indexing.
    """
    mrna = _norm(mrna_raw)
    length = len(mrna)
    if length < SPOT_WINDOW_463:
        if not length:
            raise ValueError("mRNA must not be empty")
        return mrna, new_sense_start - FLANK_21

    s63 = new_sense_start - FLANK_21
    e63 = new_sense_start + CORE_21 + FLANK_21  # exclusive

    center = _build_window_63(new_sense_start, mrna)
    if len(center) != WINDOW_63:
        raise ValueError(
            "Internal error: _build_window_63 did not return 63 nt "
            f"(got {len(center)}); inputs new_sense_start={new_sense_start}, "
            f"len(mrna)={length}."
        )

    # Real-mRNA bases available on each side of the 63 nt window.
    left_max = max(0, s63)
    right_max = max(0, length - e63)
    total_flank_avail = left_max + right_max
    needed_flank = SPOT_WINDOW_463 - WINDOW_63   # 400

    if total_flank_avail < needed_flank:
        raise ValueError(
            f"mRNA length {length} does not have enough flanking real bases "
            f"(left_max={left_max}, right_max={right_max}, "
            f"needed={needed_flank}) to build a 463 nt fragment around "
            f"new_sense_start={new_sense_start}."
        )

    left_want = min(SPOT_FLANK_200, left_max)
    right_want = min(SPOT_FLANK_200, right_max)
    deficit = needed_flank - (left_want + right_want)
    if deficit > 0:
        if left_want < SPOT_FLANK_200:
            # left was short -> extend right
            right_want += deficit
        else:
            # right was short -> extend left
            left_want += deficit

    left_start = max(0, s63 - left_want)
    left_end = max(0, s63)
    right_start = min(length, e63)
    right_end = min(length, e63 + right_want)

    left_chars = mrna[left_start:left_end]
    right_chars = mrna[right_start:right_end]

    if len(left_chars) != left_want or len(right_chars) != right_want:
        raise ValueError(
            "Internal error: 463 nt flank lengths do not match plan "
            f"(left expected {left_want} got {len(left_chars)}, "
            f"right expected {right_want} got {len(right_chars)})."
        )

    fragment = left_chars + center + right_chars
    if len(fragment) != SPOT_WINDOW_463:
        raise ValueError(
            f"Internal error: 463 nt fragment has length {len(fragment)}."
        )

    offset = left_want
    return fragment, offset


def _fuzzy_find_all(query: str, text: str, max_mismatch: int) -> List[int]:
    """
    Return all 0-based start positions in *text* where *query* matches
    with at most *max_mismatch* character differences.
    """
    n = len(query)
    if n == 0 or n > len(text):
        return []
    hits: List[int] = []
    for i in range(len(text) - n + 1):
        mm = 0
        for a, b in zip(query, text[i: i + n]):
            if a != b:
                mm += 1
                if mm > max_mismatch:
                    break
        if mm <= max_mismatch:
            hits.append(i)
    return hits


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------

def _stage1_class1(
    target19: str,
    mrna: str,
) -> Optional[Tuple[int, str]]:
    """
    Exact match of *target19* on *mrna*.
    Returns (sense_start, window_63) for the first hit, or None.
    """
    pos = mrna.find(target19)
    if pos == -1:
        return None
    return pos, _build_window_63(pos, mrna)


def _stage1_class2(
    target19: str,
    antisense: str,
    mrna: str,
) -> Optional[Tuple[int, str]]:
    """
    Fuzzy match (≤6 mismatches) of *target19* on *mrna*, then filter
    each candidate 63 nt window by revcomp(antisense[1:11]) exact match.

    Returns (sense_start, window_63) of the first passing candidate, or None.
    """
    filter_query = _revcomp_rna(antisense[_C2_ANTI_SLICE])
    if not filter_query:
        return None

    candidates = _fuzzy_find_all(target19, mrna, CLASS2_MAX_MISMATCH)
    for pos in candidates:
        window = _build_window_63(pos, mrna)
        if filter_query in window:
            return pos, window
    return None


def stage1_match(
    sense_raw: str,
    antisense_raw: str,
    mrna_raw: str,
    sense_trim: int = 19,
) -> Optional[Tuple[int, str]]:
    """
    Run Stage-1 matching (Class 1 then Class 2).

    Returns (sense_start, window_63) or None when both classes fail.
    sense_start is the 0-based mRNA position of the target19 match.
    """
    target19 = _norm(sense_raw[:sense_trim])
    antisense = _norm(antisense_raw)
    mrna = _norm(mrna_raw)

    result = _stage1_class1(target19, mrna)
    if result is not None:
        return result

    return _stage1_class2(target19, antisense, mrna)


# ---------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------

def stage2_refine(
    sense_start: int,
    antisense_raw: str,
    mrna_raw: str,
) -> Optional[str]:
    """
    Refine the Stage-1 anchor to a seed-centered 63 nt window.

    Returns the 63 nt window string only.  Callers that also need the
    refined ``new_sense_start`` index on the mRNA should use
    :func:`stage2_refine_pos` instead — it is a thin wrapper that returns
    both pieces of information.

    Algorithm
    ---------
    1. Build a 93 nt window around *sense_start*.
    2. Search revcomp(antisense[1:12]) — 11 nt — in the 93 nt window (exact).
       The 11 nt corresponds to sense[9:20] (0-based, 21 nt duplex model).
    3. If not found, fall back to fuzzy (≤3 mismatches) search within the
       same 93 nt window.
    4. Infer new_sense_start = hit_mRNA_pos − 9.
    5. Return new 63 nt window around new_sense_start.

    Returns None when both attempts fail.
    """
    res = stage2_refine_pos(sense_start, antisense_raw, mrna_raw)
    return None if res is None else res[0]


def stage2_refine_pos(
    sense_start: int,
    antisense_raw: str,
    mrna_raw: str,
) -> Optional[Tuple[str, int]]:
    """Same as :func:`stage2_refine` but returns ``(window_63, new_sense_start)``.

    ``new_sense_start`` is the 0-based mRNA index of position 0 of the 21 nt
    center of the refined window, i.e.
    ``window_63 == _build_window_63(new_sense_start, mrna)``.

    Callers that need to index back into the full-length mRNA (e.g.
    ``SPOT_RNA_features.py`` to map probability-matrix coordinates) should
    use this function and derive the window start on the mRNA as
    ``new_sense_start - FLANK_21``.
    """
    antisense = _norm(antisense_raw)
    mrna = _norm(mrna_raw)

    seed_query = _revcomp_rna(antisense[_S2_ANTI_SLICE])
    if not seed_query:
        return None

    # --- attempt 1: exact search in 93 nt window ---
    window_93 = _build_window_93(sense_start, mrna)
    r = window_93.find(seed_query)
    if r != -1:
        mRNA_pos = (sense_start - WIDE_FLANK) + r
        new_sense_start = mRNA_pos - _S2_SEED_OFFSET
        return _build_window_63(new_sense_start, mrna), new_sense_start

    # --- attempt 2: fuzzy (<=3) search within the same 93 nt window ---
    hits = _fuzzy_find_all(seed_query, window_93, STAGE2_MAX_MISMATCH)
    if hits:
        best = hits[0]
        mRNA_pos = (sense_start - WIDE_FLANK) + best
        new_sense_start = mRNA_pos - _S2_SEED_OFFSET
        return _build_window_63(new_sense_start, mrna), new_sense_start

    return None


# ---------------------------------------------------------------------------
# High-level row processor
# ---------------------------------------------------------------------------

def process_rows(
    rows: List[Dict],
    sense_col: str = "Sense_seqence",
    antisense_col: str = "Antisense_seqence",
    mrna_col: str = "mRNA_sequence",
    sense_trim: int = 19,
    window_out_col: str = "mRNA_window",
) -> Tuple[List[Dict], Dict]:
    """
    Run the full two-stage pipeline on a list of row dicts.

    Stage 1 filters rows and determines sense_start.
    Stage 2 refines each Stage-1 survivor to a seed-centered 63 nt window.

    Returns
    -------
    final_rows :
        Rows that survived both stages, each augmented with *window_out_col*
        containing the Stage-2 seed-centered 63 nt mRNA window.
    stats :
        Dict with counts: total, s1_class1, s1_class2, s1_discard,
        s2_pass, s2_discard.
    """
    stats = dict(
        total=len(rows),
        empty=0,
        s1_class1=0,
        s1_class2=0,
        s1_discard=0,
        s2_pass=0,
        s2_discard=0,
    )

    stage1_survivors: List[Tuple[Dict, int]] = []   # (row, sense_start)

    for row in rows:
        sense_raw = (row.get(sense_col) or "").strip()
        antisense_raw = (row.get(antisense_col) or "").strip()
        mrna_raw = (row.get(mrna_col) or "").strip()

        if not sense_raw or not antisense_raw or not mrna_raw:
            stats["empty"] += 1
            stats["s1_discard"] += 1
            continue

        target19 = _norm(sense_raw[:sense_trim])
        antisense = _norm(antisense_raw)
        mrna = _norm(mrna_raw)

        # Class 1
        pos = mrna.find(target19)
        if pos != -1:
            stats["s1_class1"] += 1
            stage1_survivors.append((row, pos))
            continue

        # Class 2
        result = _stage1_class2(target19, antisense, mrna)
        if result is not None:
            stats["s1_class2"] += 1
            stage1_survivors.append((row, result[0]))
            continue

        stats["s1_discard"] += 1

    # --- Stage 2 ---
    final_rows: List[Dict] = []
    for row, sense_start in stage1_survivors:
        antisense_raw = (row.get(antisense_col) or "").strip()
        mrna_raw = (row.get(mrna_col) or "").strip()

        window = stage2_refine(sense_start, antisense_raw, mrna_raw)
        if window is None:
            stats["s2_discard"] += 1
            continue

        out_row = dict(row)
        out_row[window_out_col] = window
        final_rows.append(out_row)
        stats["s2_pass"] += 1

    return final_rows, stats


def print_stats(stats: Dict) -> None:
    total = stats["total"]
    print(f"  Total input rows        : {total}")
    print(f"  Empty / invalid         : {stats['empty']}")
    print(f"  Stage-1 Class-1 (exact) : {stats['s1_class1']}")
    print(f"  Stage-1 Class-2 (fuzzy) : {stats['s1_class2']}")
    print(f"  Stage-1 discarded       : {stats['s1_discard']}  "
          f"({100*stats['s1_discard']/max(total,1):.1f}%)")
    s1_pass = stats["s1_class1"] + stats["s1_class2"]
    print(f"  Stage-2 passed          : {stats['s2_pass']}  "
          f"({100*stats['s2_pass']/max(s1_pass,1):.1f}% of Stage-1 survivors)")
    print(f"  Stage-2 discarded       : {stats['s2_discard']}")
    print(f"  Final output rows       : {stats['s2_pass']}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Two-stage siRNA/mRNA matching pipeline.")
    p.add_argument("--input",  required=True, help="Input CSV path")
    p.add_argument("--output", required=True, help="Output CSV path")
    p.add_argument("--sense_col",     default="Sense_seqence")
    p.add_argument("--antisense_col", default="Antisense_seqence")
    p.add_argument("--mrna_col",      default="mRNA_sequence")
    p.add_argument("--window_col",    default="mRNA_window")
    p.add_argument("--sense_trim",    type=int, default=19)
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)

    print(f"Reading {args.input} …")
    with open(args.input, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    print(f"  {len(rows)} data rows loaded.")
    print("\nRunning pipeline …")

    final_rows, stats = process_rows(
        rows,
        sense_col=args.sense_col,
        antisense_col=args.antisense_col,
        mrna_col=args.mrna_col,
        sense_trim=args.sense_trim,
        window_out_col=args.window_col,
    )

    print("\n--- Statistics ---")
    print_stats(stats)

    out_fieldnames = fieldnames + (
        [args.window_col] if args.window_col not in fieldnames else []
    )

    print(f"\nWriting {len(final_rows)} rows to {args.output} …")
    with open(args.output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(final_rows)

    print("Done.")


if __name__ == "__main__":
    main()
