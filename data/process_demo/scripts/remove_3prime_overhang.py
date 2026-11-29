#!/usr/bin/env python3
"""
Remove 3' overhangs from siRNA sense / antisense strands.

All sequences are given 5'->3'.  For each row the algorithm tries four rules
in order and applies the first that matches:

  Rule 1 - Antisense-only 3' 2-nt overhang
           antisense = rc(sense) + 2 nt, sense has no overhang

  Rule 2 - Blunt end (no overhang on either strand)
           sense == rc(antisense), same length

  Rule 3 - Both strands carry a 3' 2-nt overhang
           sense  = core + 2 nt
           antisense = rc(core) + 2 nt

  Rule 4 - General catch-all (up to 2 nt from each 3' end)
           Tries every (ss_trim, as_trim) combination where
           0 <= ss_trim <= 2 and 0 <= as_trim <= 2, preferring the
           minimum total trim. Accepts the first pair that makes
           the trimmed cores perfectly complementary.

If no rule matches, the sequences are left unchanged and the overhang
columns are left empty.

Modification handling
---------------------
When the optional standardised modification columns
``Modifications_sense_strand_standardized`` and
``Modifications_AntiSense_strand_standardized`` are present, each
modification token corresponds 1:1 to a nucleotide in the same strand
(in 5'->3' order). Whenever bases are trimmed from the 3' end, the
matching number of *trailing* modification tokens are also moved from
the modification column into the new
``SS_overhang_modification`` / ``AS_overhang_modification`` columns,
so the trimmed sequence and trimmed modification string remain aligned
1:1.

Some real-world rows carry 3'-end conjugate tokens that are attached
*after* the last base (e.g. ``GalNAc(L96)`` on the sense strand), so
the modification column has more tokens than the sequence has bases.
In that case the excess trailing tokens are silently dropped first so
the remaining modification still aligns 1:1 with the sequence, after
which the regular overhang trimming proceeds normally. The conjugate
tokens themselves are *not* preserved anywhere - the user has chosen
to discard them in this pipeline.

Rows whose modification token count is *shorter* than the base count
are considered broken data and are left untouched (with a warning).

Output: original CSV + four new columns inserted right after
        Antisense_seqence:
          SS_overhang               - 3' bases trimmed from the sense strand
          AS_overhang               - 3' bases trimmed from the antisense strand
          SS_overhang_modification  - 3' modification tokens trimmed from sense
          AS_overhang_modification  - 3' modification tokens trimmed from antisense

Usage
-----
python remove_3prime_overhang.py --input  <in.csv> --output <out.csv>
    [--sense_col     Sense_seqence]
    [--antisense_col Antisense_seqence]
    [--sense_mod_col     Modifications_sense_strand_standardized]
    [--antisense_mod_col Modifications_AntiSense_strand_standardized]
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import List, Tuple

# ---------------------------------------------------------------------------
# RNA helpers
# ---------------------------------------------------------------------------
_RNA_COMP = str.maketrans("AUGCaugcTt", "UACGuacgAa")


def _norm(seq: str) -> str:
    """Uppercase and convert T->U."""
    return seq.upper().replace("T", "U")


def _rc(seq: str) -> str:
    """Reverse complement of an RNA sequence (input should already be normalised)."""
    return seq.translate(_RNA_COMP)[::-1]


# ---------------------------------------------------------------------------
# Modification-string helpers
# ---------------------------------------------------------------------------
# Modification columns store one whitespace-separated token per base, in 5'->3'
# order. ``_split_mod`` keeps the original whitespace neutral and returns an
# empty list for empty strings; ``_join_mod`` puts the tokens back together
# with a single space separator (the format used in the source CSV).

def _split_mod(mod: str) -> List[str]:
    if mod is None:
        return []
    mod = mod.strip()
    if not mod:
        return []
    return mod.split()


def _join_mod(tokens: List[str]) -> str:
    return " ".join(tokens)


def _trim_mod_tail(
    mod_str: str,
    seq_len: int,
    trim: int,
) -> Tuple[str, str, int, bool]:
    """Align modification tokens with ``seq_len`` and trim ``trim`` from the tail.

    The function does two things in sequence:

    1. **Excess token stripping** - if the modification has more tokens than
       the sequence (e.g. 3'-end conjugates such as ``GalNAc(L96)``), the
       extra trailing tokens are dropped so the remaining list aligns 1:1
       with the sequence. The number of dropped tokens is returned so the
       caller can keep an aggregate stat.
    2. **Overhang trimming** - the last ``trim`` tokens are moved from the
       (now-aligned) modification list into the returned tail string.

    Returns
    -------
    remaining_mod_str : str
        Modification column value to write back (excess + overhang trimmed).
    tail_mod_str : str
        Tokens corresponding to the trimmed overhang bases (empty when
        ``trim == 0``).
    excess_dropped : int
        Number of trailing tokens dropped because the modification was
        longer than the sequence; 0 when no stripping was needed.
    misaligned : bool
        True when the modification is *shorter* than the sequence (data
        inconsistency); in that case the column is left untouched and the
        tail string is empty.
    """
    tokens = _split_mod(mod_str)
    if not tokens:
        return mod_str, "", 0, False

    excess_dropped = 0
    if len(tokens) > seq_len:
        excess_dropped = len(tokens) - seq_len
        tokens = tokens[:seq_len]

    # After stripping any conjugate excess, the count must match the sequence
    # exactly. If it is *shorter* we treat this as broken data and leave the
    # original modification string untouched.
    if len(tokens) != seq_len:
        return mod_str, "", excess_dropped, True

    if trim <= 0:
        return _join_mod(tokens), "", excess_dropped, False
    if trim >= len(tokens):
        return "", _join_mod(tokens), excess_dropped, False
    return (
        _join_mod(tokens[:-trim]),
        _join_mod(tokens[-trim:]),
        excess_dropped,
        False,
    )


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def find_overhangs(
    sense_raw: str,
    antisense_raw: str,
) -> Tuple[str, str, str, str, int, int, str]:
    """
    Identify and return 3' overhangs.

    Returns
    -------
    (sense_core, antisense_core, ss_oh, as_oh, ss_trim, as_trim, rule)

    sense_core / antisense_core : original-case sequences with 3' OH removed
    ss_oh / as_oh               : trimmed overhang strings (empty -> none)
    ss_trim / as_trim           : number of nucleotides actually removed
                                  from each strand (always 0..2)
    rule                        : 'rule1' | 'rule2' | 'rule3' | 'rule4' | 'none'
    """
    sense     = sense_raw.strip()
    antisense = antisense_raw.strip()

    if not sense or not antisense:
        return sense, antisense, "", "", 0, 0, "none"

    sn = _norm(sense)
    an = _norm(antisense)
    n, m = len(sn), len(an)

    # ------------------------------------------------------------------ Rule 1
    # antisense = rc(sense) + exactly 2 nt overhang
    if m == n + 2 and _rc(an[:n]) == sn:
        return sense, antisense[:n], "", antisense[n:], 0, 2, "rule1"

    # ------------------------------------------------------------------ Rule 2
    # Blunt: sense and antisense are perfect reverse-complements, same length
    if n == m and _rc(an) == sn:
        return sense, antisense, "", "", 0, 0, "rule2"

    # ------------------------------------------------------------------ Rule 3
    # Both strands carry a 3' 2-nt overhang: same length, core-2 aligns
    if n == m and n > 2 and _rc(an[:-2]) == sn[:-2]:
        return sense[:-2], antisense[:-2], sense[-2:], antisense[-2:], 2, 2, "rule3"

    # ------------------------------------------------------------------ Rule 4
    # General: try all (ss_trim, as_trim) with 0 <= each <= 2, increasing total
    for total in range(1, 5):            # total trimmed nt: 1 -> 4
        for ss_t in range(0, min(3, total + 1)):
            as_t = total - ss_t
            if as_t < 0 or as_t > 2 or ss_t > 2:
                continue

            s_core = sn[:-ss_t] if ss_t else sn
            a_core = an[:-as_t] if as_t else an

            if len(s_core) != len(a_core) or len(s_core) == 0:
                continue

            if _rc(a_core) == s_core:
                ss_oh = sense[-ss_t:] if ss_t else ""
                as_oh = antisense[-as_t:] if as_t else ""
                s_out = sense[:-ss_t] if ss_t else sense
                a_out = antisense[:-as_t] if as_t else antisense
                return s_out, a_out, ss_oh, as_oh, ss_t, as_t, "rule4"

    # No rule matched
    return sense, antisense, "", "", 0, 0, "none"


# ---------------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------------

def process_file(
    input_path: str,
    output_path: str,
    sense_col: str = "Sense_seqence",
    antisense_col: str = "Antisense_seqence",
    sense_mod_col: str = "Modifications_sense_strand_standardized",
    antisense_mod_col: str = "Modifications_AntiSense_strand_standardized",
) -> None:
    print(f"Reading {input_path} ...")
    with open(input_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    print(f"  {len(rows)} rows loaded.")

    have_sense_mod = sense_mod_col in fieldnames
    have_anti_mod = antisense_mod_col in fieldnames
    if not have_sense_mod and not have_anti_mod:
        print("  [info] no standardised modification columns present; "
              "modification overhang columns will be left empty.")

    # Build output column order: insert the four overhang columns right after
    # antisense_col (which itself follows sense_col)
    new_cols = ["SS_overhang", "AS_overhang",
                "SS_overhang_modification", "AS_overhang_modification"]

    out_fields: list[str] = []
    new_cols_inserted = False
    for f in fieldnames:
        out_fields.append(f)
        if f == antisense_col and not new_cols_inserted:
            out_fields.extend(new_cols)
            new_cols_inserted = True
    if not new_cols_inserted:
        out_fields.extend(new_cols)

    stats: dict[str, int] = {
        "rule1": 0, "rule2": 0, "rule3": 0, "rule4": 0, "none": 0,
        "ss_excess_rows": 0,
        "as_excess_rows": 0,
        "ss_excess_tokens_dropped": 0,
        "as_excess_tokens_dropped": 0,
        "mod_misaligned_rows": 0,
    }
    out_rows: list[dict] = []

    for row in rows:
        sense_in = row.get(sense_col, "") or ""
        anti_in = row.get(antisense_col, "") or ""
        s_core, a_core, ss_oh, as_oh, ss_t, as_t, rule = find_overhangs(sense_in, anti_in)
        stats[rule] = stats.get(rule, 0) + 1

        # ---- Modification handling ----
        # Sense / antisense modification columns are processed independently.
        # ``_trim_mod_tail`` first drops any 3'-conjugate excess tokens
        # (e.g. ``GalNAc(L96)``) so the remaining list aligns 1:1 with the
        # original strand, and only then trims the per-overhang tokens.
        ss_mod_remain, ss_mod_oh = "", ""
        as_mod_remain, as_mod_oh = "", ""
        row_misaligned = False
        if have_sense_mod:
            ss_mod_in = row.get(sense_mod_col, "") or ""
            (ss_mod_remain, ss_mod_oh,
             ss_excess, ss_misaligned) = _trim_mod_tail(
                ss_mod_in, len(sense_in.strip()), ss_t,
            )
            if ss_excess > 0:
                stats["ss_excess_rows"] += 1
                stats["ss_excess_tokens_dropped"] += ss_excess
            row_misaligned = row_misaligned or ss_misaligned
        if have_anti_mod:
            as_mod_in = row.get(antisense_mod_col, "") or ""
            (as_mod_remain, as_mod_oh,
             as_excess, as_misaligned) = _trim_mod_tail(
                as_mod_in, len(anti_in.strip()), as_t,
            )
            if as_excess > 0:
                stats["as_excess_rows"] += 1
                stats["as_excess_tokens_dropped"] += as_excess
            row_misaligned = row_misaligned or as_misaligned
        if row_misaligned:
            stats["mod_misaligned_rows"] += 1

        new_row = dict(row)
        new_row[sense_col]    = s_core
        new_row[antisense_col] = a_core
        new_row["SS_overhang"] = ss_oh
        new_row["AS_overhang"] = as_oh
        new_row["SS_overhang_modification"] = ss_mod_oh
        new_row["AS_overhang_modification"] = as_mod_oh
        if have_sense_mod:
            new_row[sense_mod_col] = ss_mod_remain
        if have_anti_mod:
            new_row[antisense_mod_col] = as_mod_remain
        out_rows.append(new_row)

    print("\n--- Rule statistics ---")
    total = len(rows)
    for k in ("rule1", "rule2", "rule3", "rule4", "none"):
        v = stats[k]
        print(f"  {k:8s}: {v:6d}  ({100*v/max(total,1):.1f}%)")
    print(f"  Total    : {total}")
    if stats["ss_excess_rows"] or stats["as_excess_rows"]:
        print("\n--- Modification 3' conjugate stripping ---")
        if stats["ss_excess_rows"]:
            print(f"  sense    : stripped {stats['ss_excess_tokens_dropped']} "
                  f"trailing token(s) across {stats['ss_excess_rows']} row(s) "
                  f"(e.g. GalNAc(L96))")
        if stats["as_excess_rows"]:
            print(f"  antisense: stripped {stats['as_excess_tokens_dropped']} "
                  f"trailing token(s) across {stats['as_excess_rows']} row(s)")
    if stats["mod_misaligned_rows"]:
        print(f"\n  [warn] {stats['mod_misaligned_rows']} rows had modification "
              f"token count *shorter* than sequence length and were left "
              f"untouched in the modification columns.")

    print(f"\nWriting {len(out_rows)} rows to {output_path} ...")
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    print("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Remove 3' overhangs from siRNA sense/antisense strands."
    )
    p.add_argument("--input",          required=True,  help="Input CSV path")
    p.add_argument("--output",         required=True,  help="Output CSV path")
    p.add_argument("--sense_col",      default="Sense_seqence")
    p.add_argument("--antisense_col",  default="Antisense_seqence")
    p.add_argument("--sense_mod_col",
                   default="Modifications_sense_strand_standardized",
                   help="Per-base modification tokens for sense (5'->3').")
    p.add_argument("--antisense_mod_col",
                   default="Modifications_AntiSense_strand_standardized",
                   help="Per-base modification tokens for antisense (5'->3').")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    process_file(
        args.input, args.output,
        args.sense_col, args.antisense_col,
        args.sense_mod_col, args.antisense_mod_col,
    )


if __name__ == "__main__":
    main()
