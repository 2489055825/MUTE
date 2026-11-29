import os
import re
import itertools
import random
from pathlib import Path
import pandas as pd
import numpy as np
import argparse
import warnings
import json
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Label threshold
# ---------------------------------------------------------------------------

def _load_label_threshold(config_path) -> float:
    """只有生成标签的显式入口读取阈值；导入TD函数不读取训练配置。"""
    with Path(config_path).open('r', encoding='utf-8') as handle:
        config = json.load(handle)
    value = float(config['label_positive_threshold'])
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('label_positive_threshold必须是0–1有限数值')
    return value


# ---------------------------------------------------------------------------
# Thermodynamic look-up tables (nearest-neighbour parameters for RNA duplexes)
# ---------------------------------------------------------------------------

DeltaG = {'AA': -0.93, 'UU': -0.93, 'AU': -1.10, 'UA': -1.33, 'CU': -2.08, 'AG': -2.08, 'CA': -2.11, 'UG': -2.11, 'GU': -2.24,  'AC': -2.24, 'GA': -2.35,  'UC': -2.35, 'CG': -2.36, 'GG': -3.26, 'CC': -3.26, 'GC': -3.42, 'init': 4.09, 'endAU': 0.45, 'sym': 0.43}
DeltaH = {'AA': -6.82, 'UU': -6.82, 'AU': -9.38, 'UA': -7.69, 'CU': -10.48, 'AG': -10.48, 'CA': -10.44, 'UG': -10.44, 'GU': -11.40,  'AC': -11.40, 'GA': -12.44,  'UC': -12.44, 'CG': -10.64, 'GG': -13.39, 'CC': -13.39, 'GC': -14.88, 'init': 3.61, 'endAU': 3.72, 'sym': 0}

# Length-related TD features used to assume a 19 nt siRNA.  The 21 nt pipeline
# may include ``X`` 3'-end padding for shorter sequences; every length-aware
# computation below therefore strips trailing ``X`` before using the sequence,
# and the per-row effective length ``L_eff = len(seq stripped of trailing X)``
# replaces the old hard-coded 19/18 constants:
#   * ``_all`` (single-nt counts) is normalised by ``L_eff``.
#   * ``_all`` (dinucleotide counts) is normalised by ``L_eff - 1``.
#   * 3'-end-anchored features (``ends``, ``DG_20``, ``A_21``) use the
#     last non-X position, so they remain meaningful even when X-padding
#     is present.

def _strip_trailing_x(seq: str) -> str:
    """Remove trailing 'X' / 'x' padding characters (3'-end pad)."""
    i = len(seq)
    while i > 0 and seq[i - 1] in ('X', 'x'):
        i -= 1
    return seq[:i]


def antiRNA(RNA):
    antiRNA = []
    for i in RNA:
        if i == 'A' or i == 'a':
            antiRNA.append('U')
        elif i == 'U' or i == 'u' or i == 'T' or i == 't':
            antiRNA.append('A')
        elif i == 'C' or i == 'c':
            antiRNA.append('G')
        elif i == 'G' or i == 'g':
            antiRNA.append('C')
        elif i == 'X' or i == 'x':
            antiRNA.append('X')
    return ''.join(antiRNA[::-1])


def Calculate_DGH(seq, strip_padding=True):
    """Sum of nearest-neighbour DeltaG / DeltaH over the duplex backbone.

    With the legacy default, trailing ``X`` padding is stripped first.
    Set strip_padding=False for a real sequence containing unknown X.
    Any dinucleotide
    that still contains a non-canonical character is skipped silently. This
    is the 21 nt adaptive form of the original 19 nt routine.
    """
    s = _strip_trailing_x(seq) if strip_padding else seq
    L = len(s)
    if L < 2:
        return 0.0, 0.0
    DG_all = DeltaG['init']
    DG_all += ((s[0] + s[-1]).count('A') + (s[0] + s[-1]).count('U')) * DeltaG['endAU']
    DG_all += DeltaG['sym'] if antiRNA(s).replace('T', 'U') == s else 0
    for i in range(L - 1):
        di = s[i] + s[i + 1]
        if di in DeltaG:
            DG_all += DeltaG[di]
    DH_all = DeltaH['init']
    DH_all += ((s[0] + s[-1]).count('A') + (s[0] + s[-1]).count('U')) * DeltaH['endAU']
    DH_all += DeltaH['sym'] if antiRNA(s).replace('T', 'U') == s else 0
    for i in range(L - 1):
        di = s[i] + s[i + 1]
        if di in DeltaH:
            DH_all += DeltaH[di]
    return DG_all, DH_all


def Calculate_end_diff(siRNA, strip_padding=True):
    """5'-vs-3' end stability bias.

    Both 5' and 3' anchor dinucleotides are taken from the X-stripped
    sequence so the 3' end is always meaningful regardless of padding.
    """
    s = _strip_trailing_x(siRNA) if strip_padding else siRNA
    if len(s) < 2:
        return 0.0
    count = 0
    _5 = s[:2]
    _3 = s[-2:]
    if _5 in ['AC', 'AG', 'UC', 'UG']:
        count += 1
    elif _5 in ['GA', 'GU', 'CA', 'CU']:
        count -= 1
    if _3 in ['AC', 'AG', 'UC', 'UG']:
        count += 1
    elif _3 in ['GA', 'GU', 'CA', 'CU']:
        count -= 1
    if _5 not in DeltaG or _3 not in DeltaG:
        return 0.0
    return float('{:.2f}'.format(DeltaG[_5] - DeltaG[_3] + count * 0.45))


def _dg_safe(dinuc: str) -> float:
    return DeltaG[dinuc] if dinuc in DeltaG else 0.0


def _dh_safe(dinuc: str) -> float:
    return DeltaH[dinuc] if dinuc in DeltaH else 0.0


def _dinuc_freq(s: str, target: str) -> float:
    """Fraction of overlapping dinucleotides equal to ``target`` over the
    X-stripped sequence. Divisor is ``L_eff - 1`` so it stays consistent
    with the original 19 nt convention (which divided by 18)."""
    L = len(s)
    if L < 2:
        return 0.0
    return sum(1 for j in range(L - 1) if s[j:j + 2] == target) / (L - 1)


def _single_freq(s: str, target: str) -> float:
    """Single-nucleotide frequency over the X-stripped sequence."""
    L = len(s)
    if L < 1:
        return 0.0
    return s.count(target) / L


# Order matters: when ``td`` is built below we slice ``df.iloc[i,4:]`` so the
# downstream column ordering must match this list exactly.
TD_FEATURE_COLUMNS = (
    'ends',
    'DG_1', 'DH_1', 'U_1', 'G_1',
    'DH_all',
    'U_all', 'UU_1', 'G_all', 'GG_1', 'GC_1', 'GG_all',
    'DG_2', 'UA_all', 'U_2', 'C_1', 'CC_all',
    'DG_20',          # renamed: was DG_18 (last dinucleotide, 21 nt aware)
    'CC_1', 'GC_all', 'CG_1', 'DG_13', 'UU_all',
    'A_21',           # renamed: was A_19 (last position, 21 nt aware)
)


def calculate_td(df, strip_padding=True):
    """Compute the 24 thermodynamic features per row.

    Adapted for 21 nt siRNA with optional 3'-end ``X`` padding:
      * length-related ``_all`` features divide by ``L_eff`` (or ``L_eff-1``).
      * 3'-end-anchored features use the last non-X position.
      * dinucleotides containing ``X`` are skipped.
    """
    for col in TD_FEATURE_COLUMNS:
        df[col] = df['siRNA']
    for i in range(df.shape[0]):
        if i % 10 == 0:
            print(i)
        raw = df.iloc[i, 0]
        s = _strip_trailing_x(raw) if strip_padding else raw
        L = len(s)
        # 5'-end-anchored features all read s[0:2] and only make sense when
        # at least the first 2 nt are real (non-X). The siRNA design assumes
        # padding only at the 3' end, so these are always defined for L>=2.
        first2 = s[:2] if L >= 2 else ''
        # 3'-end-anchored features use the last 2 non-X nt.
        last2 = s[-2:] if L >= 2 else ''
        last1 = s[-1] if L >= 1 else ''

        df['ends'][i] = Calculate_end_diff(raw, strip_padding=strip_padding)
        df['DG_1'][i] = _dg_safe(first2)
        df['DH_1'][i] = _dh_safe(first2)
        df['U_1'][i] = int(L >= 1 and s[0] == 'U')
        df['G_1'][i] = int(L >= 1 and s[0] == 'G')
        df['DH_all'][i] = Calculate_DGH(raw, strip_padding=strip_padding)[1]
        df['U_all'][i] = _single_freq(s, 'U')
        df['UU_1'][i] = int(first2 == 'UU')
        df['G_all'][i] = _single_freq(s, 'G')
        df['GG_1'][i] = int(first2 == 'GG')
        df['GC_1'][i] = int(first2 == 'GC')
        df['GG_all'][i] = _dinuc_freq(s, 'GG')
        df['DG_2'][i] = _dg_safe(s[1:3]) if L >= 3 else 0.0
        df['UA_all'][i] = _dinuc_freq(s, 'UA')
        df['U_2'][i] = int(L >= 2 and s[1] == 'U')
        df['C_1'][i] = int(L >= 1 and s[0] == 'C')
        df['CC_all'][i] = _dinuc_freq(s, 'CC')
        df['DG_20'][i] = _dg_safe(last2)
        df['CC_1'][i] = int(first2 == 'CC')
        df['GC_all'][i] = _dinuc_freq(s, 'GC')
        df['CG_1'][i] = int(first2 == 'CG')
        # DG_13: dinucleotide spanning positions 13-14 (0-indexed 12-14).
        # Stays meaningful for canonical 21 nt sequences; falls back to 0
        # when L < 14 (would only happen for heavily padded sequences).
        df['DG_13'][i] = _dg_safe(s[12:14]) if L >= 14 else 0.0
        df['UU_all'][i] = _dinuc_freq(s, 'UU')
        df['A_21'][i] = int(last1 == 'A')
    df['td'] = [list(df.iloc[i, 4:]) for i in range(df.shape[0])]
    return df[['siRNA', 'mRNA', 'label', 'y', 'td']]


def main():
    base_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='MUTE')
    parser.add_argument('--datasets',       type=str, nargs='+', default=['Hu', 'Mix', 'Taka'], help="Hu,Mix,Taka")
    parser.add_argument('--input',  	type=str, default=str(base_dir / "raw") + "/", help='input directory')
    parser.add_argument('--output',  	type=str, default=str(base_dir / "processed") + "/", help='output directory')
    parser.add_argument('--label_config', required=True, help='explicit label threshold configuration')
    Args = parser.parse_args()
    label_threshold = _load_label_threshold(Args.label_config)
    for dataset in Args.datasets:
        data = pd.read_csv(Args.input + dataset + '.csv', converters={'label': float})
        keep_cols = [c for c in ['sense', 'row_idx', 'Cell_Type', 'Concentration', 'Full_mRNA',
                                  'SS_overhang', 'AS_overhang'] if c in data.columns]
        keep_data = data[keep_cols].copy() if keep_cols else pd.DataFrame(index=data.index)

        data = data[['siRNA', 'mRNA', 'label']].copy()
        data['y'] = [int(i > label_threshold) for i in data['label']]
        data = calculate_td(data)
        data['td'] = [','.join([str(i) for i in data.iloc[j, -1]]) for j in range(data.shape[0])]

        if 'row_idx' in keep_data.columns:
            data.insert(0, 'row_idx', keep_data['row_idx'].values)
        if 'sense' in keep_data.columns:
            sense_position = data.columns.get_loc('siRNA') + 1
            data.insert(sense_position, 'sense', keep_data['sense'].values)
        for col in ['Cell_Type', 'Concentration', 'Full_mRNA', 'SS_overhang', 'AS_overhang']:
            if col in keep_data.columns:
                data[col] = keep_data[col].values

        data.to_csv(Args.output + dataset + '.csv', index=False)
        if not os.path.exists(Args.output + 'fasta'):
            os.mkdir(Args.output + 'fasta')
        with open(Args.output + 'fasta/' + dataset + '_mRNA.fa', 'a') as f:
            for i in range(data.shape[0]):
                f.write('>RNA' + str(i) + '\n')
                f.write(data['mRNA'].iloc[i] + '\n')
        f.close()
        with open(Args.output + 'fasta/' + dataset + '_siRNA.fa', 'a') as f:
            for i in range(data.shape[0]):
                f.write('>RNA' + str(i) + '\n')
                f.write(data['siRNA'].iloc[i] + '\n')
        f.close()
        if 'sense' in data.columns:
            with open(Args.output + 'fasta/' + dataset + '_sense.fa', 'a') as f:
                for i in range(data.shape[0]):
                    f.write('>RNA' + str(i) + '\n')
                    f.write(data['sense'].iloc[i] + '\n')
            f.close()


if __name__ == '__main__':
    main()
