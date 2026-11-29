"""One-hot sequence encoding used by the formal MUTE architecture."""

import numpy as np
from sklearn.preprocessing import OneHotEncoder


SEQUENCE_ENCODINGS = ("onehot",)
SEQUENCE_INPUT_DIMS = {"onehot": 5}
NUCLEIC_CHAR = ["A", "U", "C", "G", "X"]

_ONEHOT_ENCODER = OneHotEncoder().fit(np.asarray(NUCLEIC_CHAR).reshape(-1, 1))


def normalize_sequence_encoding(sequence_encoding):
    encoding = str(sequence_encoding).strip().lower()
    if encoding != "onehot":
        raise ValueError("formal MUTE training requires sequence_encoding='onehot'")
    return encoding


def sequence_input_dim(sequence_encoding):
    return SEQUENCE_INPUT_DIMS[normalize_sequence_encoding(sequence_encoding)]


def sequence_OneHot(sequence):
    return _ONEHOT_ENCODER.transform(np.asarray(list(sequence)).reshape(-1, 1)).toarray().T


def encode_sequence(sequence, sequence_encoding="onehot"):
    normalize_sequence_encoding(sequence_encoding)
    return sequence_OneHot(sequence)
