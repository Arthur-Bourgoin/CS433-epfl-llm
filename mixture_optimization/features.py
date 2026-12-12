"""Ordered polynomial design matrices and structural diagnostics."""
from itertools import combinations_with_replacement

import numpy as np


P_NAMES = ("p_fineweb", "p_finemath")
Q_NAMES = ("q_gsm8k", "q_tinygsm", "q_metamathqa", "q_mbpp", "q_magicoder_filtered")
LINEARS = P_NAMES + Q_NAMES
P_PRODUCTS = tuple(combinations_with_replacement(range(2), 2))
Q_PRODUCTS = tuple(combinations_with_replacement(range(2, 7), 2))
INTERACTIONS = tuple((i, j) for i in range(2) for j in range(2, 7))
PRODUCTS = {"linear": (), "separable": P_PRODUCTS + Q_PRODUCTS,
            "joint": P_PRODUCTS + Q_PRODUCTS + INTERACTIONS}


def feature_matrix(p, q, model):
    """Return column names and the matrix; omit CodeParrot and SmolTalk."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or q.shape != (len(p), 6):
        raise ValueError("Expected matched N×3 pretraining and N×6 SFT arrays")
    x = np.column_stack((p[:, :2], q[:, :5]))
    products = PRODUCTS[model]
    names = ("intercept",) + LINEARS + tuple(f"{LINEARS[i]}*{LINEARS[j]}" for i, j in products)
    return names, np.column_stack((np.ones(len(x)), x, *(x[:, i] * x[:, j] for i, j in products)))


def scaled_features(matrix):
    """Keep the intercept at one; return column centering and population SD."""
    means = np.mean(matrix, axis=0)
    scales = np.std(matrix - matrix[0], axis=0)
    means[0] = 0
    scales[0] = 1
    # Center constants but give them unit scale, resulting in a zero column.
    constants = scales == 0
    means[constants] = matrix[0, constants]
    scales[constants] = 1
    return (matrix - means) / scales, means, scales


def svd_diagnostics(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = float(max(matrix.shape) * np.finfo(matrix.dtype).eps * singular[0])
    rank = int(np.count_nonzero(singular > tolerance))
    return {"shape": list(matrix.shape), "rank": rank, "rank_tolerance": tolerance,
            "singular_values": singular.tolist(),
            "condition_number": float(singular[0] / singular[-1]) if rank == matrix.shape[1] else None}


def design_diagnostics(p, q, models=PRODUCTS):
    result = {}
    for model in models:
        names, raw = feature_matrix(p, q, model)
        scaled, means, scales = scaled_features(raw)
        result[model] = {"feature_names": list(names), "raw": svd_diagnostics(raw),
                         "scaled": svd_diagnostics(scaled), "feature_means": means.tolist(),
                         "feature_scales": scales.tolist()}
    return result
