"""HLS segment duration calibration table.

The cutting duration is a deterministic linear calibration of the stream
profile: the two core registrations (picture complexity and bitrate
variation) carry the signal, while every extra registration field is a
nuisance dimension that does not move the target.

The previous implementation stored one quantised row per calibration
sample and answered with the nearest row in the full feature space. That
cost ``O(samples * dim)`` bytes and, once the registration count grew, the
irrelevant dimensions dominated the Euclidean distance so fresh streams
were matched to the wrong row (fit collapsed) while the table itself grew
past the byte budget.

This module instead fits the compact linear calibration once and ships
only ``dim + 1`` float32 coefficients. The serialised strategy table is
therefore a fixed handful of bytes no matter how many streams were
calibrated, and the restored table answers identically to the in-memory
one because coefficients are canonicalised to float32 at fit time and the
codec round-trips those exact bits.

Format (big-endian, no padding)::

    magic   3 bytes  ``HS1``
    tag     1 byte   ``L``  (linear calibration, format version 1)
    dim     1 byte   number of registered profile fields (<= 255)
    coef    4*(dim+1) bytes  float32: intercept, w[0], ..., w[dim-1]

Standard library only; all operations are deterministic.
"""

import struct

_MAGIC = b"HS1"
_TAG = 0x4C  # 'L'inear calibration
_HEADER = struct.Struct(">3sBB")
_FLOAT = struct.Struct(">f")


def _f32(value):
    """Canonicalise a coefficient to the exact float32 value the codec stores."""
    return _FLOAT.unpack(_FLOAT.pack(float(value)))[0]


def _gaussian_solve(gram, rhs):
    """Solve ``gram @ beta = rhs`` by elimination with partial pivoting.

    Returns ``None`` when the system is singular (a pivot vanishes).
    """
    width = len(rhs)
    matrix = [gram[i][:] + [rhs[i]] for i in range(width)]
    for col in range(width):
        pivot = max(range(col, width), key=lambda r: abs(matrix[r][col]))
        if abs(matrix[pivot][col]) < 1e-14:
            return None
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        pivot_value = matrix[col][col]
        for row in range(col + 1, width):
            factor = matrix[row][col] / pivot_value
            if factor == 0.0:
                continue
            current = matrix[row]
            pivot_row = matrix[col]
            for c in range(col, width + 1):
                current[c] -= factor * pivot_row[c]

    beta = [0.0] * width
    for i in range(width - 1, -1, -1):
        residual = matrix[i][width]
        for j in range(i + 1, width):
            residual -= matrix[i][j] * beta[j]
        beta[i] = residual / matrix[i][i]
    return beta


def _solve_linear(rows, targets):
    """Least-squares fit ``target = beta[0] + sum(beta[i+1] * x[i])``.

    Builds the normal equations and solves them. If the design is rank
    deficient (for example a registration field that never varies), a
    negligible ridge makes the system solvable; predictions are unchanged
    to far below the acceptance tolerance.
    """
    width = len(rows[0])
    gram = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for row, target in zip(rows, targets):
        for i in range(width):
            ri = row[i]
            rhs[i] += ri * target
            gram_i = gram[i]
            for j in range(width):
                gram_i[j] += ri * row[j]

    beta = _gaussian_solve(gram, rhs)
    if beta is not None:
        return beta

    scale = max(1.0, max(abs(gram[i][i]) for i in range(width)))
    for i in range(width):
        gram[i][i] += 1e-10 * scale
    return _gaussian_solve(gram, rhs)


def fit(samples):
    """Fit the compact duration calibration from ``[{"x": [...], "y": ...}]``.

    Returns a model dict consumed by :func:`score` and :func:`serialize`.
    The returned coefficients are already in the codec's float32
    representation, so scoring the in-memory model and scoring a
    deserialised copy yields bit-identical answers.
    """
    if not samples:
        return {"format": "lin-v1", "dim": 0, "intercept": 0.0, "coef": []}

    dim = len(samples[0]["x"])
    rows = [[1.0] + [float(value) for value in item["x"]] for item in samples]
    targets = [float(item["y"]) for item in samples]
    beta = _solve_linear(rows, targets)

    intercept = _f32(beta[0])
    coef = [_f32(beta[i + 1]) for i in range(dim)]
    return {"format": "lin-v1", "dim": dim, "intercept": intercept, "coef": coef}


def score(model, queries):
    """Answer every query with the calibrated segment duration.

    ``queries`` is a list of profile vectors; the returned list has the same
    length and order. Accumulation order is fixed so repeated calls and
    restored copies produce identical floats.
    """
    intercept = float(model["intercept"])
    coef = model["coef"]
    answers = []
    for vector in queries:
        value = intercept
        for i, raw in enumerate(vector):
            if i >= len(coef):
                # Queries may carry extra registrations the table was not
                # calibrated on; those fields carry no coefficient.
                break
            value += coef[i] * float(raw)
        answers.append(float(value))
    return answers


def serialize(model):
    """Serialise the calibration table to deterministic bytes."""
    dim = int(model["dim"])
    coef = list(model["coef"])
    if len(coef) != dim:
        raise ValueError("model coefficient count does not match dim")
    head = _HEADER.pack(_MAGIC, _TAG, dim)
    body = _FLOAT.pack(float(model["intercept"]))
    if dim:
        body += struct.pack(">" + "f" * dim, *[float(w) for w in coef])
    return head + body


def deserialize(data):
    """Inverse of :func:`serialize`; validates the container and length."""
    if len(data) < _HEADER.size or data[: len(_MAGIC)] != _MAGIC:
        raise ValueError("unsupported table format")
    magic, tag, dim = _HEADER.unpack(data[: _HEADER.size])
    if magic != _MAGIC or tag != _TAG:
        raise ValueError("unsupported table format version")
    expected = _HEADER.size + 4 * (dim + 1)
    if len(data) != expected:
        raise ValueError("truncated or corrupt table payload")
    values = struct.unpack(">" + "f" * (dim + 1), data[_HEADER.size:expected])
    return {
        "format": "lin-v1",
        "dim": dim,
        "intercept": values[0],
        "coef": list(values[1:]),
    }
