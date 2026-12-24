from __future__ import annotations

import numpy as np

from stq import pair_decode


def fixed_codebooks(rates=(24, 26, 28, 30, 32)) -> np.ndarray:
    return np.stack([pair_decode(np.arange(65536, dtype=np.uint16), int(rate)).view("<f2") for rate in rates])
