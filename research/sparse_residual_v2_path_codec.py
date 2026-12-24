from __future__ import annotations

import numpy as np

from ae_weight_screen import inverse_regularize, untile
from full_pin_fast import decode_states
from quad_trellis import pack_states
from rans import RANS_L, StaticModel
from sparse_residual_v2_variable_rate import encode_rate_map
from stq import tile_codewords


def decode_rate_map_prefix(data: bytes, count: int, rate_count: int) -> tuple[np.ndarray, int]:
    histogram_bytes = 2 * rate_count
    start = histogram_bytes + 1
    if count <= 0 or len(data) < start + 4:
        raise ValueError("invalid or truncated variable-rate map")
    counts = np.frombuffer(data[:histogram_bytes], dtype="<u2").astype(np.int64)
    if counts.sum() != count:
        raise ValueError("rate map count mismatch")
    model = StaticModel(counts, data[histogram_bytes])
    x = int.from_bytes(data[start:start + 4], "little")
    position = start + 4
    output = np.empty(count, dtype=np.uint16)
    mask = model.total - 1
    for i in range(count):
        slot = x & mask
        symbol = int(model.lookup[slot])
        output[i] = symbol
        x = int(model.freq[symbol]) * (x >> model.precision) + slot - int(model.cumulative[symbol])
        while x < RANS_L:
            if position >= len(data):
                raise ValueError("truncated rANS payload")
            x = (x << 8) | data[position]
            position += 1
    if x != RANS_L:
        raise ValueError("invalid rANS termination")
    return output, position


def serialize_stream(states: np.ndarray, selection: np.ndarray, rates: np.ndarray,
                     suh: np.ndarray, svh: np.ndarray) -> bytes:
    states = np.ascontiguousarray(states, dtype=np.uint16)
    selection = np.asarray(selection, dtype=np.int64)
    rates = np.asarray(rates, dtype=np.int64)
    if states.ndim != 2 or states.shape[1] != 128 or selection.shape != (len(states),):
        raise ValueError("expected states [T,128] and one rate option per tile")
    if np.any(selection < 0) or np.any(selection >= len(rates)):
        raise ValueError("invalid rate selection")
    map_data = encode_rate_map(selection, len(rates))
    parts = [None] * len(states)
    for option, rate in enumerate(rates):
        indices = np.flatnonzero(selection == option)
        if not indices.size:
            continue
        packed = pack_states(states[indices], int(rate), 2)
        for index, tile in zip(indices, packed):
            parts[index] = tile.tobytes()
    if any(part is None for part in parts):
        raise AssertionError("missing packed tile")
    return map_data + b"".join(parts) + suh.astype("<f2").tobytes() + svh.astype("<f2").tobytes()


def decode_stream(data: bytes, rates: np.ndarray, rows: int, cols: int) -> dict:
    rates = np.asarray(rates, dtype=np.int64)
    tile_count = (rows // 16) * (cols // 16)
    selection, position = decode_rate_map_prefix(data, tile_count, len(rates))
    map_bytes = position
    states = np.empty((tile_count, 128), dtype=np.uint16)
    for tile, option in enumerate(selection):
        rate = int(rates[option])
        nbytes = 2 * rate
        if position + nbytes > len(data):
            raise ValueError("truncated variable-rate payload")
        packed = np.frombuffer(data[position:position + nbytes], dtype="<u2")
        states[tile] = tile_codewords(packed[None, :], rate)[0]
        position += nbytes
    scale_bytes = 2 * (rows + cols)
    if position + scale_bytes != len(data):
        raise ValueError("stream has missing or trailing bytes")
    suh = np.frombuffer(data[position:position + 2 * rows], dtype="<f2").copy()
    position += 2 * rows
    svh = np.frombuffer(data[position:position + 2 * cols], dtype="<f2").copy()
    tiles = np.empty((tile_count, 256), dtype=np.float32)
    for option, rate in enumerate(rates):
        indices = np.flatnonzero(selection == option)
        if indices.size:
            tiles[indices] = decode_states(states[indices], int(rate))
    public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    return {
        "states": states,
        "selection": selection,
        "tiles": tiles,
        "public": public,
        "suh": suh,
        "svh": svh,
        "map_bytes": map_bytes,
        "trellis_bytes": 2 * int(rates[selection].sum()),
        "scale_bytes": scale_bytes,
    }
