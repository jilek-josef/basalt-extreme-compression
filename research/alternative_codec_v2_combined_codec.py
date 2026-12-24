from __future__ import annotations

import zlib

import numpy as np

from alternative_codec_v2_pair import decode_custom
from ae_weight_screen import inverse_regularize, untile
from full_pin_fast import decode_states
from quad_trellis import pack_states
from sparse_residual_v2_path_codec import decode_rate_map_prefix
from sparse_residual_v2_variable_rate import encode_rate_map
from stq import tile_codewords


def serialize_custom_stream(states: np.ndarray, selection: np.ndarray, custom: np.ndarray,
                            rates: np.ndarray, suh: np.ndarray, svh: np.ndarray,
                            scale_payload: bytes | None = None) -> bytes:
    states = np.ascontiguousarray(states, dtype=np.uint16)
    selection = np.asarray(selection, dtype=np.int64)
    custom = np.asarray(custom, dtype=np.int64)
    if states.shape != (len(selection), 128) or custom.shape != (len(selection),):
        raise ValueError("invalid custom stream shapes")
    if np.any((custom < 0) | (custom > 1)):
        raise ValueError("custom flags must be binary")
    scale_data = suh.astype("<f2").tobytes() + svh.astype("<f2").tobytes()
    if scale_payload is None:
        scale_payload = zlib.compress(scale_data, 9)
    elif zlib.decompress(scale_payload) != scale_data:
        raise ValueError("scale payload does not match the supplied scales")
    parts = [None] * len(states)
    for option, rate in enumerate(rates):
        indices = np.flatnonzero(selection == option)
        if indices.size:
            packed = pack_states(states[indices], int(rate), 2)
            for index, tile in zip(indices, packed):
                parts[index] = tile.tobytes()
    if any(part is None for part in parts):
        raise AssertionError("missing packed tile")
    return (len(scale_payload).to_bytes(4, "little") + encode_rate_map(selection, len(rates)) +
            encode_rate_map(custom, 2) + b"".join(parts) + scale_payload)


def decode_custom_stream(data: bytes, rates: np.ndarray, rows: int, cols: int,
                         codebooks: np.ndarray, tile_ids: np.ndarray | None = None,
                         base_tiles: np.ndarray | None = None) -> dict:
    tile_count = (rows // 16) * (cols // 16) if tile_ids is None else len(tile_ids)
    if len(data) < 4:
        raise ValueError("truncated custom stream")
    scale_bytes = int.from_bytes(data[:4], "little")
    selection, position = decode_rate_map_prefix(data[4:], tile_count, len(rates))
    position += 4
    custom, used = decode_rate_map_prefix(data[position:], tile_count, 2)
    position += used
    states = np.empty((tile_count, 128), dtype=np.uint16)
    for tile, option in enumerate(selection):
        nbytes = 2 * int(rates[option])
        if position + nbytes > len(data):
            raise ValueError("truncated custom trellis payload")
        states[tile] = tile_codewords(np.frombuffer(data[position:position + nbytes], dtype="<u2")[None, :],
                                      int(rates[option]))[0]
        position += nbytes
    if position + scale_bytes != len(data):
        raise ValueError("custom stream has missing or trailing scale bytes")
    scale_data = zlib.decompress(data[position:])
    if len(scale_data) != 2 * (rows + cols):
        raise ValueError("decompressed scale length mismatch")
    suh = np.frombuffer(scale_data[:2 * rows], dtype="<f2").copy()
    svh = np.frombuffer(scale_data[2 * rows:], dtype="<f2").copy()
    tiles = np.empty((tile_count, 256), dtype=np.float32)
    for option, rate in enumerate(rates):
        for flag in (0, 1):
            indices = np.flatnonzero((selection == option) & (custom == flag))
            if not indices.size:
                continue
            if flag:
                tiles[indices] = decode_custom(states[indices], codebooks[option].astype(np.float32))
            else:
                tiles[indices] = decode_states(states[indices], int(rate))
    if tile_ids is None:
        public = inverse_regularize(untile(tiles, rows, cols), suh, svh)
    else:
        modified = np.asarray(base_tiles).copy()
        modified[tile_ids] = tiles
        public = inverse_regularize(untile(modified, rows, cols), suh, svh)
    return {"selection": selection, "custom": custom, "states": states, "tiles": tiles,
            "public": public, "suh": suh, "svh": svh,
            "rate_map_bytes": int(position), "trellis_bytes": int(2 * rates[selection].sum()),
            "scale_bytes": scale_bytes}
