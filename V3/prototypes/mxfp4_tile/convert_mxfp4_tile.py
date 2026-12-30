#!/usr/bin/env python3
"""One-time offline converter: V2 raw MXFP4 expert slice -> 32x32-tiled separated-plane artifact.

Raw V2 slice (835,584 B) layout (confirmed in V2Codecs.swift / BimodalLatentMoEShaders.swift):
  W1: 1,024 rows x 768 cols, 24 blocks/row, block = 16 B packed nibbles + 1 B E8M0 scale (17 B),
      row stride = 24 * 17 = 408 B; offset 0; size 1,024 * 408 = 417,792 B.
  W2:   768 rows x 1,024 cols, 32 blocks/row, 17 B/block, row stride = 32 * 17 = 544 B;
      offset 417,792; size 768 * 544 = 417,792 B.
  Nibbles: low nibble first (nibble 2j = byte[j] & 0xF, nibble 2j+1 = byte[j] >> 4), E2M1 codes.
  Scale: 1 byte IEEE E8M0 per 32-col G32 block.

Tile artifact (835,584 B, exact same size, zero padding; every plane/tile 128 B aligned):
  0        ..< 393,216 : W1 nibble plane, 768 tiles (32 row-tiles x 24 col-tiles), 512 B/tile
  393,216  ..< 786,432 : W2 nibble plane, 768 tiles (24 row-tiles x 32 col-tiles), 512 B/tile
  786,432  ..< 811,008 : W1 scale plane, 768 tiles x 32 B (4 tiles = 128 B, 24,576 % 128 == 0)
  811,008  ..< 835,584 : W2 scale plane, 768 tiles x 32 B (4 tiles = 128 B, 24,576 % 128 == 0)
  Tile index = rowTile * colTiles + colTile.
  Nibble tile: rowInTile (0..31) x 16 B contiguous (a G32 block per row), 512 B total.
  Scale tile: 32 B contiguous, byte rowInTile is the E8M0 scale for that row's G32 block.
  No nibble/scale bits are changed or requantized.
"""
import argparse
import hashlib
import json
import os
import sys

SLICE_BYTES = 835_584
RAW_W1_OFF = 0
RAW_W2_OFF = 417_792
W1_ROWS, W1_COLS = 1024, 768
W2_ROWS, W2_COLS = 768, 1024
W1_CT = W1_COLS // 32  # 24
W2_CT = W2_COLS // 32  # 32
TILES_PER_PLANE = 768
NIBBLE_TILE_BYTES = 512
SCALE_TILE_BYTES = 32
NIBBLE_PLANE_BYTES = TILES_PER_PLANE * NIBBLE_TILE_BYTES  # 393,216
SCALE_PLANE_BYTES = TILES_PER_PLANE * SCALE_TILE_BYTES    # 24,576
W1_NIB_OFF = 0
W2_NIB_OFF = NIBBLE_PLANE_BYTES
W1_SCALE_OFF = 2 * NIBBLE_PLANE_BYTES
W2_SCALE_OFF = W1_SCALE_OFF + SCALE_PLANE_BYTES
assert W2_SCALE_OFF + SCALE_PLANE_BYTES == SLICE_BYTES


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw_to_tile(raw: bytes) -> bytes:
    if len(raw) != SLICE_BYTES:
        raise ValueError(f"expected {SLICE_BYTES} bytes, got {len(raw)}")
    out = bytearray(SLICE_BYTES)
    for rows, blocks_per_row, raw_off, nib_off, scale_off, cols in (
        (W1_ROWS, W1_CT, RAW_W1_OFF, W1_NIB_OFF, W1_SCALE_OFF, W1_CT),
        (W2_ROWS, W2_CT, RAW_W2_OFF, W2_NIB_OFF, W2_SCALE_OFF, W2_CT),
    ):
        row_stride = blocks_per_row * 17
        for r in range(rows):
            rt = r >> 5
            ri = r & 31
            row_base = raw_off + r * row_stride
            for c in range(cols):
                blk = row_base + c * 17
                tile = rt * cols + c
                nib_dst = nib_off + tile * NIBBLE_TILE_BYTES + ri * 16
                out[nib_dst:nib_dst + 16] = raw[blk:blk + 16]
                out[scale_off + tile * SCALE_TILE_BYTES + ri] = raw[blk + 16]
    return bytes(out)


def tile_to_raw(tile: bytes) -> bytes:
    if len(tile) != SLICE_BYTES:
        raise ValueError(f"expected {SLICE_BYTES} bytes, got {len(tile)}")
    raw = bytearray(SLICE_BYTES)
    for rows, blocks_per_row, raw_off, nib_off, scale_off, cols in (
        (W1_ROWS, W1_CT, RAW_W1_OFF, W1_NIB_OFF, W1_SCALE_OFF, W1_CT),
        (W2_ROWS, W2_CT, RAW_W2_OFF, W2_NIB_OFF, W2_SCALE_OFF, W2_CT),
    ):
        row_stride = blocks_per_row * 17
        for r in range(rows):
            rt = r >> 5
            ri = r & 31
            row_base = raw_off + r * row_stride
            for c in range(cols):
                blk = row_base + c * 17
                tile_idx = rt * cols + c
                nib_src = nib_off + tile_idx * NIBBLE_TILE_BYTES + ri * 16
                raw[blk:blk + 16] = tile[nib_src:nib_src + 16]
                raw[blk + 16] = tile[scale_off + tile_idx * SCALE_TILE_BYTES + ri]
    return bytes(raw)


def pread_all(path: str, offset: int, length: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        chunks = []
        got = 0
        while got < length:
            chunk = os.pread(fd, length - got, offset + got)
            if not chunk:
                raise IOError(f"short pread at {offset + got}: got {got}/{length}")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--experts-file", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--moe-ordinal", type=int, default=0)
    ap.add_argument("--expert-id", type=int, default=None)
    args = ap.parse_args()

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    slots = [
        s for s in manifest["hotExpertSlots"]
        if s["moeOrdinal"] == args.moe_ordinal and s["isMXFP4"]
        and (args.expert_id is None or s["expertID"] == args.expert_id)
    ]
    if not slots:
        print("no matching MXFP4 hot slot", file=sys.stderr)
        return 2
    slot = slots[0]
    if slot["byteCount"] != SLICE_BYTES:
        raise ValueError(f"slot byteCount {slot['byteCount']} != {SLICE_BYTES}")
    raw = pread_all(args.experts_file, int(slot["fileOffset"]), SLICE_BYTES)
    tile = raw_to_tile(raw)
    roundtrip = tile_to_raw(tile)
    if roundtrip != raw:
        raise RuntimeError("lossless roundtrip FAILED")
    os.makedirs(args.out_dir, exist_ok=True)
    raw_path = os.path.join(args.out_dir, "slice_raw.bin")
    tile_path = os.path.join(args.out_dir, "slice_tile.bin")
    with open(raw_path, "wb") as f:
        f.write(raw)
    with open(tile_path, "wb") as f:
        f.write(tile)

    # Basic bit statistics to prove no requantization/loss.
    scales = tile[W1_SCALE_OFF:W1_SCALE_OFF + 2 * SCALE_PLANE_BYTES]
    meta = {
        "manifest": os.path.abspath(args.manifest),
        "manifest_rank": manifest.get("rank"),
        "nodeName": manifest.get("nodeName"),
        "moeOrdinal": slot["moeOrdinal"],
        "blockIndex": slot["blockIndex"],
        "expertID": slot["expertID"],
        "fileOffset": slot["fileOffset"],
        "sliceBytes": SLICE_BYTES,
        "rawSha256": sha256_hex(raw),
        "tileSha256": sha256_hex(tile),
        "losslessRoundtrip": True,
        "layout": {
            "w1Rows": W1_ROWS, "w1Cols": W1_COLS, "w1ColTiles": W1_CT,
            "w2Rows": W2_ROWS, "w2Cols": W2_COLS, "w2ColTiles": W2_CT,
            "w1NibbleOffset": W1_NIB_OFF, "w2NibbleOffset": W2_NIB_OFF,
            "w1ScaleOffset": W1_SCALE_OFF, "w2ScaleOffset": W2_SCALE_OFF,
            "nibbleTileBytes": NIBBLE_TILE_BYTES, "scaleTileBytes": SCALE_TILE_BYTES,
            "scaleTilesPer128B": 4, "scalePlaneBytes": SCALE_PLANE_BYTES,
            "planeAlignment": 128, "paddingBytes": 0,
        },
        "scaleByteHistogram": {str(b): scales.count(b) for b in sorted(set(scales))},
    }
    meta_path = os.path.join(args.out_dir, "slice_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print(json.dumps({
        "ok": True,
        "moeOrdinal": slot["moeOrdinal"],
        "expertID": slot["expertID"],
        "fileOffset": slot["fileOffset"],
        "rawSha256": meta["rawSha256"],
        "tileSha256": meta["tileSha256"],
        "rawPath": raw_path,
        "tilePath": tile_path,
        "metaPath": meta_path,
        "losslessRoundtrip": True,
        "scaleBytesDistinct": len(meta["scaleByteHistogram"]),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
