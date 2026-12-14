#!/usr/bin/env python3
"""Reseal a patched node-package set: recompute each node's package identity
and rewrite the cluster-wide `nodePackageDigests` map coherently.

`patch_promoted_bf16.py` changes `placements` (new `payloadRange`, `precision`)
and the `dense.bin` receipt digest, which changes each node's identity. The
cluster identity embedded in every manifest still lists the old digests, so the
runtime rejects the set with `packageIdentityMismatch`. The digest itself does
**not** depend on `nodePackageDigests` (see `V3PackageIdentity.digest`), so the
map can be resealed independently per node.

Identity algorithm (mirrors `Sources/Packer/V3PackageIdentity.swift`):

    manifestDigest = H("TTDD.node-package-authenticated-manifest.v2", canonical({
        formatVersion, node, rank, verificationState, placements,
        protocolVersion, packageFormatVersion, modelIdentity, topologyIdentity }))
    packageDigest  = H("TTDD.node-package-identity.v2", canonical({
        manifestDigest, receipt }))

`H(domain, content)` is SHA-256 over `domain || 0x00 || content`. Canonical JSON
is sorted-key, compact, unescaped slashes; placements are sorted by their own
canonical encoding, which is what `NodePackageManifest.init` does on decode.

Usage:
    tools/reseal_promoted_packages.py --root DIR --verify   # unpatched: must match
    tools/reseal_promoted_packages.py --root DIR --write    # patched: reseal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import tempfile

MANIFEST_DOMAIN = "TTDD.node-package-authenticated-manifest.v2"
PACKAGE_DOMAIN = "TTDD.node-package-identity.v2"


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(domain: str, content: bytes) -> str:
    return hashlib.sha256(domain.encode("utf-8") + b"\x00" + content).hexdigest()


def sorted_placements(placements: list[dict]) -> list[dict]:
    decorated = [(canonical(placement), placement) for placement in placements]
    decorated.sort(key=lambda item: item[0])
    return [placement for _, placement in decorated]


def node_identity(manifest: dict, receipt: dict) -> str:
    cluster = manifest["clusterIdentity"]
    authenticated = {
        "formatVersion": manifest["formatVersion"],
        "node": manifest["node"],
        "rank": manifest["rank"],
        "verificationState": manifest["verificationState"],
        "placements": sorted_placements(manifest["placements"]),
        "protocolVersion": cluster["protocolVersion"],
        "packageFormatVersion": cluster["packageFormatVersion"],
        "modelIdentity": cluster["modelIdentity"],
        "topologyIdentity": cluster["topologyIdentity"],
    }
    manifest_digest = digest(MANIFEST_DOMAIN, canonical(authenticated))
    package = {"manifestDigest": manifest_digest, "receipt": receipt}
    return digest(PACKAGE_DOMAIN, canonical(package))


def write_manifest(path: pathlib.Path, manifest: dict) -> None:
    """Replace a manifest atomically so an interrupted reseal is not a torn file."""
    text = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=pathlib.Path, help="directory containing node1..node4 package dirs"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true", help="recompute and compare with the stored digests")
    group.add_argument("--write", action="store_true", help="rewrite every manifest's nodePackageDigests map")
    args = parser.parse_args()

    nodes = [f"node{i}" for i in range(1, 5)]
    manifests: dict[str, dict] = {}
    receipts: dict[str, dict] = {}
    computed: dict[str, str] = {}
    for node in nodes:
        directory = args.root / node
        manifests[node] = json.loads((directory / "manifest.json").read_text())
        receipts[node] = json.loads((directory / "receipt.json").read_text())
        computed[node] = node_identity(manifests[node], receipts[node])

    # Every node carries the same cluster-wide map. Checking only node1's copy
    # would accept a set where node2..node4 still name stale digests.
    stored_maps: dict[str, dict[str, str]] = {}
    ok = True
    for node in nodes:
        entries = manifests[node].get("clusterIdentity", {}).get("nodePackageDigests")
        mapping: dict[str, str] = {}
        if not isinstance(entries, list):
            ok = False
            entries = []
        for entry in entries:
            if not isinstance(entry, dict):
                ok = False
                continue
            other = entry.get("node")
            value = entry.get("digest")
            if (
                not isinstance(other, str)
                or other not in nodes
                or other in mapping
                or not isinstance(value, str)
            ):
                ok = False
                continue
            mapping[other] = value
        if set(mapping) != set(nodes):
            ok = False
        stored_maps[node] = mapping
    expected_map = {other: computed[other] for other in nodes}
    for node in nodes:
        match = stored_maps[node] == expected_map
        ok = ok and match
        print(
            f"{node}: stored={stored_maps[node].get(node)} computed={computed[node]} "
            f"{'match' if match else 'MISMATCH'}"
        )

    if args.verify:
        return 0 if ok else 1

    for node in nodes:
        manifest = manifests[node]
        manifest["clusterIdentity"]["nodePackageDigests"] = [
            {"node": other, "digest": computed[other]} for other in nodes
        ]
        write_manifest(args.root / node / "manifest.json", manifest)
        print(f"{node}: resealed -> {computed[node]}")
    # Re-verify after writing.
    for node in nodes:
        manifest = json.loads((args.root / node / "manifest.json").read_text())
        recomputed = node_identity(manifest, receipts[node])
        if recomputed != computed[node]:
            raise SystemExit(f"{node}: reseal is not stable ({recomputed})")
    print("reseal verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
