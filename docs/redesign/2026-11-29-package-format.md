# TTDD package format foundations

Status: source-independent Task 2A / 2A.1 contracts implemented in `TTDDCore` and `TTDDPackage` aligned with **Plan V3** (`formatVersion = 2`). The distributed architecture remains proposed. These types do not establish Qwen source compatibility, real package sizes, model correctness, or execution readiness.

## Scope and stable representations

The package currently defines manifest structure, validation, content identities, and deterministic ownership. It does not pack tensors or perform model execution, transport, inference, or collectives.

Codable forms use JSON as follows:

| Type | Stable JSON representation |
| --- | --- |
| `Rank` | Integer `0` through `3`; other values fail decoding |
| `NodeID` | Canonical string `node1`, `node2`, `node3`, or `node4`, mapping uniquely to ranks `0`, `1`, `2`, and `3` |
| `Digest` | Exactly 64 lowercase hexadecimal characters representing exactly 32 bytes |
| `RunID`, `SequenceID` | Unsigned 64-bit decimal integers; no random or current-run generation is implied |
| `PackageVerificationState` | String `synthetic`, `unverified`, or `verified` |
| `TensorID`, `PackagePath` | Validated strings |
| `TensorShape` | Object containing a `dimensions` array; every present dimension must be positive |
| `ByteRange` | Object containing unsigned 64-bit `offset` and `length`; the derived `end` is checked for overflow and is not separately encoded |
| `TensorPlacement` | Object containing tensor, shape, optional logical range, logical dimension (default `0` when decoding older fixtures), payload path/range, authoritative owner, physical replicas, and consumers |
| `NodePackageManifest` | Object containing format version, node/rank, cluster identity, verification state, and placements |
| `QSAKVAssignment` | Validated KV-head integer; all other assignment fields are derived deterministically |
| `SlicedExpertLayout` / `ExpertSlice` | Plan V3 4-way group-64 intermediate-channel slicing (`192/192/128/128` rotated by `(layer + expert) % 4` for routed experts and `layer % 4` for shared experts), yielding exact 16 KiB-aligned `544 KiB` / `816 KiB` records |
| `RoutePlan` | Layer plus original top-k slot and unique expert ID records (all 4 ranks evaluate their local slice) |

## Canonical JSON and digests

Canonical JSON is UTF-8 emitted by Foundation `JSONEncoder` with sorted object keys and without optional slash escaping. It contains no added whitespace. Integers use their JSON decimal representation; these manifests contain no floating-point values. Strings use Foundation's JSON escaping. Normalization beyond these rules is not implied.

Arrays retain their semantic order except for explicitly unordered collections:

- Cluster node-package digest entries are encoded as an array sorted by node rank, not as an order-dependent JSON dictionary.
- Manifest placements are sorted by the lexicographic order of each placement's canonical JSON bytes before manifest encoding.
- Physical replica and consumer ranks are sorted by rank.
- Route slots are never sorted: their original top-k order is semantic.

`Digest` uses CryptoKit SHA-256 for content hashing. Hex decoding rejects uppercase, nonhexadecimal input, and any length other than 32 bytes.

Digest preimages use an ASCII domain string, one zero byte, and canonical JSON:

```text
cluster identity = SHA256("TTDD.cluster-identity.v1" || 0x00 || canonicalJSON(ClusterIdentity))
node manifest    = SHA256("TTDD.node-package-manifest.v1" || 0x00 || canonicalJSON(NodePackageManifest))
```

`ClusterIdentity` binds protocol version, package format version, model identity, topology identity, and four node package digests. Changing any one changes the canonical preimage and therefore the expected digest. The four package digest values are supplied by package assembly. Each binds the canonical receipt and a canonical, nonrecursive manifest representation containing format/node/rank/state/placements and the other cluster fields. The self-referential `nodePackageDigests` map itself is excluded; the strict loader recomputes this authenticated manifest/package identity before hashing the receipt-listed physical files.

A manifest has its own `formatVersion`, which must agree with the cluster identity's package format version. No backward compatibility or migration rule is claimed for future versions yet.

## Verification states

- `synthetic` marks generated test fixtures. `NodePackageManifest.synthetic` always assigns this state and has no parameter that can promote a fixture to `verified`.
- `unverified` means structural validation may have run, but source and payload verification has not been established.
- `verified` is reserved for a future loader/packer after the required source, payload, and receipt checks succeed. The current libraries do not perform those checks or promote state.

Structural validation is not content verification. When the production model loader is implemented, it **must reject both `synthetic` and `unverified` packages** and accept only packages whose verification requirements have actually completed.

## Ownership, replication, and consumers

Each physical placement records one `authoritativeOwner`, zero or more `physicalReplicas`, and zero or more `consumers`:

- The authoritative owner is responsible for the logical value and its initial expert evaluation/contribution.
- Physical replicas are intentional additional copies and exclude the authoritative owner. Duplicate replicas and duplicate consumers are invalid.
- Consumers identify ranks that use the value; consumer placement is independent of storage ownership and does not imply another authoritative evaluator.
- A placement listed in a node manifest must be physically present on that node as either its authoritative copy or an intentional replica.

Cluster coverage validation counts only authoritative copies, and also verifies that every declared `physicalReplicas` rank contains a matching placement (`shape`, `logicalRange`, `logicalDimension`, `authoritativeOwner`, `physicalReplicas`, `consumers`) on that node's manifest. Replicas do not turn into duplicate authority. Whole tensors without logical ranges must have exactly one authoritative placement. Ranged tensors must have contiguous, nonoverlapping authoritative logical ranges beginning at zero and ending exactly at `shape.dimensions[logicalDimension]`; gaps, overlaps, missing final shards, and duplicate authority are rejected. Within a single node manifest, duplicate or overlapping `(payloadPath, payloadRange)` intervals are rejected. The expected tensor namespace comes from the verified source inventory in the packer.

Deterministic Plan V3 assignments (`formatVersion = 2`) are:

- **Routed & shared experts (`SlicedExpertLayout`):** 48 layers, 512 routed experts per layer, `intermediateWidth = 640` (`10` quantization groups of `64`). Every routed expert is sliced across all 4 ranks on exact group-64 boundaries as `192/192/128/128` channels (`3, 3, 2, 2` groups), rotated by `(layer + expert) % 4` (and `layer % 4` for shared experts). Every node stores exact 1/4 of total bytes (`557,056 B` / `835,584 B` 16 KiB-aligned records).
- **PLE:** 16 heads, four consecutive heads per rank, so rank `r` owns heads `4*r..<4*r+4`.
- **QSA query projection:** Rank `r` owns six complete adjacent heads `6*r..<6*r+6`. Each head is 512 adjacent physical rows (256 query rows immediately followed by 256 gate rows), including every group-64 weight, scale, and bias tile; query and gate regions are never sharded separately.
- **QSA KV:** KV0 is physically present on ranks 0 and 1 for query heads 0 through 11, with rank 0 authoritative and rank 1 a replica. KV1 is physically present on ranks 2 and 3 for query heads 12 through 23, with rank 2 authoritative and rank 3 a replica.
- **`RoutePlan`:** preserves every original top-k slot, rejects empty plans and duplicate `expertID`s, and drives local slice evaluation on all 4 ranks with zero remote activation requests.

## Range and path containment

Byte-range addition is checked before computing `end`; an overflowing range is invalid. Payload offsets and lengths must be multiples of 16 KiB, and payload lengths must be strictly positive (`length > 0`). Logical tensor ranges do not require payload alignment. All four cluster manifests must have distinct ranks and the same cluster identity.

Manifest payload paths are nonempty, clean relative strings. Absolute paths, trailing slashes, empty segments (`//`), `.` segments, `..` components, backslashes, and NUL bytes are rejected. This string rule does not normalize paths, access the filesystem, or detect symlinks.

The future loader must contain filesystem resolution under the selected node root. It must resolve every path component, reject unsafe links (including symlink escapes), and verify that the opened payload remains beneath that root. String validation alone is not a symlink check and must not be represented as one.

## Deferred until verified Qwen source exists

The following remain unimplemented and unmeasured:

- Reading the completed, verified SSDAI/Qwen source and deriving its actual tensor namespace, shapes, quantization, and geometry.
- Source receipt binding, deterministic payload packing, payload hashing, verification receipts, install/resume behavior, and real per-node package sizes.
- Filesystem opening with symlink-safe containment and enforcement of verification state in a production model loader.
- Model execution, transport, collectives, numerical parity, source compatibility, and performance validation.

Task 2A used only synthetic fixtures. No model files or nodes were accessed, and no real Qwen package size or source compatibility was tested.
