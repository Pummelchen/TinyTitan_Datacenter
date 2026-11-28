# TTDD package format foundations

Status: source-independent Task 2A contracts implemented in `TTDDCore` and `TTDDPackage`. The distributed architecture remains proposed. These types do not establish Qwen source compatibility, real package sizes, model correctness, or execution readiness.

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
| `TensorPlacement` | Object containing tensor, shape, optional logical range, payload path/range, authoritative owner, physical replicas, and consumers |
| `NodePackageManifest` | Object containing format version, node/rank, cluster identity, verification state, and placements |
| `QSAKVAssignment` | Validated KV-head integer; all other assignment fields are derived deterministically |
| `RoutePlan` | Layer plus original top-k slot, expert ID, and authoritative rank records |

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

`ClusterIdentity` binds protocol version, package format version, model identity, topology identity, and four node package digests. Changing any one changes the canonical preimage and therefore the expected digest. The four package digest values are supplied by package assembly/receipts; they are not recursively the canonical digests of manifests that embed the cluster identity.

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

Cluster coverage validation counts only authoritative copies. Replicas do not turn into duplicate authority. Whole tensors without logical ranges must have exactly one authoritative placement. Ranged tensors must have contiguous, nonoverlapping authoritative logical ranges beginning at zero; gaps, overlaps, and duplicate authority are rejected. The expected tensor namespace and expected final logical extent must come from the verified source inventory in the future packer.

Initial deterministic assignments are:

- Routed experts: 48 layers, 512 experts per layer, and four disjoint half-open ranges `0..<128`, `128..<256`, `256..<384`, and `384..<512` on ranks 0 through 3. Every `(layer, expert)` has exactly one initial authoritative owner.
- PLE: 16 heads, four consecutive heads per rank, so rank `r` owns heads `4*r..<4*r+4`.
- QSA KV: KV0 is physically present on ranks 0 and 1 for query heads 0 through 11, with rank 0 authoritative and rank 1 a replica. KV1 is physically present on ranks 2 and 3 for query heads 12 through 23, with rank 2 authoritative and rank 3 a replica. Each KV head therefore has two physical consumer/owner nodes without introducing two authoritative evaluators.
- `RoutePlan`: preserves every original top-k slot and maps its expert ID to that expert's authoritative rank. It contains no remote activation request; replicated routing lets each owner start its own selected local work.

## Range and path containment

Byte-range addition is checked before computing `end`; an overflowing range is invalid. Payload offsets and lengths must be multiples of 16 KiB. Logical tensor ranges do not require payload alignment. All four cluster manifests must have distinct ranks and the same cluster identity.

Manifest payload paths are nonempty relative strings. Absolute paths and any `..` path component are rejected. This string rule does not normalize paths, access the filesystem, or detect symlinks.

The future loader must contain filesystem resolution under the selected node root. It must resolve every path component, reject unsafe links (including symlink escapes), and verify that the opened payload remains beneath that root. String validation alone is not a symlink check and must not be represented as one.

## Deferred until verified Qwen source exists

The following remain unimplemented and unmeasured:

- Reading the completed, verified SSDAI/Qwen source and deriving its actual tensor namespace, shapes, quantization, and geometry.
- Source receipt binding, deterministic payload packing, payload hashing, verification receipts, install/resume behavior, and real per-node package sizes.
- Filesystem opening with symlink-safe containment and enforcement of verification state in a production model loader.
- Model execution, transport, collectives, numerical parity, source compatibility, and performance validation.

Task 2A used only synthetic fixtures. No model files or nodes were accessed, and no real Qwen package size or source compatibility was tested.
