# Owner revocation — routed-expert gate/up Metal exemption (2026-12-16)

The owner revoked the 2026-12-15 decision that allowed routed-expert gate/up
projections to remain on the Metal Q4 path. Routed-expert gate/up returns to
the ANE-only placement requirement recorded in the
[2026-12-04 placement decisions](2026-12-04-ane-placement-decisions.md).
Routed-expert DOWN remains Metal-approved.

Direct routed gate/up ANE qualification exists for layer 0, expert 0, rank 0
([evidence](../../benchmark/results/2026-12-04/ane-routed-q4.json)); the
production runtime has not integrated a routed-expert ANE artifact strategy.
The current production Metal Q4 routed gate/up path is therefore **not
policy-qualified** under the restored placement rule.

The active next step is the owner-requested one-layer hot-expert feasibility
test: select the layer-0 hot-expert set from actual routing, generate only those
ANE gate/up artifacts, measure load/memory/latency, and decide whether a
hot-expert artifact strategy is worth integrating. No full routed-expert
integration is authorized by this revocation.

The feasibility test was completed on 2026-12-16 and was **negative**: the
layer-0 top-8 hot set covered only 11.9% of routed assignments, ANE gate/up was
slower than the GPU kernel at batch 8, and scaling to the top-64 experts needed
for ~50% coverage would require roughly 9–10 GiB of artifacts per node. See
[the feasibility report](2026-12-16-routed-hot-expert-feasibility.md). The
production Metal routed gate/up path therefore remains unqualified; a different
ANE strategy or a new owner decision is required.
