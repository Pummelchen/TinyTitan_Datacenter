# Owner decision — routed-expert gate/up may use Metal (2026-12-15)

The owner approved keeping routed-expert gate/up on the existing Metal Q4 path
for the ANE prefill work-sharing implementation. This supersedes the
2026-12-04 requirement that routed-expert gate/up remain ANE-only.

All other non-exempt prefill stages remain on their prior ANE placements
(notably HC-up, routed/shared-expert gate/up's prior scope is reduced, and the
qualified per-stage path must still fail closed for missing stages). Exact
routing and output parity remain required; routed-expert DOWN was already
Metal-approved.
