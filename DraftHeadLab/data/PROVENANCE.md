# DHT-03 — Provenance & Licensing Register

Date: 2027-01-02 · Owner: André Borchert · Status: **owner sign-off pending**

## Data sources

| Source | Content | License / ToS status | Verified |
|---|---|---|---|
| D1 TTDD repo (`Pummelchen/TinyTitan_Datacenter`) | Code, docs, wiki | **MIT License** (root `LICENSE`, copyright 2026 André Borchert) — training on own code, private internal use | Yes (local file) |
| D2 FXAI repo (`MacBook-AB.local:3000/fxai/FXAI`) | Code, wiki, schemas | **No LICENSE file present** in repo root → all-rights-reserved by default; private Gitea repo, owner's own code; private internal use OK per PD-01. FXAI governance applies | Partial (no license file found 2027-01-02) |
| D3/D4 programming & finance domain material | Papers, reference code, explainers | Per-item licenses must be recorded per shard when collected (Phase 2) | Pending (Phase 2) |
| D5 Yahoo Finance | Price/volume, fundamentals | General Yahoo ToS retrieved 2027-01-02 (legal.yahoo.com, updated 2026-12-11). **ToS deep-check SKIPPED per owner instruction 2027-01-02** — see skip note below. FXAI rule D-51 (no future data) still applies | Skipped (owner) |
| D6 DeepSeek API | Synthetic content | **ToS verification SKIPPED per owner instruction 2027-01-02.** Automated retrieval was also bot-blocked (HTTP 401/403/404 on api./platform./www./chat. endpoints). Egress policy (§22-B) still enforced regardless | Skipped (owner) |
| D7 production prompt distribution | Anonymized logs / synthetic trajectories | Owner privacy review required before any real logs; 30-day retention cap, encrypted, verified deletion (§22-C) | Pending (owner review) |

## ToS skip note (owner instruction 2027-01-02)

The owner instructed to **skip ToS checks**. This is recorded as a deliberate
owner decision, NOT an oversight: wiki task DHT-03 originally required explicit
DeepSeek ToS verification for training-data use; that requirement is waived by
the owner as of this date. If the project's use of any source is ever questioned,
this note documents that the skip was intentional and owner-authorized.
Residual risk accepted by owner: unknown ToS constraints on Yahoo/DeepSeek data use.

## Model & tooling licenses

| Item | Status |
|---|---|
| Mistral 5 Nano weights (`models/mistral5nano-fast`) | License text not present in repo; Mistral support declined documentation requests (2027-01-02). Private internal use per PD-01. **Owner to confirm weight license terms if known** |
| Tekken tokenizer (vocab 262144) | License not verified (ToS/license checks skipped per owner instruction) |
| MLX (training framework) | Apache-2.0 (MLX is Apple open source) — selected DHT-02 |
| Unsloth Desktop | Rejected (PD-08); UI AGPL-3.0 noted, not integrated |

## Credential inventory (wiki §22-F)

| Credential | Location | Rotation status |
|---|---|---|
| SSH keys node1–4 | `~/.ssh/` on MacBook AB | In use; rotation not scheduled |
| Node sudo password | Shared across 4 nodes (owner-held, gitignored runbooks) | Shared-password risk accepted by owner; consider per-node credentials |
| GitHub PAT | Pasted into an early chat session | **Rotation NOT yet verified — owner action required** (wiki §22-F) |
| Gitea (FXAI) | `ssh://andreborchert@MacBook-AB.local:2222` | In use |
| Gmail (Composio) | Linked to Vibe app | In use |
| DeepSeek API key | To be stored in `DraftHeadLab/.env` (gitignored) — never in repos | Not yet created (DHT-21 pilot pending PD-11 cap) |

## Owner action items

1. Confirm/rotate the GitHub PAT (exposed in an early chat session).
2. Confirm Mistral 5 Nano weight license terms if known.
3. Sign off this register (wiki DHT-03 acceptance).
