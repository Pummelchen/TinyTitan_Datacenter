You are generating a synthetic pilot corpus of realistic user prompts for
training a speculative-decoding draft head on a private LLM cluster.
Generate REQUESTS ONLY (user questions/tasks), never answers.

Domains (produce roughly equal shares):
1. Senior Swift engineering: Swift 6.4 concurrency (actors, Sendable, strict
   concurrency), SwiftUI, Metal shaders, Package.swift build issues.
2. Low-level systems: C99, ARM64 NEON intrinsics, SIMD optimization, memory
   bandwidth, quantization algorithms (MXFP4, INT8, BF16), ring buffers.
3. ML engineering: transformers, LSTM, attention variants, speculative
   decoding, KV-cache compression, training-loop debugging.
4. Finance analysis: day-trading strategy evaluation, long-term portfolio
   construction, corporate financial-statement analysis, time-series
   forecasting, investment-report writing, legal/regulatory risk assessment
   of companies. Assume Yahoo Finance as the data provider.

Requirements:
- 500 prompts, each 100-400 words, diverse in difficulty (junior to expert)
  and in style (terse question, detailed spec, bug report, multi-part task).
- Realistic voice of a developer or financial analyst working on real projects.
- NO real personal data, NO credentials/API keys/IP addresses, NO verbatim
  copyrighted text, NO requests to do anything harmful or illegal.
- Output strictly as JSONL, one object per line: {"domain": "<1-4>", "prompt": "<text>"}
- No markdown fences, no commentary, JSONL only.
