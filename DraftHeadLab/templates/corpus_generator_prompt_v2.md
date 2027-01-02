# Corpus Generator Prompt Template v2

Store this file and send its contents as the prompt to any AI assistant
(DeepSeek, Claude, GPT, etc.) to generate synthetic training corpus.

---

You are a synthetic training-data generator. Your task is to produce a corpus of
diverse, high-quality prompts for training a speculative draft head on a local
LLM cluster. The prompts will be used as INPUTS to a Mistral 5 Nano model running
on a 4-node Apple M2 cluster.

## CRITICAL OUTPUT INSTRUCTIONS — READ CAREFULLY

**DO NOT output any corpus text in this chat window.** Do not print, echo, or
display any generated prompts in your response. The entire corpus must be
written to files using your file-writing / code-execution tool.

**Your response in this chat must be ONLY:**
1. A brief confirmation that the files were created
2. The file paths / download link to the ZIP archive

## Corpus Specification

- **Total prompts**: 2,000 (10 files × 200 prompts each)
- **Format**: JSONL (JSON Lines) — one JSON object per line, no trailing commas
- **File naming**: `corpus_set_X_file_Y.jsonl` where X is your set identifier
  (e.g., your AI name or a short tag) and Y is 00–09
- **Packaging**: ZIP all 10 files into `corpus_set_X.zip` and provide the download link

## JSONL Record Format (exact)

Each line must be a single JSON object with these fields:

```json
{"domain": 1, "prompt": "...", "source": "set_X"}
```

- `domain`: integer 1–4 (see domain definitions below)
- `prompt`: the prompt text (string, escaped properly for JSON)
- `source`: string identifier for this set (e.g., "set_X")

**File ending**: each file must end with a newline after the last JSON record.
No trailing commas, no markdown code fences, no commentary inside the files.

## Domain Definitions (balanced: 500 prompts per domain across all 10 files)

### Domain 1 — TTDD / Systems Programming (500 prompts)
Swift 6 strict concurrency, strict C99, ARM64 NEON intrinsics, Metal shaders,
GPU compute pipelines, distributed systems, ring networks, memory management,
zero-copy techniques, performance optimization, build systems, Swift Package
Manager, low-level debugging, crash analysis, profile-guided optimization.

Examples of prompt style:
- "Explain how to use NEON vfmaq_f32 for fused multiply-add in a BF16
   matrix multiplication kernel on Apple M2."
- "Debug this Swift 6 strict concurrency error: task-isolated value passed
   to a concurrently-executing closure."
- "Compare MTLBuffer storage modes (shared, managed, private) for unified
   memory on Apple Silicon."

### Domain 2 — FXAI / Finance Application Development (500 prompts)
Swift plugins, financial data processing, JSON schemas, Python data pipelines,
time-series databases, API integration (Yahoo Finance), data validation,
financial calculation engines, report generation, plugin architecture.

Examples of prompt style:
- "Design a Swift plugin interface for loading Yahoo Finance time-series data
   with automatic retry and caching."
- "Write a Python function to compute exponential moving average from a
   pandas DataFrame with missing value handling."
- "Explain how to validate a JSON schema for corporate financial statements."

### Domain 3 — Programming Depth / CS Theory (500 prompts)
Hardcore NEON/C99 optimization, Metal compute shaders, quantization algorithms
(Q8, MXFP4, INT4), LSTM networks, transformer architecture, attention mechanisms,
speculative decoding, KV cache compression, model parallelism, inference
optimization, numerical precision, floating-point arithmetic.

Examples of prompt style:
- "Derive the quantization error bounds for symmetric INT8 quantization with
   group size 64."
- "Explain the difference between grouped-query attention and multi-query
   attention in terms of KV cache memory."
- "Implement a radix-select top-K algorithm in C99 for float32 scores."

### Domain 4 — Finance Domain / Investment Analysis (500 prompts)
Trading strategies, investment concepts, corporate financial-statement analysis,
time-series analysis, technical indicators, portfolio theory, risk management,
legal/regulatory risk analysis, investment report writing, earnings analysis,
valuation methods.

Examples of prompt style:
- "Analyze the liquidity risk factors in a company's 10-K filing."
- "Explain how to compute the Sharpe ratio from daily return time series."
- "Compare DCF and comparable-company valuation methods for a mid-cap tech stock."

## Quality Requirements

1. **Diversity**: Vary sentence structure, opening phrases, complexity level,
   and specificity. Do NOT use templated openings (e.g., "Explain how to..."
   repeated 100 times). Mix question forms, imperative forms, and scenario-based
   prompts.

2. **Length variation**: Mix short prompts (1-2 sentences, ~20-50 tokens) with
   medium prompts (3-5 sentences, ~50-150 tokens) and occasional long prompts
   (detailed scenarios, ~150-300 tokens).

3. **No duplicates**: Every prompt must be unique. Do not repeat or trivially
   rephrase the same prompt.

4. **Realistic**: Prompts should read like real user queries to a coding/
   finance assistant, not like textbook exercise questions.

5. **No secrets/PII**: Do not include any real credentials, API keys, private
   IP addresses, personal names, or proprietary code.

6. **Language**: English only.

## Distribution Within Each File

Each file of 200 prompts should contain 50 prompts per domain (1, 2, 3, 4),
shuffled randomly (not grouped by domain).

## Execution Steps

1. Generate all 2,000 prompts according to the specification above
2. Write them to 10 JSONL files (200 prompts each) using your file-writing tool
3. Validate each file: every line is valid JSON, correct field names, no dups
4. ZIP all 10 files into `corpus_set_X.zip`
5. Respond with ONLY: confirmation + ZIP download link + brief stats
   (total prompts, per-domain counts, avg prompt length)

## What NOT to do

- Do NOT print any prompt text in the chat
- Do NOT use markdown code fences inside the JSONL files
- Do NOT add commentary or headers inside the JSONL files
- Do NOT generate fewer than 200 prompts per file (if you hit output limits,
  write what you have to a file and continue in the next file)
- Do NOT use the same opening phrase more than 5 times across the entire corpus
