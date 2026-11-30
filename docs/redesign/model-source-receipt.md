# M3-1: Verified Qwen 3.8 Flash Next SSDAI Source Receipt

- **Frozen UTC Timestamp:** `2026-11-29T17:54:59Z`
- **Model ID:** `qwen3.8-flash-next-8bitrest`
- **Architecture Family:** `qwen38flash` (`48` layers, `512` experts/layer, top-`10`, `D=2560`, `H_ffn=640`, `HC=4`)
- **Quantization Layout:** `4-bit` group-64 routed experts, `8-bit` group-64 attention/embedding/lm_head/shared-expert/dense, `16-bit` FP16 PLE n-gram table (`320,001,446` addressable rows + `90` zero-padded rows = `320,001,536` rows)
- **Local Verified Path (gitignored):** `models/qwen3.8-flash-next_125B_A6B_4E-8R-16N`
- **Total Verified Files:** `57` files (`175,775,487,501` bytes)
- **Manifest SHA-256:** `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b`
- **Structural Verification:** `TinyTitanRepack --verify-install` passed (`exit 0`, `57 files`, `0` mismatches).
- **Runtime Verification:** 50-prompt TinyTitan suite (`--ram-budget 12G --max-context 32768 --kv-bits 8 --temperature 0 --seed 42`, 25 short + 25 medium prompts) passed with coherent, factually accurate outputs and zero runtime/NaN errors.
- **Single-Mac Reference Decode Baseline (`"difference swift vs c++ in detail"`, 512 tokens, `--ram-budget 12G --max-context 32768 --kv-bits 8 --temperature 0 --seed 42` on MacBook M3 24 GB, `slots=48`):**
  - **Prefill:** `7 tok` in `2.738 s`
  - **Decode:** `512 tok` in `152.186 s` → **`3.364 tok/s`**

## Capability correction

Read-only inspection of the verified resident index found **zero `mtp.*` tensor entries** among the 1,079 resident tensors. The earlier assumption that MTP was retained was incorrect. Phase A does not use MTP; V3 packages record `absent_unavailable`, `phaseAUsesMTP = false`, and `phaseB2Ready = false`. Phase B2 remains blocked until a separately verified MTP-bearing source exists. No MTP throughput is claimed.

Source constants are retained bit-for-bit for reconstruction. HC `1/HC`, GDN `1/√DV`, and `exp(A_log)` are applied kernel-side rather than replacing source values during packing.

## Separate MTP artifact located

`models/qwen3.8-flash-next_mtp/mtp.safetensors` now provides **31 unchanged BF16 `mtp.*` tensors** (5,214,305,544 bytes including header) for one full-attention/MoE draft layer. It is a separate artifact, not a standalone model, and is not referenced by the verified base SSDAI or the four existing Phase A packages.

- `mtp.safetensors` SHA-256: `fc2df58dee2bfa2d7e3e73c0f0b2b7ef403501d4441886d5bb7c82f1b73f623b`
- `config.json` SHA-256: `889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b`
- `generation_config.json` SHA-256: `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e`

Phase B2 conversion is complete: `models/qwen3.8-flash-next_125B_A6B_4E-8R-16N-mtp1-bf16` is a verified 1,110-tensor clone, and `models/qwen3.8-flash-next-v3-mtp1-bf16/` contains four verified MTP-bearing packages with `present_packed`. Existing base packages remain `absent_unavailable` and have a different identity. MTP execution and `phaseB2Ready` remain false/pending. See `2026-11-30-mtp-integration-report.md`.

## Verified File SHA-256 Digests

| Relative Path | Size (Bytes) | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | `169,004` | `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b` |
| `model_weights.bin` | `5,259,474,176` | `c3f3e724f18d5a87bec3642b5b1d47f5b3da7f5ae8cddeaeb6124239f8e5188f` |
| `ngram_table.bin` | `102,400,491,520` | `6025ec8a0356cc927a290af6ff732cdf00ce695a4daad9e8f5c96dc04ca6f074` |
| `packed_experts/layer_00.bin` | `1,417,674,752` | `9e954d56da418b36f707c9302294ac3c1c5ecaf8cf9b8e016f2e9517856115af` |
| `packed_experts/layer_01.bin` | `1,417,674,752` | `c3723a699e4c3921817a1546c368df967abbca636a692c3e8aad5f7037ed4e4d` |
| `packed_experts/layer_02.bin` | `1,417,674,752` | `9130e365042f6254588d1ba5d76e9b9f6d867df52e88558b874dec96f9a508a1` |
| `packed_experts/layer_03.bin` | `1,417,674,752` | `b6e578b15ee5c224e5745e67ad870c7e501ff1894f53180c7aeba4280f389f5d` |
| `packed_experts/layer_04.bin` | `1,417,674,752` | `271c65cc534fb5dfb02d6280a438d85d6bed0b21a57af4178cf192cb4e57e79f` |
| `packed_experts/layer_05.bin` | `1,417,674,752` | `2cb3e851529098689d21f2d1d83853d2464267b3ad6ec713777e79bb34ca4842` |
| `packed_experts/layer_06.bin` | `1,417,674,752` | `fcd0f8c1bd18641bd349b8d4e77f80f22c687ff56076ca3209f1230694726690` |
| `packed_experts/layer_07.bin` | `1,417,674,752` | `49d9117e2530459c2b9be6e1beb0f7cab0031292a69863802dd6f02d1f7b92e7` |
| `packed_experts/layer_08.bin` | `1,417,674,752` | `c5a2677ac8b316ca650915d3b6fe74832c6c6880a1f873cb1f45014f373ba1a1` |
| `packed_experts/layer_09.bin` | `1,417,674,752` | `975608a03804a550d16b4d6bbc0f52c4cfd32e254ac49d23d51164542dce1c5d` |
| `packed_experts/layer_10.bin` | `1,417,674,752` | `9bd0313b940c9935355216385502b6dc2acd8f7cb46657c9b78d0ee9d1fd8c03` |
| `packed_experts/layer_11.bin` | `1,417,674,752` | `a6b4f4381d771422f3755b2e1b8e69b4e88e94b84352f27ad73ad8b00b540c60` |
| `packed_experts/layer_12.bin` | `1,417,674,752` | `8fba36a7d3ee858e512bf9ec24c8ee9954c8ef4b1bfa29d4397686f3583b2976` |
| `packed_experts/layer_13.bin` | `1,417,674,752` | `efdf165df502e70cdd9f9bf36611dc6202ac3ae3a91dca61bd26633582a7f1d2` |
| `packed_experts/layer_14.bin` | `1,417,674,752` | `c38c2f75d988b23aa3ec65d4c257fd82d765f95f6cf30d85d2425f31578b1e2a` |
| `packed_experts/layer_15.bin` | `1,417,674,752` | `b9675716fa6af76c2a0853fd3b56b46385585530e61d400e25af763bb5eef692` |
| `packed_experts/layer_16.bin` | `1,417,674,752` | `496c560cd82da7a0293ce708bbe91347b2573765c4b40c88590fcb2cebaef1fc` |
| `packed_experts/layer_17.bin` | `1,417,674,752` | `b9337a15e317910608c1c1de93d8aff4d91126a70469bb5e24f751db6150fda9` |
| `packed_experts/layer_18.bin` | `1,417,674,752` | `b6ec3fbf79b6519f283a83e315a554100ba9eadd7dd875af8c94528130538d7c` |
| `packed_experts/layer_19.bin` | `1,417,674,752` | `f11a8a42c20d58a30d2e6d879099e97d1629e24c338ee3b1897b012e1ba831ea` |
| `packed_experts/layer_20.bin` | `1,417,674,752` | `051ce73fcaac130a69efd3f1e70a441958c540210b73795134062f6c5df301bd` |
| `packed_experts/layer_21.bin` | `1,417,674,752` | `859cef291a589f6a3d032e70456043022db112143f29583154139ad27ab98391` |
| `packed_experts/layer_22.bin` | `1,417,674,752` | `89f5e78486fe0079fb8745ecf380c2e0a433c566a27046d98a0103d93a19a9e9` |
| `packed_experts/layer_23.bin` | `1,417,674,752` | `9572e44d9b53c35cfcab7a24409052a211d3061b87cbe4c6850f8043bf0cc573` |
| `packed_experts/layer_24.bin` | `1,417,674,752` | `cbdbaf06cdad3e130d252aa242ad4686c41812c8ab057f3b110c71646b9dddb8` |
| `packed_experts/layer_25.bin` | `1,417,674,752` | `70c96ccd6872e51fd56a60e950dc2a5c2dd47a70e1087694bf205294f7a79fda` |
| `packed_experts/layer_26.bin` | `1,417,674,752` | `97a0c5ca126c04c3acb5ed42e76e9cb4190c5f985da2c5cdf7ebc4c62d842df5` |
| `packed_experts/layer_27.bin` | `1,417,674,752` | `eff7ef4fd77a093a04116728dc7274f0f4a21f1e50f10b50f44233e1527210ea` |
| `packed_experts/layer_28.bin` | `1,417,674,752` | `a1148a4af83e1400da632575089011c94c35a0c92c5787b724f97ef90e50520e` |
| `packed_experts/layer_29.bin` | `1,417,674,752` | `04084b648efd21ac11c1343c28e7c9247a75a8e102bee35eca8b6b6319b2be1a` |
| `packed_experts/layer_30.bin` | `1,417,674,752` | `f0a3788fe43b258dac79154df39ec4ca71b2d8de6742f0d72e08a040e2598f4a` |
| `packed_experts/layer_31.bin` | `1,417,674,752` | `c50bafe62c63d4cc7f5bff20d087597a47e8c02e13ff02905a358084ed60f1ba` |
| `packed_experts/layer_32.bin` | `1,417,674,752` | `8c25f2aff5f3cd3209087b3fa8912bcde1bf451c086ce13a773efe92ccf02d14` |
| `packed_experts/layer_33.bin` | `1,417,674,752` | `042bb1847e1a03f920a75d3446a0a316aa21bae3e2ab4f46c93b6c269ad1707a` |
| `packed_experts/layer_34.bin` | `1,417,674,752` | `939a739184456f20cfe528944fdfab725a0d835a64d3399d6f071793101c1ee7` |
| `packed_experts/layer_35.bin` | `1,417,674,752` | `237d703fc6db59da99bb9da7ed1f6f23996e35b26b3f1a32e3b3d1a710500c08` |
| `packed_experts/layer_36.bin` | `1,417,674,752` | `f4504e2ac7b57dc63ae34809391f6968c44b5222b5bb06b8e5cb7b5f66b7f0e9` |
| `packed_experts/layer_37.bin` | `1,417,674,752` | `270f010ad7e6176354519f165f0b81261dd981f95a36f5f8adeccf3409b1a5e1` |
| `packed_experts/layer_38.bin` | `1,417,674,752` | `3e38bbea4166be018d919017ab2f67d060f5caa44a735a40c29d1c09cef5dbc9` |
| `packed_experts/layer_39.bin` | `1,417,674,752` | `93baa24bb4ff97087deb17042e57473cca4e0c6e69ce5401918bc9afa6359893` |
| `packed_experts/layer_40.bin` | `1,417,674,752` | `f52b26d2d956d9498fc99152ac75e106874a596f023f2a0cf59eff4c2278c8c8` |
| `packed_experts/layer_41.bin` | `1,417,674,752` | `13e3ce1971bb8ecd130b725ad9ee0856bbb5ffa33e880041eda1e69123959ef9` |
| `packed_experts/layer_42.bin` | `1,417,674,752` | `7ec491448b79cb7990ebdf25027bf69a36f2189d730a50f6826d8351dbe3c1f5` |
| `packed_experts/layer_43.bin` | `1,417,674,752` | `3017dbc1f631f2003a731911bdd5f1d5a2d7b590d1d298429c15a400d70e7784` |
| `packed_experts/layer_44.bin` | `1,417,674,752` | `317390079b6c0e09429ce49a05bdbbf54e154f10b25aedebe3ee803d7254957e` |
| `packed_experts/layer_45.bin` | `1,417,674,752` | `19e16f24e99f32eeab57588cfe68116fd849181b49a23aa5d577688b9732c12a` |
| `packed_experts/layer_46.bin` | `1,417,674,752` | `d7c3bc2e5f179a37a5e92f1cc63d9ebcb40831dda04df45296ba9c633e7de52a` |
| `packed_experts/layer_47.bin` | `1,417,674,752` | `ff8c90e553767fc06ed052886fc89b64d0347fe96dd83b59c5a7d5b68580ac94` |
| `packed_experts/layout.json` | `54,048,230` | `29f2cb43be7e90f5f011ff658f3465c44fb5b191f18c6abbdd13ebdd9ac8e5fa` |
| `ple_constants.json` | `701` | `3b45fa976eac41241ff5d684cfb8ff76a6fd32acc17cf3b78b3717e5f65dd632` |
| `tokenizer/chat_template.jinja` | `9,004` | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` |
| `tokenizer/config.json` | `87,466` | `4524cc985e04b045bae8ddf55627a23b248a20375c8c7074745a4a3886169553` |
| `tokenizer/tokenizer.json` | `12,809,320` | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| `tokenizer/tokenizer_config.json` | `9,984` | `207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e` |
