# Kernel Track Final Submissions (Team `maxgrev`)

Final readable-source submissions from the Kernel Track (October 22 – November 5, 2026; 1× NVIDIA H200 SXM). Challenge starter/harness files (`TASK.md`, `AGENTS.md`, `reference.py`, `baseline.py`, `checks.py`, `nvfp4.py`) are omitted; all files here are standalone Python + inline Hopper CUDA/Triton submissions licensed under **Apache-2.0** (with upstream MIT/Apache-2.0 notices preserved in place and in [`../NOTICE`](../NOTICE)).

| Board | Final Rank | Rerun Median | Public Score | File | Provenance & Key Additions |
|---|---:|---:|---:|---|---|
| **Decode layer** *(sets overall rank)* | **79 / 1,301** | **2.3084×** | 2.3138× | [`muse_decode_layer/ag43.py`](muse_decode_layer/ag43.py) | Built on `alygg77` / `vjeux` / `keell0renz` / `rohanarun` public bases + ~30 stacked lab-proven changes (PDL early triggers, side-stream routing plan, dynamic full-attention tile pool, lossless 5-bit NVFP4 block scales & 12-bit unpooler weights, release-warp finisher). Step-by-step build log in [`muse_decode_layer/README.md`](muse_decode_layer/README.md). |
| **BF16 projections** | 97 / 1,747 | **1.5802×** | 1.5995× | [`muse_bf16_proj/kl_bf16.py`](muse_bf16_proj/kl_bf16.py) | Plain-source per-shape dispatcher adapted from `keell0renz` (`chenwainuo`, `vjeux`, `NathenFernandes` MIT, `alygg77` cuBLASLt pins) with additional unpooler `m=128`, `o` `m=16`, and pooler `m=32` selections. |
| **Expert block (MoE W4A16)** | 114 / 1,427 | **2.4124×** | 2.4254× | [`muse_moe_w4a16/moe26.py`](muse_moe_w4a16/moe26.py) | Standalone MoE extraction of our `ag26` decode expert stack (`b4` lossless 5-bit scales, `WGS` warm final pass & `WGSST` tuning) on `alygg77` / `vjeux` / `rohanarun` MIT base. |
| **Prefill layer** | 216 / 900 | **1.7948×** | 1.8042× | [`muse_prefill_layer/ag_p2.py`](muse_prefill_layer/ag_p2.py) | Credited Apache-2.0 copy of `alygg77` / `vjeux` prefill layer submitted after our earlier FP8-activation prefill runs (`2.0215×`) were disqualified under the lossless precision rules. |
| **Attention decode** | 284 / 1,381 *(close)* | **2.5466×** | 2.6201× | [`muse_attention_decode/a2.py`](muse_attention_decode/a2.py) | `vjeux` / `alygg77` fused gated-attention base with our `q_len=8` softmax byte-packing adjustment (`job fec1f031dec94b97`). |

For the full engineering breakdown of what worked, what failed, and how these kernels were ported into the 8×H200 Serving Track, see [`../docs/postmortem/part1-technical-postmortem.md`](../docs/postmortem/part1-technical-postmortem.md).
