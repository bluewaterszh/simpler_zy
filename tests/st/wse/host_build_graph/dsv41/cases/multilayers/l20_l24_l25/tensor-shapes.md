# L20 → L24 → L25

The Simpler test in this directory checks the logical outputs against the CPU reference and verifies the resident Device and Core bindings.

The same batch of eight tokens crosses three consecutive grouped Runs
on one Worker. Each layer has one Host submission, one NEXT_LEVEL node,
four Device dispatches and one terminal wait. The next layer borrows
the completed storage. Report its confirmations of predecessor handles
separately from new submissions and from the waits in rejection tests.

| Layer | Tasks | Blocks | Producer and consumer |
| ----- | ----: | -----: | --------------------- |
| L20 | 89 | 1808 | K60 and K132 update the caches, K138 publishes selections and candidate replicas, K134 reads selected records |
| L24 | 84 | 1720 | K138 rescores the L20 candidates, K134 reads the new selection |
| L25 | 68 | 1440 | K134 uses the accepted L24 selection and L20 pool |
| Full chain | 241 | 4968 | Three distinct root submissions and 12 Device dispatches |

```bash
python -m pytest tests/st/wse/host_build_graph/dsv41/cases/multilayers/l20_l24_l25 --platform wsesim --manual include --device 0-3
```

## Attention handoff

L20 and L24 use separate Indexer projections. Only scoring stripes need Q
and a 64-byte BF16 weight row. L24 checks the inherited transform and
the exact BF16 matrix digest before reading L20 split K and scales.

| Data | Producer layout | Actual reader |
| ---- | --------------- | ------------- |
| L20 `compressed_pool` | One home-GM U8[256,320] pool with four home views | K134 in all three layers |
| `compressed_pages` | The original two U32 pages and eight live one-word prefixes | L24 and L25 reuse the L20 K134 prefixes at the same addresses |
| `split_pages` | One U32 page per split replica | Only the active L24 stripes need local page data |
| L20 split K and scales | Cores 0–7 hold U8[128,64] codes and U8[128,4] scales | L24 reads selected rows through the ordered K and scale endpoints |
| L20 `candidate_blocks` and `cand_pool` | Eight root I32[2049] headers, each with 14 further replicas | All 120 L24 receivers bind their own original L20 records |
| L24 `selected_positions` | One I32[513] root per token and nine further local records per root | L24 and L25 use the same 80 selection addresses |

The physical roots in logical token order are 0, 3, 30, 33, 60, 63, 90
and 93. The SRAM initialization batch sets the unused fields to -1.
K138 joins the root PEs and sends only the bounded count and ID prefix.
The original full headers, including all padding, are checked exactly.

The short history needs one compressed segment per token. Eight primary
readers share valid rows with eight paired readers. The other cache
lanes need no record storage. Lane zero computes the window for each
half of 32 heads. Selection, page prefixes, active K and scale directories,
pair destinations and every candidate replica are checked against the
actual arguments. The independent `l20_cand_pool` comparison is separate
from `layer_precision`.

## MoE to the next layer frontend

In every layer the graph orders Gate, FFN Down and K136 explicitly.
K136 uses the same 80 dense HC positions and the same four Devices.
Rank `r` writes both `x` and `pre_mix` on child `r % 4`, Core `r // 4`.
The following HC stage consumes those same SRAM views. Its owner and
the cache leases remain valid through the final reader.
See [task completion](../../common/tensor-shapes.md#task-completion).

Each layer retains the full BF16 Down outputs in Gate order. Ranks 0–79
hold three routed shards of shape `[capacity,64]`. Ranks 80–119 hold
one shared shard of shape `[capacity,128]`. The default capacity is 16.
Each producer packs the eight local rows in token order. Combine receives
only `[8,64]` for each expert, including its half of the shared shard.
The Gate counts and origin maps stay with the Down computation.

CPU computes experts 3–5 for the fixed sample from each layer's independent reference FFN inputs, producing unweighted BF16 rows with shape [8 token, 3 experts, 5120 hidden]. Deployment splits hidden into 80 shards of [8, 3, 64] and writes them directly to combine-core SRAM before startup. Device `ffn_entry` computes local experts 0–2 and shared.

`combine` looks up BF16 expert rows in the Top-6 order provided by device Gate, multiplying and accumulating directly with FP32 routing weights. The sum of six routed branches is first rounded to BF16, then added to BF16 shared and rounded to BF16, before applying the HC residual and coefficients. Four PEs each process two tokens, with two 32-column vector tiles per PE. The [multi-layer Golden](golden.py) checks the combined activations.

| Layer-tail tensor | Logical shape and type | Local layout on cores 0–79 |
| ----------------- | ---------------------- | -------------------------- |
| `x` | [8, 4, 5120] BF16 | Core `b` holds the corresponding 64 columns with shape [8, 4, 64] |
| `pre_mix` | [8, 4] FP32 | One identical [8, 4] replica per core |

L24 and L25 `hc_qa` directly read the two addresses written by the preceding layer on the same core. The chain retains the MLA, WO, HC, Gate and FFN frames of each completed layer through final comparison.
After the last reader finishes, the caller releases the chain with `binding.close()`. Replacing the final SRAM
binding also releases these frames. Gate's eight selection records follow the score producers, which may
use different Cores from the FFN output shards when the caller remaps the stages.

## Numerical acceptance

All three resident layers use ordinary Gate dispatch, BF16 FFN projection
outputs, compensated FFN and WQ-B projections, and online softmax. L25
selects WQ-B entry 137. The CPU reference runs `evaluate_recipes` with
`wse_mhc=True` for L20 and L24, then L25's own `evaluate`. L24 consumes
the logical L20 combined K and pages. Each reference layer combines its
own expert rows before passing the result to the next reference layer.
This case requires exact L20 split and combined K bytes, including all
replicas. The single-layer FP4 byte budget applies only to standalone L20.

Primary acceptance uses CPU to compute caches, selected positions, `x`, and `pre_mix` layer by layer from the logical L20 inputs. This recurrence is the reference for L24 and L25 windows, expert outputs, routing weights, and `pre_mix`. Page tables, selected positions, routing IDs, and historical window records are compared exactly item by item; each layer also checks that all 80 `pre_mix` replicas match elementwise.

The full-layer `x` NRMS limits for L20, L24, and L25 are 0.8%, 1%, and 3%, respectively. Accounting for accumulated inter-layer BF16 and FP8 error, newly written L24 and L25 window records are checked row by row using decoded values, with NRMS limits of 1% and 5.5%; the per-row limits for expert outputs are 2.5% and 6.5%.

To investigate a single-layer discrepancy, pass the simulation snapshot to `reference(..., actual_boundary=...)` to recompute downstream results from the captured preceding-layer `x` and `pre_mix`.
