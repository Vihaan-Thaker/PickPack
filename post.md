<!--
  DRAFT blog post for PickPack (arXiv:2612.01902). Rendered by index.html: Markdown + $...$ / $$...$$ math (KaTeX).
  Interactive figures are the <div class="widget" data-widget="..."> blocks; their code is in assets/widgets.js.
  Sources for the numbers:
    - the arXiv paper (Tables 1-9);
    - the rebuttal results doc ("Pick Pack Results Doc"): LogN on both arms of Table 1 (Pack_JL + LogN 84.26 / 75.32),
      base-score decision ablation, local-window ablation, Mistral / Llama-3.1 with Jet-Long and DCA, Pack_JL alone at 4M (24.7),
      post-trained dense + LogN (88.32 / 81.85), sparsity sweep;
    - the codebase: wt-jet-blasst/accuracy_stats.json and QWEN3_SPARSITY_SWEEP_STATUS.md (sweep accuracy and H100 times),
      wt-sparsity-probe (what Pick skips; assets/data/probe_qwen3_8b.json).
-->

**PickPack** is a training-free method that lets a model operate far past the context window it was trained on, while reducing the quadratic cost of attention involved in the computation. It works inside a single FlashAttention pass: **Pack** maps every query–key pair back into the trained window, using any training-free position map such as Position Interpolation, DCA or Jet-Long, and **Pick** skips the blocks of keys that contribute little to the output. Surprisingly, skipping keys past the training window improves both accuracy and speed. PickPack matches or beats dense attention under the same map while running faster, and it beats the context-extension recipes that Qwen ships with its released models at every length from 128K to four million tokens.

Our main findings:

1. **Sparsity improves context extension, whichever position map it is added to.** On Qwen3-8B, Pick keeps or improves accuracy with Jet-Long's map, DCA and a three-region map, gaining up to 3.56 RULER points over the same map without it. It holds on Mistral and Llama-3.1 as well.
2. **Higher sparsity lowers latency and, up to a point, increases accuracy.** On Qwen3-8B at 128K, every sparsity level from 40% to 80% is significantly more accurate than skipping nothing, while prefill gets 1.16–1.34× faster.
3. **It beats the recipes Qwen ships with its models.** Swapping the released YaRN or DCA recipe for PickPack on Qwen2.5, Qwen3.5 and Qwen3.8 is 1.0–11.0 points more accurate and up to 1.2× faster, from 128K to one million tokens.
4. **It extends to four million tokens.** That is 16× the window Qwen3.5-9B was trained on, and PickPack reaches 34.0 QAMPARI coverage there against 22.4 for YaRN, with Pick accounting for 9.3 of those 11.6 points of gain.

## 1. Introduction

### 1.a What is context extension

A model's **context window** $W$ is the length of the longest input sequence that it was trained on. Most open models are trained on 32K to 256K tokens, yet agents, coding assistants and retrieval pipelines now hand them millions. **Context extension** means making a model work on inputs longer than the window $W$ it was trained on. One way is to keep training it on longer sequences, which needs longer training data and an equally larger compute capacity. **Training-free** context extension leaves the weights alone and changes only how attention is computed at inference, so it applies to any pretrained checkpoint without modification.

Training-free context extension has mostly been a question of *positions*. Position Interpolation, Self-Extend, DCA, Jet-Long and others remap the positions attention sees so that they stay inside the trained window, and then attend to every key (section 2). PickPack keeps these maps and adds *sparsity*: it also changes how many keys each query attends to (section 3).

### 1.b Two problems past the training window

Stretching a model beyond its trained window $W$ runs into two problems.

**Distances the model has never seen.** With rotary position embeddings (RoPE), attention sees the *distance* $i - j$ between a query at position $i$ and a key at position $j$, and in training that distance never went past $W$. At 4× the window, more than half of all query–key pairs are farther apart than anything seen in training; at 32×, almost all of them are.

**Too many keys, and too much compute.** Even with every distance back in range, a query at position one million still spreads its softmax over a million keys, while in training it never saw more than $W$. Attention gets flatter and the mass on the relevant evidence gets diluted ([Han et al., 2024](https://arxiv.org/abs/2308.16137); [Nakanishi, 2025](https://arxiv.org/abs/2501.19399)). On top of this, every extra token costs quadratically: dense prefill on Qwen3-8B takes 15 s at 128K tokens and 760 s at 1M, 50 times longer for 8 times the tokens. The figure shows how all three grow with the context.

<div class="widget" data-widget="grow"></div>

The first problem is about *where* keys sit, and **Pack** addresses it by mapping every distance back into the trained range. The second is about *how many* keys each query attends to, which no position map changes; **Pick** addresses it by skipping the blocks of keys that contribute little to the output.

## 2. Pack: any map that keeps distances in range

A **Pack recipe** gives every query–key pair new positions $\phi_q(i,j)$ and $\phi_k(i,j)$. It is valid if every mapped distance stays inside the trained range:

$$0 \le \phi_q(i,j) - \phi_k(i,j) \le W-1 .$$

Most training-free extension methods are Pack recipes, and they differ in how they fit a long sequence into that range. Position Interpolation ([Chen et al., 2023](https://arxiv.org/abs/2306.15595)) divides every position by $L/W$ for a context of $L$ tokens. ReRoPE ([Su, 2023](https://kexue.fm/archives/9708)) caps distances at a fixed value. Self-Extend ([Jin et al., 2024](https://proceedings.mlr.press/v235/jin24b.html)) and Jet-Long ([Tang et al., 2026](https://arxiv.org/abs/2607.07740)) keep nearby keys at their true positions and group far ones by floor division, which Jet-Long writes with a local window $w$ and a group size $G = \lceil L/W \rceil$:

$$\big(\phi_q, \phi_k\big) = \begin{cases} (i,\ j), & i - j < w, \\ \big(\lfloor i/G \rfloor,\ \lfloor j/G \rfloor\big), & \text{otherwise.} \end{cases}$$

DCA ([An et al., 2024](https://proceedings.mlr.press/v235/an24b.html)) splits the sequence into chunks and reuses the same positions inside each one. 

The figure below compares four of these maps on a model trained with a 32K window. Hover over the matrix to zoom in on 16 consecutive keys.

<div class="widget" data-widget="pack"></div>

The zoom shows the trade-offs. PI keeps neighbouring tokens apart, but at fractional positions between the ones the model saw in training. Jet-Long uses only positions the model has seen, but gives $G$ neighbouring tokens the same one. DCA keeps neighbours one position apart, but repeats the same positions in every chunk. Each map brings every distance back into range, but each query still attends to every preceding key.

## 3. Pick: skip tiles inside the FlashAttention loop

FlashAttention splits the queries and keys into blocks and, for each block of queries, walks over the key blocks one tile at a time. To compute the softmax in one pass it keeps a **running maximum** $u$ of the scores seen so far for each query row.

<figure class="img" style="margin:28px 0"><img style="display:block;width:100%;max-width:100%;height:auto;border-radius:8px" src="assets/flashattention_tiles.png" alt="FlashAttention walks one block of queries over the key tiles, keeping a running maximum u, running sum l and output accumulator O on-chip; the full attention matrix is never written to memory."></figure>

A **Pick rule** decides, inside that loop, whether to compute a tile, using only the tile's scores under the Pack map and a fixed-size summary per query row. It needs no extra pass over the keys, so any Pick rule composes with any Pack recipe. It also runs during decoding, where a decode step is a single query row walking over the cached keys.

The rule we use is BLASST's ([Yuan et al., 2026](https://arxiv.org/abs/2512.12087)). It keeps a tile only if some row comes close to its running maximum:

$$\text{keep the tile} \iff \max_{r}\ \big(\tilde m_r - u_r\big) \ \ge\ \log \lambda , \qquad 0<\lambda<1 ,$$

where $\tilde m_r$ is row $r$'s largest score in the tile. Otherwise the kernel skips the exponentials and the product with the values for that tile. Every key in a skipped tile scores at least $\log(1/\lambda)$ below the best score already seen, so its softmax weight would have been below $\lambda$. BLASST uses this test inside the trained window; we apply it beyond the window, to the scores *under the Pack map*.

How does such a rule behave on a long row of keys? The toy below walks one query row through the far tiles, after the local window has been computed in full.

<div class="widget" data-widget="pick"></div>

The first far tile, the attention sink, has a high score; it is always kept and sets a high bar early. Tiles holding real evidence stand well above the bar. Most of the rest fall below it and are skipped, which drops only a little attention mass.

**Sparsity is a knob.** As in BLASST, we set $\lambda = a/L$ and calibrate $a$ for each task and length to hit a target fraction of skipped tiles. Hitting a sparsity needs no labels, only the prompts. Section 5 sweeps it from 10% to 80%.

**Where the speedup comes from.** The skip test reads each tile's scores, so $QK^\top$ is computed for every tile, and each skipped tile saves the exponentials and the product with $V$. Since the local window and the rest of the layer run as before, the gain grows with sparsity and context length: skipping half of the far tiles gives about 1.1–1.2×, and the speedup keeps rising as more tiles are skipped and contexts get longer.

## 4. Why skipping makes the model more accurate

Our hypothesis is that sparsity partly undoes the crowding of section 1.b. Pack keeps every distance in range, but squeezes many more keys into that range than the model ever saw, which flattens attention. Skipping the keys that would get almost no weight anyway brings each query's softmax closer to what it looked like in training.

To test this we need a ground truth, and beyond the window there is none. So we **simulate an extension inside the window**: we pretend Qwen3-8B, trained on $W =$ 32K, was trained on only $W/G$ tokens, where $G$ is the extension factor (the group size from section 2). A 32K-token input is then $G$ times longer than this pretend window, yet still inside the real one, so dense attention at its true positions gives the model's own output as a reference. We run Jet-Long's Pack map, built for the pretend window, on the same input, with and without Pick, and measure how far each output is from that reference. Pick lowers the relative error from 0.156 to 0.122 when simulating a 2× extension, and from 0.241 to 0.216 at 4×, by 21% and 11%. Sparsity moves the extended attention toward what the model computes inside its trained window.

**LogN scaling complements Pick on the same problem.** It sharpens the attention of queries beyond the window by scaling each query in proportion to the log of its position ([Bai et al., 2023](https://arxiv.org/abs/2309.16609); [Nakanishi, 2025](https://arxiv.org/abs/2501.19399)):

$$q_i \leftarrow \tau(i)\, q_i, \qquad \tau(i) = \max\!\left(1,\ \frac{\log(i+1)}{\log W}\right).$$

Inside the window $\tau = 1$, so the model is unchanged there. Because $\tau$ depends only on the query's position, it is applied before the kernel and leaves both Pack and Pick intact. The two add up: on Qwen3-8B at 128K, LogN lifts the Jet-Long map from 70.00 to 75.32 on RULER, and Pick on top of both reaches 78.88.

### What Pick skips, and which scores it should look at

Pick decides from the scores under the Pack map, which the kernel computes anyway. The alternative is to decide from the original positions, with the model's own RoPE, and attend under the map only to the tiles that survive. That costs a second $QK^\top$ for every tile. We tried both on Qwen3-8B with the Jet-Long map, setting the threshold for 50% sparsity under each rule, and recorded every keep-or-skip decision on 30 books from PG-19.

<div class="widget" data-widget="probe"></div>

Accuracy barely moves: on RULER, deciding on original positions scores 84.68 against 84.71 at 64K, and 71.75 against 72.05 at 128K. But the two rules skip different keys. Deciding on original positions skips more of the nearby far keys and fewer of the most distant ones, and drops 1.7× to 2.5× more of the far attention mass that the mapped attention actually uses (8.3% and 13.5%, against 4.9% and 5.4%). Deciding under the map is free, and closer to the computation it approximates.

The heatmap also shows how uneven the work is. At 50% sparsity on average, about a quarter of heads skip under 10% of their far tiles, while another quarter skip over 90%. At 128K the first four layers are almost dense, skipping 2–7% of their tiles, while layers 7, 10 and 11 skip more than 80%. Some heads skip more the farther the key is; others skip mid-range keys and keep the farthest ones. The attention-sink tile was never skipped, under either rule. One threshold produces all of this, because each decision depends on that row's own scores.

## 5. Results

We evaluate on RULER (synthetic retrieval and aggregation), LOFT (retrieval-augmented QA over real corpora) and PG-19 (language modeling on books). Unless noted, speedups are over dense attention under the same position map, per query, on H100 GPUs.

### Pick on top of any Pack

If the gains come from sparsity, they should not depend on one map or one model. So we compare each Pack recipe with and without Pick, on the same prompts.

<div class="widget" data-widget="anypack"></div>

On Qwen3-8B, Pick keeps or improves accuracy under all three maps: by up to 2.05 RULER points with Jet-Long's map, by 3.56 when both arms use LogN scaling, and within 0.13 points with DCA. The gain holds for Jet-Long local windows of 1K, 2K and 4K tokens. Across Qwen3 sizes from 1.7B to 14B, it is more accurate in seven of the eight size–length combinations, with or without LogN.

### Sparsity lowers latency and raises accuracy

How much should Pick skip? We swept the sparsity from 0 to 80% on Qwen3-1.7B and Qwen3-8B at 64K and 128K, scoring 100 prompts on each of four hard RULER tasks and timing prefill on an H100.

<div class="widget" data-widget="dial"></div>

Prefill time falls steadily with sparsity: at 80% it is 1.21–1.22× faster at 64K and 1.34–1.36× faster at 128K. Accuracy does not fall with it. On Qwen3-8B at 128K, every level from 40% to 80% is significantly more accurate than skipping nothing, by up to 4.60 points at 70%. At 64K the best range is 50–60% (+2.13 and +2.43 points), and at 80% accuracy starts to drop. The 1.7B model peaks at 50% at both lengths. Longer contexts and the larger model benefit from more sparsity.

The same holds after post-training. On the post-trained Qwen3-8B with LogN scaling on both arms, 20–60% sparsity beats dense attention at 128K (82.26–83.12 against 81.85 on all 13 RULER tasks) and stays within 0.25 points of it at 64K, while 60% sparsity runs 1.16× faster at 64K and 1.25× faster at 128K.

Pick also runs during decoding, where it skips 66% of the tiles. For one request on Qwen3-8B that generates 8K tokens (H200; two GPUs at 1M):

| Context | Prefill | Decode | Whole request |
|---|---|---|---|
| 128K | 1.21× | 1.05× | 1.07× |
| 256K | 1.26× | 1.10× | 1.14× |
| 512K | 1.24× | 1.19× | 1.22× |
| 1M | 1.25× | 1.17× | 1.22× |

### Against the recipes models ship with, up to four million tokens

Released long-context models come with their own extension recipe, YaRN or DCA, run with dense attention. We replace it with PickPack (Jet-Long's map, Pick and LogN), without any training.

<div class="widget" data-widget="released"></div>

PickPack is more accurate on every model, by 1.0 to 11.0 points, and up to 1.2× faster. That includes models trained with 256K windows and Qwen3.5, which mixes linear-attention and softmax-attention layers. Past one million tokens, YaRN loses accuracy faster: from 1M to 2M on Qwen3.5-9B, PickPack's lead on needle retrieval grows from 2.1 to 16.7 points, and on QAMPARI it grows from 3.8 points at 1M to 11.6 at 4M. At 4M, Jet-Long's map alone scores 24.7: the map adds 2.3 points over YaRN, and Pick adds the other 9.3.

### Against other selection-and-remapping methods

Several methods already combine token selection with remapped positions: they pick context blocks or tokens and then assign them positions inside the trained window. PickPack instead fixes the positions with a training-free map and selects inside the attention pass, from the scores under that same map. On Llama-3-8B-Instruct (trained on 8K), averaged over four hard RULER tasks:

| Method | 32K | 64K |
|---|---|---|
| InfLLM | 29.00 | 24.17 |
| ReAttention | 40.17 | 36.17 |
| <span style="font-variant:small-caps">Pack</span><sub>JL</sub> | 56.13 | 40.87 |
| <span style="font-variant:small-caps">Pick</span><sub>BL</sub> ∘ <span style="font-variant:small-caps">Pack</span><sub>JL</sub> | 64.27 | 46.07 |
| <span style="font-variant:small-caps">Pick</span><sub>BL</sub> ∘ <span style="font-variant:small-caps">Pack</span><sub>JL</sub> + LogN | **64.83** | **65.80** |

## Limitations and what's next

We calibrate $\lambda$ per task and length. The calibration needs no labels, but the right value varies across tasks (at one million tokens on Qwen2.5-7B, the factor $a$ ranges from 60 to 381), so one threshold per model would not give the same sparsity everywhere. In hybrid models such as Qwen3.5, PickPack sparsifies only the softmax-attention layers. And today the Pack map fixes positions in advance; assigning positions to the blocks that Pick keeps is the natural next step.

The broader point is that sparse attention is not only a way to save compute. Beyond the trained window it also helps the model generalize, because fewer competing keys keep attention closer to what the model learned.

**Paper:** [arXiv:2612.01902](https://arxiv.org/abs/2612.01902) · **Code:** [github.com/skylight-org/PickPack](https://github.com/skylight-org/PickPack)

```bibtex
@article{agrawal2026pickpack,
  title   = {PickPack: Scaling Context Extension to Millions of Tokens with Sparse Attention},
  author  = {Agrawal, Kumar Krishna and Thaker, Vihaan and Ranjan, Keshaw and Dixit, Prithvi and Desai, Aditya},
  journal = {arXiv preprint arXiv:2612.01902},
  year    = {2026}
}
```
