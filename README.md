# PickPack blog post (draft)

A static page: the text lives in `post.md`, the six interactive figures in `assets/widgets.js`.
There is no build step. It is ready for GitHub Pages as is.

```
index.html                      page shell: renders post.md (marked + KaTeX from jsDelivr), mounts the figures
post.md                         the blog text, edit this
assets/style.css                layout, light and dark themes
assets/widgets.js               the interactive figures
assets/data/probe_qwen3_8b.json keep/skip statistics for the "probe" figure
.nojekyll                       tells GitHub Pages to serve post.md raw
```

## Preview locally

`fetch('post.md')` does not work from `file://`, so serve the folder:

```bash
cd PickPack_Blog && python3 -m http.server 8765
```

Then open http://localhost:8765.

## The figures and where their numbers come from

Each one sits in `post.md` as `<div class="widget" data-widget="NAME"></div>`, right after the paragraph that raises its question.

| Name | Section | What it shows | Source |
|---|---|---|---|
| `pack` | 2. Pack | Distances under Native / PI / Jet-Long / DCA from 32K to 1M; a zoom on 16 consecutive keys (Jet-Long merges G of them into one position, PI makes them fractional, DCA wraps per chunk) | computed in the browser; DCA settings from `context_extn/dca.py` (max distance 24,576, local window 4,096) |
| `pick` | 3. Pick | The skip test over far tiles for one query row: play/step, λ slider, calibrate to 20–80% sparsity, mass dropped, output error | synthetic scores, labelled as such |
| `probe` | 4. What Pick skips | Per-head skip fraction of Qwen3-8B at 64K/128K, skip rate vs distance, deciding on mapped scores vs original positions, dropped mass | rebuttal sparsity probe: `wt-sparsity-probe/results/sparsity_probe/{A,B}-{64k,128k}`, `sparsity_probe_summary.md` |
| `anypack` | 5. Pick on top of any Pack | Pack alone vs Pick ∘ Pack: three maps and local windows (Qwen3-8B), Qwen3 1.7B–14B with and without LogN | paper Tables 1–2; rebuttal results doc (LogN on both arms, local window) |
| `dial` | 5. Sparsity | Accuracy change (± paired SE) and H100 prefill time vs sparsity 0–80%, Qwen3 1.7B/8B at 64K/128K | `wt-jet-blasst/accuracy_stats.json`, `QWEN3_SPARSITY_SWEEP_STATUS.md` |
| `released` | 5. Released recipes | Table 3 (released recipe vs PickPack) and Table 4 (Qwen3.5-9B, 1M to 4M), plus the Jet-Long map alone at 4M | paper Tables 3–4; rebuttal results doc (24.7 at 4M) |

## Before publishing

- Fill in the Acknowledgements at the end of `post.md`.
- The probe, the sparsity sweep, Mistral/Llama-3.1 and the 4M Pack-only point are rebuttal results, not in arXiv v1.
- Optional: a hero image or Figure 1 from the paper under the title.

## Deploy on GitHub Pages

Option A: a repo of its own. Push this folder as the repo root, then in Settings → Pages choose "Deploy from a branch", `main`, `/ (root)`.

Option B: inside the code repo. Copy the folder to `docs/` in `skylight-org/PickPack`, then in Settings → Pages choose `main`, `/docs`.
