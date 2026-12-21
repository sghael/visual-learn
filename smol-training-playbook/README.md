# Smol Training Playbook

An interactive companion to Hugging Face's [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook), the account of how the 3-billion-parameter language model SmolLM3 was designed, trained and released in 2025. An overview and ten chapters hold 48 figures.

Open `index.html` from disk, or run `pnpm serve` and open port 8000. There is no build step and the pages have no dependencies. Google Fonts are optional; system fonts replace them offline.

## Chapters

| Page | What it teaches | Figures |
|---|---|---|
| `index.html` | The whole run on one timeline | Timeline |
| `01-compass.html` | Whether to train a model at all | Decision path, goal mapper, release-cadence model |
| `02-ablations.html` | Small experiments and evaluation | Parameter counter, evaluation formats, noise simulator, compute budget |
| `03-attention.html` | Attention, its cache and tied embeddings | Attention arcs, 3D key-value cache, head sharing, document masks, tied embeddings |
| `04-position.html` | Rotary position embeddings and long context | Rotation dials, 3D helix, relative distance, similarity decay, RNoPE layers, attention masks |
| `05-moe.html` | Mixture of experts, hybrid attention, tokenizers | Router, sparsity of released models, linear-attention crossover, family chooser, tokens per word |
| `06-optimization.html` | Optimizers, schedules, batch size, scaling laws | 3D loss surface, learning-rate sweep, schedules, batch noise, scaling map |
| `07-data.html` | Data mixtures and curricula | Mixture builder, repetition, training stages, annealing ablation |
| `08-marathon.html` | Bugs found during the full run | Four case files, identical seeds, loss spikes, context ladder |
| `09-post-training.html` | Fine-tuning, preference optimization, reinforcement learning | Score noise, chat template, data mixture, packing, length penalty, stage results |
| `10-infrastructure.html` | GPUs, bandwidth and cluster size | Bandwidth ladder, roofline, 3D cluster, GPU count, Amdahl's law |

## Accuracy

- The playbook, read in December 2026, is the source for every number unless a figure says otherwise. Results it quotes from other papers are cited as it reports them; those papers were not checked separately.
- Each figure carries a tag naming where its numbers come from. **Simulated** marks toy models and curves drawn to match a description. They are not the playbook's measurements.
- Where the playbook appears inconsistent, a note on the page says so. Examples are two different ablation token counts in chapter 2, swapped configuration labels in chapter 8, the direction of the DPO β setting in chapter 9, and mixed baselines for the FP8 peak and for utilization in chapter 10.
- Two facts come from outside the playbook. The released Llama 3 models use 8 key/value heads ([Llama 3 paper, table 3](https://arxiv.org/html/2407.21783)). NVIDIA rates FP8 on the H100 SXM at 3,958 TFLOPs "with sparsity" ([H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)); the 1,979 used in chapter 10 is half of that, because sparsity doubles the rated figure.
- The GPU-count, roofline and Amdahl figures use rated or published limits and ignore effects such as failures and stragglers.

## Differences from the house style

- Pages use the full browser width. From 1100 px, text sits beside the figure it introduces, so notes appear in the text column instead of a separate margin.
- Four figures are 3D, because the project's owner asked for 3D where relevant. They rest on a fixed view and rotate by button, drag or arrow keys.
- Figures are drawn on canvas. The readout below each one repeats its main values as text.

## Code

- `assets/site.css` is a copy of `house-style/base.css` followed by the rules for these pages.
- `assets/core.js` holds the page frame, controls, chart helpers and 3D renderer. `assets/chNN.js` holds the figures of one chapter, each a self-contained function attached to a `<div id>`.

## Tests

Run `pnpm install --frozen-lockfile`, then `pnpm test`. The tests check every page at 1440 and 390 px, operate every control, step through every inspectable item with the arrow keys, check that nothing moves before Play and that Reset restores the resting view, and compare computed values with their formulas. `CAPTURE=<folder> pnpm test` also writes screenshots. `TEST_BASE_URL=https://sghael.github.io/visual-learn/smol-training-playbook/ pnpm test` checks the published copy.
