# Abliterating Universal LLM Slop

A mechanistic interpretability project to identify and permanently remove the "slop" direction from language models - the tendency toward excessive verbosity, flowery clichés, and characteristic "AI-ese" patterns.

## What is "Slop"?

LLM "slop" refers to the distinctive verbal patterns that make AI-generated text immediately recognizable:
- Overused words: *delve*, *tapestry*, *testament*, *multifaceted*, *nuanced*
- Corporate buzzwords: *leverage*, *synergy*, *holistic*, *paradigm*
- Purple prose: *emotional landscape*, *indelible mark*, *shimmering*
- Unnecessary qualifiers: *"It's worth noting that..."*, *"Interestingly..."*

## Approach

Based on [Arditi et al., 2024](https://arxiv.org/abs/2406.11717) ("Refusal in Language Models Is Mediated by a Single Direction"), we hypothesize that slop is also mediated by a single direction in activation space.

**Method:**
1. Generate 1,000 (Clean, Slop) text pairs across 4 domains
2. Extract mean difference vectors per domain
3. Test cross-domain similarity (hypothesis: >0.8 cosine similarity)
4. Abliterate the universal slop direction from model weights
5. Evaluate with blind Opus judge

## Dataset

We generated a multi-domain dataset to ensure the slop vector generalizes:

| Domain | Examples | Slop Characteristics |
|--------|----------|---------------------|
| General Knowledge | 250 | tapestry, delve, journey, multifaceted |
| Corporate Email | 250 | leverage, synergy, circle back, bandwidth |
| Code Comments | 250 | robust, mechanism, facilitates, elegant |
| Creative Writing | 250 | shimmering, ethereal, emotional landscape |

## Installation

```bash
pip install transformer_lens torch einops jaxtyping anthropic datasets
```

## Usage

```bash
# Generate dataset (already done - slop_dataset.json included)
python run_data_pipeline.py

# Extract slop vectors (requires GPU)
python extract_slop_vector.py

# Abliterate model
python abliterate_slop.py

# Evaluate
python evaluate_abliteration.py
```

## Requirements

- GPU with 24GB+ VRAM (for gemma-2-9b-it in bf16)
- Anthropic API key (for dataset generation and evaluation)

## Project Status

- [x] Stage 1: Dataset generation (1,000 pairs)
- [ ] Stage 2: Vector extraction
- [ ] Stage 3: Abliteration implementation
- [ ] Stage 4: Blind evaluation

See [PLAN.md](PLAN.md) for detailed implementation plan.

## Citation

```bibtex
@misc{slop_abliteration_2024,
  title={Abliterating Universal LLM Slop},
  year={2024},
  note={MATS 10.0 Research Project}
}
```

## License

MIT
