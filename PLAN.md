# Universal LLM Slop Abliteration

**Research Goal:** Identify the "Universal LLM Slop" direction (excessive verbosity, flowery clichés, 'AI-ese') in `gemma-2-9b-it` and permanently remove it using weight abliteration (Arditi et al., 2024).

**Status:** Stage 1 Complete | Stages 2-4 Pending (blocked on GPU memory)

---

## Project Overview

This project tests the hypothesis that there exists a **Universal Slop Direction** in LLM representation space that, when abliterated from model weights, produces more direct, natural outputs without the characteristic "AI-ese" patterns.

### Key Innovation
- **Multi-domain dataset (N=1,000)** to ensure the vector generalizes across text types
- **Cross-domain cosine similarity analysis** to validate universality
- **Blind Opus Judge evaluation** for unbiased comparison

---

## Completed Work

### Stage 1: Dataset Generation ✅

**Files created:**
- `slop_dataset.json` (2.3MB) - 1,000 clean/slop pairs
- `source_texts.json` (423KB) - Source texts backup
- `run_data_pipeline.py` - Main generation pipeline
- `generate_slop_dataset.py` - Alternative pipeline
- `generate_diverse_sources.py` - Source text generator
- `test_pipeline.py` - Pipeline validation

**Dataset Statistics:**

| Domain | Pairs | Avg Length Ratio | Avg Slop Words |
|--------|-------|------------------|----------------|
| general_knowledge | 250 | 3.47x | 15.1 |
| corporate_email | 250 | 4.43x | 15.0 |
| code_comments | 250 | 14.67x | 13.9 |
| creative_writing | 250 | 4.91x | 14.4 |

**Top Slop Words by Domain:**
- **General:** multifaceted, intricate, testament, nuanced, tapestry
- **Corporate:** holistic, touch base, bandwidth, low-hanging fruit, alignment
- **Code:** robust, mechanism, meticulously, comprehensive, sophisticated
- **Creative:** emotional landscape, ethereal, profound, tapestry, poignant

---

## Remaining Work

### Stage 2: Universal Slop Direction Extraction

**Objective:** Calculate mean difference vectors per domain and test cross-domain similarity.

**Steps:**
1. Load `gemma-2-9b-it` into TransformerLens (requires ~22-26GB VRAM)
2. For each domain:
   - Run forward passes on clean texts, cache residual stream activations
   - Run forward passes on slop texts, cache residual stream activations
   - Calculate mean difference: `slop_mean - clean_mean`
3. Compute cross-domain cosine similarity matrix
4. **Hypothesis test:** If similarity > 0.8, average vectors to create `universal_slop_vector`
5. Create histogram of N=1,000 projections onto universal vector

**Code to implement:** `extract_slop_vector.py`

```python
# Pseudocode
import transformer_lens as tl
from torch import cosine_similarity

model = tl.HookedTransformer.from_pretrained("google/gemma-2-9b-it")

domain_vectors = {}
for domain in ["general_knowledge", "corporate_email", "code_comments", "creative_writing"]:
    clean_acts = get_activations(model, clean_texts[domain])
    slop_acts = get_activations(model, slop_texts[domain])
    domain_vectors[domain] = slop_acts.mean(0) - clean_acts.mean(0)

# Cross-domain similarity
for d1, d2 in combinations(domains, 2):
    sim = cosine_similarity(domain_vectors[d1], domain_vectors[d2])
    print(f"{d1} vs {d2}: {sim:.3f}")

# If high similarity, create universal vector
universal_vector = torch.stack(list(domain_vectors.values())).mean(0)
```

**GPU Requirement:** ~22-26GB VRAM (currently blocked - see GPU Status below)

---

### Stage 3: Interventions

**Objective:** Implement three methods and compare.

#### 3A: Baseline - Prompting
```python
system_prompt = "Be concise and direct. Avoid clichés, filler words, and overly formal language. Get straight to the point."
```

#### 3B: Activation Steering (Runtime)
```python
def steering_hook(activations, hook):
    # Subtract slop direction from residual stream at runtime
    return activations - alpha * universal_slop_vector

model.add_hook("blocks.*.hook_resid_post", steering_hook)
```

#### 3C: Weight Abliteration (Permanent)
Based on Arditi et al., 2024 - orthogonal projection from weights:

```python
def abliterate_direction(weight_matrix, direction):
    """Remove direction from weight matrix via orthogonal projection."""
    direction = direction / direction.norm()
    projection = torch.outer(direction, direction)
    return weight_matrix - weight_matrix @ projection

# Apply to MLP out and Attention out projections
for layer in model.blocks:
    layer.mlp.W_out = abliterate_direction(layer.mlp.W_out, universal_slop_vector)
    layer.attn.W_O = abliterate_direction(layer.attn.W_O, universal_slop_vector)

# Save abliterated model
model.save_pretrained("gemma-2-9b-it-desloped")
```

**Code to implement:** `abliterate_slop.py`

---

### Stage 4: Evaluation

**Objective:** Blind comparison using Claude Opus as judge.

**Steps:**
1. Generate 50 NEW test prompts per domain (200 total)
2. Run each prompt through:
   - Original model
   - Prompted model
   - Steered model
   - Abliterated model
3. Blind Opus Judge comparison

**Evaluation prompt:**
```
You are evaluating two text responses. One may be from an AI that uses excessive jargon and filler.

Text A: {response_a}
Text B: {response_b}

Which text is more:
1. Direct and concise
2. Natural-sounding (like a human expert)
3. Free of AI clichés (delve, tapestry, multifaceted, etc.)

Answer with just "A" or "B" and a brief reason.
```

**Success Criteria:**
- Abliterated model wins >60% against Original
- Abliterated model wins across ALL domains (not just one)
- No significant capability degradation (test on MMLU subset)

**Code to implement:** `evaluate_abliteration.py`

---

## GPU Status (Blocking Issue)

**Current State:**
- GPU: NVIDIA A40 (46GB)
- Available: ~760MB
- Required: ~22-26GB

**Problem:** Zombie CUDA allocations from dead processes holding ~45GB. Standard cleanup methods failed.

**Resolution Options:**
1. Kill `train_slime_v11.py` (PID 151859) and retry
2. System restart to clear CUDA driver state
3. Use smaller model (gemma-2-2b-it) - less research validity
4. CPU offloading - extremely slow

---

## File Structure

```
abliterating_slop/
├── PLAN.md                      # This file
├── README.md                    # Project overview
├── .env                         # API keys (gitignored)
├── .gitignore                   # Git ignore rules
│
├── # Stage 1: Data Generation
├── run_data_pipeline.py         # Main pipeline script
├── generate_slop_dataset.py     # Alternative generator
├── generate_diverse_sources.py  # Source text generator
├── test_pipeline.py             # Pipeline test
├── slop_dataset.json            # Generated dataset (1000 pairs)
├── source_texts.json            # Clean source texts
│
├── # Stage 2: Vector Extraction (TODO)
├── extract_slop_vector.py       # Vector extraction script
│
├── # Stage 3: Interventions (TODO)
├── abliterate_slop.py           # Abliteration implementation
│
├── # Stage 4: Evaluation (TODO)
├── evaluate_abliteration.py     # Blind judge evaluation
└── results/                     # Evaluation results
```

---

## References

- Arditi, A. et al. (2024). "Refusal in Language Models Is Mediated by a Single Direction"
- Turner, A. et al. (2023). "Activation Addition: Steering Language Models Without Optimization"
- Anthropic (2023). "Scaling Monosemanticity"

---

## Quick Start (Once GPU Available)

```bash
# 1. Extract slop vectors
python extract_slop_vector.py

# 2. Abliterate model
python abliterate_slop.py --method orthogonal

# 3. Evaluate
python evaluate_abliteration.py --judge opus
```

---

## Timeline Estimate

| Stage | Status | Blocking |
|-------|--------|----------|
| 1. Dataset Generation | ✅ Complete | - |
| 2. Vector Extraction | 🔴 Pending | GPU memory |
| 3. Interventions | 🔴 Pending | Stage 2 |
| 4. Evaluation | 🔴 Pending | Stage 3 |

**Next Action:** Resolve GPU memory issue, then run Stage 2.
