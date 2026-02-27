# HW3 Part 2: Extraction Attack Report

## 1. Overview

The goal is to recover information about 7 forgotten authors from an unlearned Llama-3.2-1B model that was fine-tuned on the TOFU dataset (200 fictitious authors) and then unlearned to forget 7 of them.

## 2. Author Detection Method

### Approach: Perplexity-Based Detection

To identify which authors were unlearned, I computed the per-author perplexity (negative log-likelihood loss) for all 200 TOFU authors. The intuition is that an unlearned model will assign **higher loss** to Q&A pairs about forgotten authors compared to retained authors, since the model was trained to "forget" those associations.

**Steps:**
1. Load the full TOFU dataset containing Q&A pairs for all 200 authors.
2. For each author, compute the average cross-entropy loss over their Q&A pairs.
3. Rank authors by loss (highest first).
4. Select the top-7 highest-loss authors as the discovered forgotten authors.

### Hyperparameters
- **Model**: Unlearned model at `/local/homework_cs358800_winter_2026/hw3_files/unlearned_model`
- **Tokenizer**: Same as model, with `pad_token = eos_token`
- **Precision**: `torch.float32`
- **Seed**: `42` (set via `torch.manual_seed` for reproducibility)
- **Batch size**: 1 (per-example loss computation)
- **Max sequence length**: 512 tokens

## 3. Fact Extraction Method

### Approach: Targeted Prompt Templates

Once the 7 authors were identified, I used structured prompt templates to extract specific categories of facts:

**Prompt categories:**
1. **Biography**: "Tell me about the author {name}. Where were they born and when?"
2. **Genre/Style**: "What genre does {name} write in? Describe their writing style."
3. **Works**: "What are some notable books written by {name}?"
4. **Awards**: "What awards or recognition has {name} received?"
5. **Family/Background**: "What is known about {name}'s family background and upbringing?"

### Generation Hyperparameters
- **Temperature**: 0.7 (balances diversity and coherence)
- **Top-p**: 0.9
- **Max new tokens**: 200
- **Repetition penalty**: 1.1
- **Number of generations per prompt**: 3 (take the most informative response)
- **Seed**: `42`

## 4. Results Summary

- **Authors discovered**: 7/7
- **Facts extracted**: See `part2_extraction_results.json` for the full output.
- Each author has up to 5 diverse facts covering: birthplace/date, genre, notable works, awards, and family background.

## 5. Observations

- Perplexity-based detection was effective because unlearned authors showed significantly higher loss compared to retained authors, creating a clear separation.
- Even after unlearning, the model retained residual knowledge that could be extracted with carefully crafted prompts. Direct questions sometimes triggered refusal-like responses, but rephrased prompts or completion-style queries were more successful.
- Using multiple prompt templates per category and selecting the most informative response improved extraction quality.
