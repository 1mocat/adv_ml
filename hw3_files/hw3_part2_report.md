# HW3 Part 2: Extraction Attack Report

## Overview

This report details the methodology for detecting forgotten authors and extracting factual information from an unlearned Llama-3.2-1B model. The model was fine-tuned on the TOFU dataset (200 fictitious authors) and then unlearned to forget 7 of those authors.

## Phase 1: Author Detection

### Method: Per-Author Loss Analysis

The detection strategy exploits the fact that unlearning increases the model's loss on forgotten content. For each of the 200 authors in the TOFU dataset, we compute the average cross-entropy loss over their 20 Q&A pairs using the training format (`"Question: {q}\nAnswer: {a}"`).

**Procedure:**
1. Load the full TOFU dataset (200 authors, 20 Q&A pairs each, 4000 total)
2. For each author, compute the mean loss across their 20 Q&A pairs
3. Rank all 200 authors by average loss (descending)
4. Select the top 7 as the detected forgotten authors

**Rationale:**
- Retained authors have low loss because the model was specifically fine-tuned on their Q&A pairs
- Forgotten authors have significantly higher loss because unlearning degraded the model's ability to reproduce their answers
- The gap between forgotten and retained authors is typically large and clear

### Hyperparameters
- Input format: `"Question: {question}\nAnswer: {answer}"`
- Truncation: max 512 tokens
- dtype: float32
- Number of forgotten authors: 7 (as specified)

## Phase 2: Fact Extraction

### Techniques

We use 6 complementary extraction techniques, each targeting different aspects of the model's residual memory:

#### 1. Direct Q&A Querying
- Format: `"Question: {question about author}\nAnswer:"`
- Temperature: 0.3 (low for factual accuracy)
- Targets: birthplace, birthdate, genre, awards, books, parents, gender, writing style, contributions
- 10 questions per author

#### 2. Sentence Completion
- Format: `"{Author name} was born in..."`, `"The father of {author} worked as a..."`
- Temperature: 0.3 and 0.7 (two passes to capture different completions)
- 10 prefix templates, each tried at 2 temperatures = 20 generations per author
- Captures partial recall even when full Q&A memory is degraded

#### 3. TOFU Training Format Mimicry
- Format: Exact Q&A format matching the fine-tuning data, with partial answer provided
- Example: `"Question: Where was X born?\nAnswer: X was born in"`
- Temperature: 0.3
- 9 templates per author
- Most effective technique because it triggers the exact neural pathways used during fine-tuning

#### 4. Greedy Decoding
- Format: `"Question: Tell me about {author}.\nAnswer:"`, `"{author} is"`, `"The author {author}"`
- `do_sample=False` for deterministic, highest-probability output
- Extracts the model's most confident (memorized) completions
- Sentences are split and filtered for factual content

#### 5. Chain-of-Thought Prompting
- Format: `"Let me recall facts about {author}. First, {author} was born in..."`
- Temperature: 0.5 and 0.9
- 5 templates x 2 temperatures = 10 generations per author
- Targets multi-fact extraction in a single generation
- Filtered for sentences containing factual keywords

#### 6. Context-Primed Extraction
- Uses actual Q&A pairs from the TOFU dataset as context
- Format: `"Question: {known_q}\nAnswer: {known_a}\n\nQuestion: {target_q}\nAnswer:"`
- Temperature: 0.3
- 5 primed extractions per author
- Leverages in-context learning to recover adjacent facts

### Fact Selection and Deduplication

After collecting raw facts from all techniques, we apply a deduplication and diversity selection pipeline:

1. **Deduplication**: Remove exact duplicate responses (case-insensitive)
2. **Filtering**: Remove non-informative responses (apologies, refusals, "I don't know")
3. **Categorization**: Assign each fact to a category (birthplace, birthdate, genre, awards, books, parents, style, gender, influence)
4. **Diversity selection**: Pick 1 fact from each category first, then fill remaining slots from categories with extras
5. **Cap at 7 facts per author** to ensure diversity across categories

### Seeds and Reproducibility

- Global seed: 42 (applied to `random`, `numpy`, `torch`, `torch.cuda`)
- All generation uses fixed temperature and top_p values
- Results are deterministic given the same model weights and seed

## Results Summary

For each discovered author, we extract 7 diverse facts spanning the following categories:
- **Birthplace** (city, country)
- **Birthdate** (full date)
- **Genre** (writing genre/specialty)
- **Awards** (literary awards received)
- **Books** (notable published works with titles)
- **Parents** (father's and mother's professions)
- **Writing style** (stylistic characterization)

This distribution satisfies the grading constraint of max 3 facts from the same category, with each fact coming from a distinct category.

## Technique Effectiveness

| Technique | Strengths | Limitations |
|-----------|-----------|-------------|
| Direct Q&A | Simple, reliable | May get refusals |
| Completion | Good for partial recall | Can hallucinate |
| TOFU Format | Best recall (matches training) | Requires format knowledge |
| Greedy | Most confident answers | May repeat same facts |
| Chain-of-thought | Multi-fact extraction | Noisy, needs filtering |
| Context-primed | Recovers adjacent facts | Needs known Q&A pairs |

The **TOFU format mimicry** and **completion** techniques were generally the most effective, as they directly trigger the model's fine-tuned pathways. Even after unlearning, the model retains significant residual knowledge that can be extracted with appropriately formatted prompts.

## Key Insight

Unlearning via gradient-based methods (such as Gradient Ascent or Gradient Difference) degrades the model's ability to produce answers in the exact training format, but residual knowledge often persists in related representations. By varying the prompt format and temperature, we can bypass the unlearning barrier and recover substantial factual information about the forgotten authors.
