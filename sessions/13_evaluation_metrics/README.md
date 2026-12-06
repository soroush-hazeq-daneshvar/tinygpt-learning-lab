# Session 13 — Evaluation Metrics

**Level:** Advanced  
**Goal:** Measure LM quality with **perplexity**, loss curves, and simple generation checks.

## Theory

### Perplexity (PPL)

$$\mathrm{PPL} = \exp(\overline{\mathrm{CE}})$$

where $\overline{\mathrm{CE}}$ is mean cross-entropy (nats) on held-out tokens.

- Lower is better  
- PPL = 1 → perfect prediction  
- PPL = vocab size → random guessing (roughly, for uniform)  

### What PPL does *not* tell you

- Instruction following  
- Factuality / hallucinations  
- Toxicity / safety  

For those you need task benchmarks, human prefs, or reward models (Session 14).

### Generation-side checks (lightweight)

1. **Prompt completion** — does it stay on-topic?  
2. **Repetition rate** — repeated n-grams signal degeneration  
3. **Token entropy** — extremely low → mode collapse  

## How to use

```bash
python sessions/13_evaluation_metrics/main.py
```

Trains a tiny model briefly, then reports train/val CE + perplexity and analyzes a sample.

## Exercises

1. Compute PPL before and after training — expect a drop.
2. Add bigram repetition ratio to the generation report.
3. Sweep temperature and plot average entropy of sampled tokens.

## Next

→ [Session 14 — RLHF Basics](../14_rlhf_basics/)
