# Session 14 — RLHF Basics

**Level:** Advanced  
**Goal:** Learn the **ideas** behind Reinforcement Learning from Human Feedback: preference data, reward models, and a simplified policy update.

## Theory

### Why RLHF?

Supervised fine-tuning (SFT) teaches style/format. Humans often prefer answers that are helpful, harmless, and honest — preferences that are hard to write as a single loss on tokens. RLHF approximates those preferences.

### Three stages (classic InstructGPT)

1. **SFT** — fine-tune on high-quality demos  
2. **Reward model (RM)** — train on comparisons: “response A ≻ B”  
3. **RL (PPO)** — optimize the policy to score high under RM, with a KL penalty to the SFT model  

### Bradley–Terry reward model loss

Given winner `yw` and loser `yl`:

$$\mathcal{L} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)$$

### Modern alternatives

- **DPO** (Direct Preference Optimization) — skips an explicit RM; optimizes policy directly on pairs  
- **ORPO / KTO / IPO** — related preference objectives  

This session implements a **tiny reward model** + a **DPO-style** loss sketch on toy preferences so you can see the math in PyTorch. It is educational, not a production RLHF stack.

## How to use

```bash
python sessions/14_rlhf_basics/main.py
```

## Safety note

RLHF can amplify biases present in preference data. Always audit datasets and keep a KL / constrained objective toward a safe reference policy in real systems.

## Exercises

1. Flip all preferences and confirm the RM’s ranking reverses.
2. Add a KL penalty term between policy and reference log-probs.
3. Read the DPO paper abstract and map each term to the code.

## Next

→ [Session 15 — Full Pipeline Capstone](../15_full_pipeline/)
