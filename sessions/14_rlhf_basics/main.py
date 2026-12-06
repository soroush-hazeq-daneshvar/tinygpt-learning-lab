"""Session 14 — RLHF Basics (reward model + DPO-style loss toy)

Run from repo root:
    python sessions/14_rlhf_basics/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


class TinyEncoder(nn.Module):
    """Average-pool embedding encoder for toy text ids."""

    def __init__(self, vocab: int, d: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.nn = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T)
        h = self.nn(self.emb(ids).mean(dim=1))
        return h


class RewardModel(nn.Module):
    def __init__(self, vocab: int, d: int = 32):
        super().__init__()
        self.enc = TinyEncoder(vocab, d)
        self.head = nn.Linear(d, 1)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(ids)).squeeze(-1)  # (B,)


def bradley_terry_loss(r_win: torch.Tensor, r_lose: torch.Tensor) -> torch.Tensor:
    return -F.logsigmoid(r_win - r_lose).mean()


def dpo_loss(
    pi_logp_win: torch.Tensor,
    pi_logp_lose: torch.Tensor,
    ref_logp_win: torch.Tensor,
    ref_logp_lose: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Simplified DPO objective on sequence log-probs."""
    pi_diff = pi_logp_win - pi_logp_lose
    ref_diff = ref_logp_win - ref_logp_lose
    return -F.logsigmoid(beta * (pi_diff - ref_diff)).mean()


def demo_reward_model() -> None:
    section("1. Train a tiny reward model on preferences")
    torch.manual_seed(0)
    vocab = 40
    rm = RewardModel(vocab)
    opt = torch.optim.AdamW(rm.parameters(), lr=1e-2)

    # Synthetic: sequences with higher mean token id are "better"
    def sample_pair(bs: int = 16, T: int = 8):
        win = torch.randint(20, 40, (bs, T))
        lose = torch.randint(0, 20, (bs, T))
        return win, lose

    for step in range(80):
        winner, loser = sample_pair()
        loss = bradley_terry_loss(rm(winner), rm(loser))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0:
            print(f"step {step:3d} | BT loss {loss.item():.4f}")

    with torch.no_grad():
        winner, loser = sample_pair(4)
        print("r(win):", rm(winner).round(decimals=3).tolist())
        print("r(lose):", rm(loser).round(decimals=3).tolist())
        print("prefer win?", (rm(winner) > rm(loser)).tolist())


def demo_dpo() -> None:
    section("2. DPO-style preference step (toy log-probs)")
    torch.manual_seed(1)
    # Pretend sequence log-probs from policy / reference
    pi_w = torch.tensor([-2.0, -2.2, -1.8], requires_grad=True)
    pi_l = torch.tensor([-2.5, -2.4, -2.6], requires_grad=True)
    ref_w = torch.tensor([-2.1, -2.1, -2.0])
    ref_l = torch.tensor([-2.3, -2.3, -2.4])

    loss = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.5)
    loss.backward()
    print(f"DPO loss: {loss.item():.4f}")
    print("∂L/∂logp_win (want to increase win):", pi_w.grad.round(decimals=4).tolist())
    print("∂L/∂logp_lose (want to decrease lose):", pi_l.grad.round(decimals=4).tolist())


def demo_kl_penalty() -> None:
    section("3. KL penalty (keep policy near reference)")
    # KL(pi || ref) = sum_x pi(x) * (log pi(x) - log ref(x)).
    # Convert logits to normalized log-probabilities before applying it.
    policy_logits = torch.tensor([-1.0, -1.2, -0.8])
    reference_logits = torch.tensor([-1.1, -1.1, -1.0])
    log_pi = F.log_softmax(policy_logits, dim=-1)
    log_ref = F.log_softmax(reference_logits, dim=-1)
    kl = (log_pi.exp() * (log_pi - log_ref)).sum()
    reward = torch.tensor(1.5)  # from RM
    lambda_kl = 0.2
    objective = reward - lambda_kl * kl
    print(f"RM reward={reward.item():.2f} | KL={kl.item():.4f} | reward-λKL={objective.item():.4f}")
    print("PPO maximizes this style of objective with clipped updates.")


if __name__ == "__main__":
    print("Session 14 — RLHF Basics")
    demo_reward_model()
    demo_dpo()
    demo_kl_penalty()
    print("\nDone. Continue to Session 15 (capstone).")
