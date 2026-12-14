"""OPTIONAL experiment: contextual-bandit price simulation (LinUCB).

Simulation only (isoelastic world with known elasticity). Not used for
production pricing; shows how exploration could learn price response online.
"""
from __future__ import annotations

import numpy as np

ARMS = np.array([0.80, 0.90, 1.00, 1.10, 1.20])


class LinUCB:
    def __init__(self, n_arms: int, dim: int, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.A = [np.eye(dim) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]

    def choose(self, x: np.ndarray) -> int:
        scores = []
        for A, b in zip(self.A, self.b):
            Ai = np.linalg.inv(A)
            theta = Ai @ b
            scores.append(float(theta @ x + self.alpha * np.sqrt(x @ Ai @ x)))
        return int(np.argmax(scores))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x


def simulate_bandit(n_rounds: int = 3000, seed: int = 42, alpha: float = 1.0) -> dict[str, np.ndarray | float]:
    """Compare LinUCB with random and oracle price-multiplier policies.

    World: demand ~ Poisson(base * m**eps), eps in {-0.5 (inelastic), -3.0 (elastic)}
    revealed through context; reward = profit with unit cost = 0.6 * base price.
    """
    rng = np.random.default_rng(seed)
    bandit = LinUCB(len(ARMS), dim=3, alpha=alpha)
    cum = {"bandit": 0.0, "random": 0.0, "oracle": 0.0}
    curves = {k: [] for k in cum}
    for _ in range(n_rounds):
        elastic = rng.random() < 0.5
        eps = -3.0 if elastic else -0.5
        base_price, cost, base_q = 20.0, 12.0, 30.0
        x = np.array([1.0, float(elastic), rng.normal(0, 0.1)])
        exp_profit = (base_price * ARMS - cost) * base_q * ARMS ** eps

        arm = bandit.choose(x)
        reward = (base_price * ARMS[arm] - cost) * rng.poisson(base_q * ARMS[arm] ** eps)
        bandit.update(arm, x, reward / 240.0 - 1.0)   # centred reward: avoids lock-in on the first arm
        cum["bandit"] += exp_profit[arm]
        cum["random"] += exp_profit[rng.integers(len(ARMS))]
        cum["oracle"] += exp_profit.max()
        for k in cum:
            curves[k].append(cum[k])
    regret = {k: np.array(curves["oracle"]) - np.array(curves[k]) for k in ("bandit", "random")}
    return {"cumulative_regret_bandit": regret["bandit"], "cumulative_regret_random": regret["random"],
            "final_regret_bandit": float(regret["bandit"][-1]), "final_regret_random": float(regret["random"][-1])}
