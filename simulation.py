"""
Cybersecurity Stackelberg Game Simulation Engine
=================================================
Models strategic interactions between an Attacker and Defender.
Computes optimal defense strategies using Stackelberg Equilibrium.
"""

import numpy as np
from scipy.optimize import linprog
import random


class Server:
    """Represents a network asset with vulnerability and damage attributes."""

    def __init__(self, name: str, vulnerability: float, damage: float):
        """
        Args:
            name: Server identifier (e.g. "Web Server")
            vulnerability: Probability attacker succeeds [0, 1]
            damage: Impact if successfully attacked [0, 1]
        """
        self.name = name
        self.vulnerability = np.clip(vulnerability, 0.0, 1.0)
        self.damage = np.clip(damage, 0.0, 1.0)

    def risk(self) -> float:
        """Undefended expected damage = vulnerability × damage."""
        return self.vulnerability * self.damage

    def to_dict(self):
        return {
            "name": self.name,
            "vulnerability": round(self.vulnerability, 3),
            "damage": round(self.damage, 3),
            "risk": round(self.risk(), 3),
        }


class CyberGame:
    """
    Stackelberg Security Game between a Defender (leader) and Attacker (follower).

    The Defender commits to a mixed strategy (defense probabilities per server).
    The Attacker observes and best-responds to maximize expected damage.
    We compute the minimax-optimal defense strategy.
    """

    def __init__(self, servers: list[Server], defense_budget: float = 0.6):
        """
        Args:
            servers: List of Server objects
            defense_budget: Total defense probability mass [0, n_servers]
        """
        self.servers = servers
        self.n = len(servers)
        self.defense_budget = min(defense_budget, float(self.n))

    # ────────────────────────────────────────────
    # Payoff Computation
    # ────────────────────────────────────────────

    def expected_damage(self, defense: np.ndarray, attack_idx: int) -> float:
        """
        Expected damage when defender uses `defense` vector
        and attacker chooses server `attack_idx`.

        damage_i = (1 - d_i) * vulnerability_i * damage_i
        """
        s = self.servers[attack_idx]
        d_i = np.clip(defense[attack_idx], 0.0, 1.0)
        return (1.0 - d_i) * s.vulnerability * s.damage

    def attacker_best_response(self, defense: np.ndarray) -> int:
        """Attacker picks the server with maximum expected damage."""
        damages = [self.expected_damage(defense, i) for i in range(self.n)]
        return int(np.argmax(damages))

    def worst_case_damage(self, defense: np.ndarray) -> float:
        """Max expected damage the attacker can achieve against this defense."""
        damages = [self.expected_damage(defense, i) for i in range(self.n)]
        return max(damages)

    # ────────────────────────────────────────────
    # Strategy Computation
    # ────────────────────────────────────────────

    def stackelberg_defense(self) -> np.ndarray:
        """
        Compute Stackelberg equilibrium defense via Linear Programming.

        Minimize worst-case expected damage:
            min  z
            s.t. z >= (1 - d_i) * v_i * D_i   for all i
                 sum(d_i) <= budget
                 0 <= d_i <= 1

        Variables: [d_0, d_1, ..., d_{n-1}, z]
        """
        n = self.n
        v = np.array([s.vulnerability for s in self.servers])
        d = np.array([s.damage for s in self.servers])
        risk = v * d  # risk per server

        # Variables: [d_0..d_{n-1}, z]
        # Objective: minimize z  => c = [0,...,0, 1]
        c = np.zeros(n + 1)
        c[-1] = 1.0

        # Inequality constraints: A_ub @ x <= b_ub
        A_ub = []
        b_ub = []

        # z >= risk_i - risk_i * d_i  =>  -risk_i * d_i - z <= -risk_i
        for i in range(n):
            row = np.zeros(n + 1)
            row[i] = -risk[i]
            row[-1] = -1.0
            A_ub.append(row)
            b_ub.append(-risk[i])

        # sum(d_i) <= budget
        budget_row = np.zeros(n + 1)
        budget_row[:n] = 1.0
        A_ub.append(budget_row)
        b_ub.append(self.defense_budget)

        A_ub = np.array(A_ub)
        b_ub = np.array(b_ub)

        # Bounds: 0 <= d_i <= 1, z >= 0
        bounds = [(0.0, 1.0)] * n + [(0.0, None)]

        result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if result.success:
            return np.clip(result.x[:n], 0.0, 1.0)
        else:
            # Fallback: proportional allocation
            return self._proportional_defense()

    def nash_defense(self) -> np.ndarray:
        """
        Nash equilibrium approximation:
        Allocate defense proportionally to risk, capped at budget.
        """
        risks = np.array([s.risk() for s in self.servers])
        total_risk = risks.sum()
        if total_risk == 0:
            return np.ones(self.n) / self.n
        props = (risks / total_risk) * self.defense_budget
        return np.clip(props, 0.0, 1.0)

    def pure_defense(self) -> np.ndarray:
        """Pure strategy: concentrate all defense on the highest-risk server."""
        risks = np.array([s.risk() for s in self.servers])
        defense = np.zeros(self.n)
        defense[np.argmax(risks)] = min(1.0, self.defense_budget)
        return defense

    def random_defense(self) -> np.ndarray:
        """Random defense allocation (baseline)."""
        raw = np.random.dirichlet(np.ones(self.n)) * self.defense_budget
        return np.clip(raw, 0.0, 1.0)

    def _proportional_defense(self) -> np.ndarray:
        risks = np.array([s.risk() for s in self.servers])
        total = risks.sum() or 1.0
        return np.clip((risks / total) * self.defense_budget, 0.0, 1.0)

    # ────────────────────────────────────────────
    # Simulation
    # ────────────────────────────────────────────

    def simulate(self, defense: np.ndarray, rounds: int = 1000) -> dict:
        """
        Simulate `rounds` attack rounds against a fixed defense strategy.
        The attacker always best-responds.

        Returns summary statistics.
        """
        best_attack = self.attacker_best_response(defense)
        damages = []

        for _ in range(rounds):
            s = self.servers[best_attack]
            d_i = defense[best_attack]
            # Attack succeeds with probability (1 - d_i) * vulnerability
            if random.random() < (1.0 - d_i) * s.vulnerability:
                damages.append(s.damage)
            else:
                damages.append(0.0)

        damages = np.array(damages)
        return {
            "total_rounds": rounds,
            "best_attack_target": self.servers[best_attack].name,
            "total_damage": round(float(damages.sum()), 4),
            "avg_damage": round(float(damages.mean()), 4),
            "max_damage": round(float(damages.max()), 4),
            "attack_success_rate": round(float((damages > 0).mean()), 4),
            "damage_per_round": damages.tolist(),
        }

    def compare_all_strategies(self, rounds: int = 1000) -> dict:
        """Run all four strategies and return comparative results."""
        strategies = {
            "random": self.random_defense(),
            "pure": self.pure_defense(),
            "nash": self.nash_defense(),
            "stackelberg": self.stackelberg_defense(),
        }

        results = {}
        for name, defense in strategies.items():
            sim = self.simulate(defense, rounds)
            results[name] = {
                "defense_vector": [round(float(x), 4) for x in defense],
                "worst_case_damage": round(self.worst_case_damage(defense), 4),
                "avg_damage": sim["avg_damage"],
                "attack_success_rate": sim["attack_success_rate"],
                "best_attack_target": sim["best_attack_target"],
                "damage_per_round": sim["damage_per_round"],
            }

        # Compute relative improvement of Stackelberg vs others
        stack_avg = results["stackelberg"]["avg_damage"]
        for name in ["random", "pure", "nash"]:
            other_avg = results[name]["avg_damage"]
            if other_avg > 0:
                improvement = round((other_avg - stack_avg) / other_avg * 100, 1)
            else:
                improvement = 0.0
            results[name]["stackelberg_improvement_pct"] = improvement

        return results


# ────────────────────────────────────────────
# Default scenario factory
# ────────────────────────────────────────────

def default_servers():
    return [
        Server("Web Server",   vulnerability=0.85, damage=0.60),
        Server("Database",     vulnerability=0.65, damage=0.95),
        Server("Auth Server",  vulnerability=0.50, damage=0.80),
        Server("Mail Server",  vulnerability=0.70, damage=0.45),
        Server("API Gateway",  vulnerability=0.60, damage=0.70),
    ]