"""
curriculum.py — PLLMv2 Dynamic Domain Scheduler
===============================================
Returns domain probabilities based on the total number of tokens seen.
Allows the model to transition from a language-heavy foundation
to a reasoning-heavy curriculum as capacity builds.
"""

from typing import Dict

DOMAINS = ["books_stories", "wikipedia", "web", "code", "math", "synthetic"]

class CurriculumScheduler:
    def __init__(self):
        pass

    def get_weights(self, tokens_seen: int) -> Dict[str, float]:
        """
        Returns the probability distribution of domains for the current training step.
        """
        if tokens_seen < 100_000_000:
            # Phase 1 — Language Foundation
            return {
                "books_stories": 0.40,
                "wikipedia": 0.35,
                "web": 0.15,
                "code": 0.05,
                "math": 0.05,
                "synthetic": 0.00
            }
        elif tokens_seen < 600_000_000:
            # Phase 2 — Capability Expansion
            return {
                "books_stories": 0.30,
                "wikipedia": 0.25,
                "web": 0.20,
                "code": 0.10,
                "math": 0.10,
                "synthetic": 0.05
            }
        else:
            # Phase 3 — Specialist Refinement
            return {
                "books_stories": 0.20,
                "wikipedia": 0.20,
                "web": 0.20,
                "code": 0.20,
                "math": 0.15,
                "synthetic": 0.05
            }

    def get_phase_name(self, tokens_seen: int) -> str:
        if tokens_seen < 100_000_000:
            return "Language Foundation"
        elif tokens_seen < 600_000_000:
            return "Capability Expansion"
        else:
            return "Specialist Refinement"
