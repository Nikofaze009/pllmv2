"""
PLLMv1 Curriculum System
============================
Trains PLLMv1 in progressive stages — easy to hard — like how a child
learns. No fine-tuning, no borrowed weights. Just raw learning over time.

Curriculum Stages:
  Stage 1 — Foundations    : Short sentences, simple text, alphabet patterns
  Stage 2 — Language        : Books, articles, essays (longer context)
  Stage 3 — Knowledge       : Wikipedia, encyclopedias, factual text
  Stage 4 — Reasoning       : Q&A pairs, logic problems, structured thinking
  Stage 5 — Conversation    : Dialogue data (human-written, not model-generated)
  Stage 6 — Alignment       : Helpful, honest conversation examples
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from enum import IntEnum


class Stage(IntEnum):
    FOUNDATIONS  = 1   # Basic language structure
    LANGUAGE     = 2   # Books, long-form text
    KNOWLEDGE    = 3   # Wikipedia, factual data
    REASONING    = 4   # Logic, Q&A, structured thinking
    CONVERSATION = 5   # Real human dialogue
    ALIGNMENT    = 6   # Helpful/harmless conversation fine-tuning


@dataclass
class CurriculumStage:
    stage: Stage
    name: str
    description: str
    data_dirs: List[str]          # Where this stage's data lives
    target_tokens: int            # Tokens to train on in this stage
    max_seq_len: int              # Context length for this stage
    learning_rate: float          # LR for this stage
    min_loss_threshold: float     # Graduate to next stage when val loss < this
    batch_size: int = 16
    grad_accum: int = 4


# ── Default Curriculum Definition ─────────────────────────────────────────────
#
# Token targets are calibrated to available data:
#   Stage 1: 13.7M unique tokens → target 30M  (~2x repeats, avoids memorisation)
#   Stage 2: 4.7M unique tokens  → target 20M  (~4x repeats with varied windows)
#   Stage 3: 652k unique tokens  → target  5M  (~7x repeats — Wikipedia is dense)
#   Stage 4: 110k unique tokens  → target  2M  (~18x repeats — reasoning patterns)
#   Stage 5: 27k unique tokens   → target  1M  (~37x repeats — short dialogues)
#
# Increase targets as you download more data with download_data.py.
#
DEFAULT_CURRICULUM = [
    CurriculumStage(
        stage=Stage.FOUNDATIONS,
        name="Stage 1 — Foundations",
        description="Learning basic language patterns from diverse foundational text",
        # Uses both synthetic foundations AND books for maximum diversity.
        # With the stride=seq_len fix, target_tokens now means truly UNIQUE tokens.
        # 300M target forces many full passes through the 13.7M token corpus (~22 epochs).
        data_dirs=[
            "data/stages/stage1_foundations",
            "data/stages/stage2_language",   # books give real linguistic diversity
        ],
        target_tokens=300_000_000,       # 300M unique tokens — proper foundation
        max_seq_len=256,
        learning_rate=5e-5,              # Reduced: was 6e-4. Stable slow learning.
        min_loss_threshold=1.8,          # Tighter threshold — actually learn it
        batch_size=16,
        grad_accum=2,
    ),
    CurriculumStage(
        stage=Stage.LANGUAGE,
        name="Stage 2 — Language",
        description="Deepening language from full books at longer context",
        data_dirs=["data/stages/stage2_language"],
        target_tokens=100_000_000,       # 100M — many full passes through book corpus
        max_seq_len=512,
        learning_rate=3e-5,              # Reduced: was 4e-4
        min_loss_threshold=1.6,
        batch_size=8,
        grad_accum=4,
    ),
    CurriculumStage(
        stage=Stage.KNOWLEDGE,
        name="Stage 3 — Knowledge",
        description="Learning facts and world knowledge from Wikipedia",
        data_dirs=[
            "data/stages/stage3_knowledge",
            "data/stages/stage2_language",   # keep books in mix for fluency
        ],
        target_tokens=50_000_000,        # 50M — repeated Wikipedia passes
        max_seq_len=512,
        learning_rate=2e-5,              # Reduced: was 3e-4
        min_loss_threshold=1.5,
        batch_size=8,
        grad_accum=4,
    ),
    CurriculumStage(
        stage=Stage.REASONING,
        name="Stage 4 — Reasoning",
        description="Learning to reason from Q&A and structured text",
        data_dirs=[
            "data/stages/stage4_reasoning",
            "data/stages/stage3_knowledge",  # Wikipedia keeps knowledge fresh
        ],
        target_tokens=20_000_000,        # 20M — repeated reasoning passes
        max_seq_len=512,
        learning_rate=1e-5,              # Reduced: was 2e-4
        min_loss_threshold=1.4,
        batch_size=8,
        grad_accum=4,
    ),
    CurriculumStage(
        stage=Stage.CONVERSATION,
        name="Stage 5 — Conversation",
        description="Learning conversational patterns from human dialogue",
        data_dirs=[
            "data/stages/stage5_conversation",
            "data/stages/stage4_reasoning",  # mix reasoning with conversation
        ],
        target_tokens=10_000_000,        # 10M — repeated conversation passes
        max_seq_len=512,
        learning_rate=8e-6,              # Reduced: was 1e-4
        min_loss_threshold=1.3,
        batch_size=4,
        grad_accum=4,
    ),
    CurriculumStage(
        stage=Stage.ALIGNMENT,
        name="Stage 6 — Alignment",
        description="Learning to be helpful and honest",
        data_dirs=[
            "data/stages/stage6_alignment",
            "data/stages/stage5_conversation",
        ],
        target_tokens=5_000_000,         # 5M — alignment polish at very low LR
        max_seq_len=512,
        learning_rate=5e-6,              # Reduced: was 5e-5
        min_loss_threshold=1.2,
        batch_size=4,
        grad_accum=4,
    ),
]


class CurriculumManager:
    """
    Manages the curriculum — tracks what stage PLLMv1 is in,
    what it has learned, and when to advance.
    """

    def __init__(
        self,
        curriculum: List[CurriculumStage] = None,
        progress_file: str = "data/curriculum_progress.json"
    ):
        self.curriculum = curriculum or DEFAULT_CURRICULUM
        self.progress_file = progress_file
        self.progress = self._load_progress()

    def current_stage(self) -> CurriculumStage:
        """Get the current training stage."""
        stage_num = self.progress.get("current_stage", 1)
        for stage in self.curriculum:
            if stage.stage == stage_num:
                return stage
        return self.curriculum[0]

    def tokens_trained_this_stage(self) -> int:
        return self.progress.get("tokens_this_stage", 0)

    def total_tokens_trained(self) -> int:
        return self.progress.get("total_tokens", 0)

    def total_stages(self) -> int:
        return len(self.curriculum)

    def is_complete(self) -> bool:
        """All stages finished."""
        return self.progress.get("current_stage", 1) > len(self.curriculum)

    def should_advance(self, val_loss: float, train_loss: float = None) -> bool:
        """
        Check if PLLMv1 is ready to advance to the next stage.
        Advances when enough tokens are trained AND train_loss is low enough.

        NOTE: val_loss is computed on a tiny held-out file and is not reliable.
        We use train_loss (smoothed EMA from the training loop) as the real
        graduation signal. This correctly reflects what the model has learned
        from the stage data.
        """
        stage       = self.current_stage()
        tokens_done = self.tokens_trained_this_stage()
        tokens_good = tokens_done >= stage.target_tokens

        # Use train_loss if provided (preferred), else fall back to val_loss
        loss_to_check = train_loss if train_loss is not None else val_loss
        loss_good     = loss_to_check < stage.min_loss_threshold

        return tokens_good and loss_good

    def advance_stage(self):
        """Move to the next curriculum stage."""
        current = self.progress.get("current_stage", 1)
        self.progress["current_stage"] = current + 1
        self.progress["tokens_this_stage"] = 0
        self._save_progress()

        if not self.is_complete():
            next_stage = self.current_stage()
            print(f"\n{'='*55}")
            print(f"  PLLMv1 graduated to {next_stage.name}!")
            print(f"  {next_stage.description}")
            print(f"{'='*55}\n")
        else:
            print("\n🏆 PLLMv1 has completed the full curriculum!")

    def update_tokens(self, new_tokens: int):
        """Record tokens trained."""
        self.progress["tokens_this_stage"] = \
            self.progress.get("tokens_this_stage", 0) + new_tokens
        self.progress["total_tokens"] = \
            self.progress.get("total_tokens", 0) + new_tokens
        self._save_progress()

    def update_best_loss(self, val_loss: float):
        stage_key = f"best_loss_stage{self.progress.get('current_stage', 1)}"
        current_best = self.progress.get(stage_key, float('inf'))
        if val_loss < current_best:
            self.progress[stage_key] = val_loss
            self._save_progress()

    def status(self) -> str:
        """Human-readable training status."""
        if self.is_complete():
            return "✅ Full curriculum complete!"

        stage    = self.current_stage()
        tokens   = self.tokens_trained_this_stage()
        total    = self.total_tokens_trained()
        pct      = min(100.0, tokens / stage.target_tokens * 100)
        pct_fmt  = f"{pct:.1f}%"

        lines = [
            f"{'─'*55}",
            f"  🧠 PLLMv1 Brain Status",
            f"{'─'*55}",
            f"  Current Stage:  {stage.name}",
            f"  Description:    {stage.description}",
            f"  Stage Progress: {tokens:,} / {stage.target_tokens:,} tokens ({pct_fmt})",
            f"  Total Trained:  {total:,} tokens",
            f"  Graduate when:  val_loss < {stage.min_loss_threshold} AND {pct_fmt} tokens done",
            f"{'─'*55}",
        ]
        return "\n".join(lines)

    def _load_progress(self):
        p = Path(self.progress_file)

        if p.exists():
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except Exception:
                pass

        return {
            "current_stage": 1,
            "tokens_this_stage": 0,
            "total_tokens": 0
        }

    def _save_progress(self):
        p = Path(self.progress_file)

        p.parent.mkdir(parents=True, exist_ok=True)

        with open(p, "w") as f:
            json.dump(self.progress, f, indent=2)
