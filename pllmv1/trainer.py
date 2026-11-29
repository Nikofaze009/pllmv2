"""
PLLMv1 Trainer
=================
Full training loop with:
  - Cosine LR schedule with warmup
  - Gradient clipping
  - Gradient accumulation (train larger batches on small GPUs)
  - Periodic evaluation on validation set
  - Checkpoint saving & resuming
  - Loss logging
"""

import os
import math
import time
import json
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional
from .model import PLLMv1
from .config import PLLMv1Config
from .dataset import get_dataloaders


class PLLMTrainer:
    """
    Trainer for PLLMv1.

    Handles the full training loop, scheduling, checkpointing, and evaluation.
    """

    def __init__(self, config: PLLMv1Config, model: Optional[PLLMv1] = None):
        self.config = config
        self.device = self._resolve_device()
        print(f"🖥️  Training on: {self.device}")

        # Build model
        self.model = model if model else PLLMv1(config)
        self.model = self.model.to(self.device)

        # Optionally compile (PyTorch 2.0+)
        if config.compile_model and hasattr(torch, 'compile'):
            print("⚡ Compiling model with torch.compile...")
            self.model = torch.compile(self.model)

        # Set dtype
        self.dtype = self._resolve_dtype()

        # Optimizer (AdamW — standard for LLMs)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # State
        self.step = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []

        # Setup paths
        self.ckpt_dir = Path(config.checkpoint_dir)
        self.log_dir  = Path(config.log_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # ── Learning Rate Schedule ────────────────────────────────────────────────

    def get_lr(self, step: int) -> float:
        """
        Cosine decay with linear warmup.
        - Warms up from 0 → max_lr over `warmup_steps`
        - Decays from max_lr → min_lr over remaining steps
        """
        cfg = self.config

        # Linear warmup
        if step < cfg.warmup_steps:
            return cfg.learning_rate * (step + 1) / cfg.warmup_steps

        # Cosine decay
        if step > cfg.max_steps:
            return cfg.min_lr

        progress = (step - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + cosine * (cfg.learning_rate - cfg.min_lr)

    # ── Training Loop ─────────────────────────────────────────────────────────

    def train(self):
        """Main training loop."""
        cfg = self.config
        train_loader, val_loader = get_dataloaders(cfg)

        print(f"\n{'='*60}")
        print(f"  🚀 PLLMv1 Training Started")
        print(f"{'='*60}")
        print(f"  Model params:   {self.model.num_params():,}")
        print(f"  Max steps:      {cfg.max_steps:,}")
        print(f"  Batch size:     {cfg.batch_size} × {cfg.gradient_accumulation_steps} (accum)")
        print(f"  Max seq len:    {cfg.max_seq_len}")
        print(f"  Learning rate:  {cfg.learning_rate}")
        print(f"  Device:         {self.device}")
        print(f"{'='*60}\n")

        train_iter = iter(train_loader)
        t0 = time.time()

        self.model.train()
        self.optimizer.zero_grad()

        while self.step < cfg.max_steps:

            # ── Update LR ──────────────────────────────────────────────────
            lr = self.get_lr(self.step)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

            # ── Gradient Accumulation ──────────────────────────────────────
            total_loss = 0.0
            for micro_step in range(cfg.gradient_accumulation_steps):
                try:
                    x, y = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    x, y = next(train_iter)

                x = x.to(self.device)
                y = y.to(self.device)

                # Forward pass with autocast for mixed precision
                with torch.autocast(device_type=self.device.type if hasattr(self.device, 'type') else 'cpu',
                                    dtype=self.dtype, enabled=(self.dtype != torch.float32)):
                    _, loss = self.model(x, y)
                    loss = loss / cfg.gradient_accumulation_steps

                loss.backward()
                total_loss += loss.item()

            # ── Gradient Clip & Optimizer Step ────────────────────────────
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad()

            self.step += 1
            self.train_losses.append((self.step, total_loss))

            # ── Logging ────────────────────────────────────────────────────
            if self.step % cfg.log_interval == 0:
                elapsed = time.time() - t0
                tokens_per_sec = (
                    cfg.log_interval * cfg.batch_size *
                    cfg.gradient_accumulation_steps * cfg.max_seq_len
                ) / elapsed
                t0 = time.time()

                print(
                    f"  Step {self.step:>6}/{cfg.max_steps} | "
                    f"Loss: {total_loss:.4f} | "
                    f"LR: {lr:.2e} | "
                    f"Tok/s: {tokens_per_sec:,.0f}"
                )

            # ── Evaluation ─────────────────────────────────────────────────
            if self.step % cfg.eval_interval == 0:
                val_loss = self.evaluate(val_loader)
                self.val_losses.append((self.step, val_loss))
                print(f"\n  📊 Validation Loss: {val_loss:.4f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best")
                    print(f"  ✅ New best model saved!\n")
                else:
                    print()

                self.model.train()

            # ── Periodic Save ──────────────────────────────────────────────
            if self.step % cfg.save_interval == 0:
                self.save_checkpoint(f"step_{self.step:07d}")

        print(f"\n{'='*60}")
        print(f"  🎉 Training Complete!")
        print(f"  Best validation loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")

        self.save_logs()

    # ── Evaluation ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, val_loader, num_batches: int = 20) -> float:
        """Compute average validation loss over num_batches."""
        self.model.eval()
        total_loss = 0.0
        count = 0

        for i, (x, y) in enumerate(val_loader):
            if i >= num_batches:
                break
            x = x.to(self.device)
            y = y.to(self.device)

            with torch.autocast(device_type=self.device.type if hasattr(self.device, 'type') else 'cpu',
                                dtype=self.dtype, enabled=(self.dtype != torch.float32)):
                _, loss = self.model(x, y)

            total_loss += loss.item()
            count += 1

        return total_loss / count if count > 0 else float('inf')

    # ── Checkpoint ─────────────────────────────────────────────────────────────

    def save_checkpoint(self, name: str):
        """Save model, optimizer, and training state."""
        ckpt = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "best_val_loss": self.best_val_loss,
            "config": self.config.__dict__,
        }
        path = self.ckpt_dir / f"PLLMv1_{name}.pt"
        torch.save(ckpt, path)
        print(f"  💾 Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Resume training from a checkpoint."""
        print(f"📂 Loading checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = ckpt["step"]
        self.best_val_loss = ckpt["best_val_loss"]
        print(f"✅ Resumed from step {self.step}")

    def save_logs(self):
        """Save loss history to JSON for plotting."""
        logs = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        path = self.log_dir / "training_log.json"
        path.write_text(json.dumps(logs, indent=2))
        print(f"📈 Training logs saved to: {path}")

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _resolve_device(self) -> torch.device:
        cfg = self.config
        if cfg.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(cfg.device)

    def _resolve_dtype(self) -> torch.dtype:
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(self.config.dtype, torch.float32)
