"""
PLLMv1 Configuration
======================
All hyperparameters for the PLLMv1 model architecture and training.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PLLMv1Config:
    """
    Configuration class for the PLLMv1 language model.

    Choose a preset size or customize your own.
    """

    # ── Model Identity ──────────────────────────────────────────────────────
    model_name: str = "PLLMv1"
    version: str = "v1"

    # ── Architecture ────────────────────────────────────────────────────────
    vocab_size: int = 32000          # Tokenizer vocabulary size
    n_layers: int = 6                # Number of transformer layers
    n_heads: int = 6                 # Number of attention heads
    n_kv_heads: int = 6             # KV heads (set < n_heads for GQA)
    dim: int = 384                   # Embedding dimension
    ffn_dim_multiplier: float = 4.0  # FFN hidden dim = dim * multiplier
    max_seq_len: int = 512           # Maximum context length
    dropout: float = 0.1             # Dropout rate

    # ── RoPE (Rotary Position Embedding) ────────────────────────────────────
    rope_theta: float = 10000.0      # RoPE base frequency

    # ── Normalization ────────────────────────────────────────────────────────
    rms_norm_eps: float = 1e-5       # RMSNorm epsilon

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size: int = 16
    gradient_accumulation_steps: int = 4   # Effective batch = batch * grad_accum
    learning_rate: float = 3e-4
    min_lr: float = 3e-5             # Minimum LR for cosine schedule
    weight_decay: float = 0.1
    grad_clip: float = 1.0           # Gradient clipping
    warmup_steps: int = 100
    max_steps: int = 5000            # Total training steps
    eval_interval: int = 200         # Evaluate every N steps
    save_interval: int = 500         # Save checkpoint every N steps
    log_interval: int = 10           # Log loss every N steps

    # ── Data ─────────────────────────────────────────────────────────────────
    data_dir: str = "data/processed"
    train_split: float = 0.9         # 90% train, 10% validation

    # ── Paths ─────────────────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    tokenizer_path: str = "data/PLLMv1_tokenizer.json"

    # ── Device ────────────────────────────────────────────────────────────────
    device: str = "auto"             # "auto", "cuda", "cpu", "mps"
    dtype: str = "float32"           # "float32", "bfloat16", "float16"
    compile_model: bool = False      # Use torch.compile (PyTorch 2.0+)

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def ffn_hidden_dim(self) -> int:
        # SwiGLU uses 2/3 scaling for parameter parity
        hidden = int(self.dim * self.ffn_dim_multiplier * 2 / 3)
        # Round to nearest multiple of 64 for efficiency
        return ((hidden + 63) // 64) * 64

    def __post_init__(self):
        assert self.dim % self.n_heads == 0, \
            f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})"
        assert self.n_heads % self.n_kv_heads == 0, \
            f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"


# ── Preset Configurations ─────────────────────────────────────────────────────

def PLLMv1_Tiny() -> PLLMv1Config:
    """~15M parameters — great for learning & fast iteration on any machine."""
    return PLLMv1Config(
        n_layers=6, n_heads=6, n_kv_heads=6,
        dim=384, max_seq_len=512,
        batch_size=16, max_steps=5000,
    )

def PLLMv1_Tiny_v3() -> PLLMv1Config:
    """
    ~22.9M parameters — identical architecture to Tiny v2, but with 1024 context.
    Target: 400M tokens on a balanced corpus.
    """
    # 400,000,000 tokens / (16 batch * 4 accum * 1024 seq_len) = 6103.5 steps
    return PLLMv1Config(
        n_layers=6, n_heads=6, n_kv_heads=6,
        dim=384, max_seq_len=1024,
        batch_size=16, gradient_accumulation_steps=4,
        max_steps=6104, # Exact 400M tokens horizon
        learning_rate=8e-5,
        min_lr=1e-5,
        warmup_steps=100, # ~1.6% of 6104 steps
    )

def PLLMv2_Small() -> PLLMv1Config:
    """
    ~110M parameters. Target: 1B+ tokens scale up.
    Layers: 12, Dim: 768, Heads: 12, Context: 2048.
    """
    return PLLMv1Config(
        model_name="PLLMv2",
        n_layers=12, n_heads=12, n_kv_heads=12,
        dim=768, max_seq_len=2048,
        batch_size=2, gradient_accumulation_steps=32,
        max_steps=30000,
        learning_rate=3e-4,
        min_lr=3e-5,
        dtype="bfloat16" # Usually preferable for 100M+ if hardware supports
    )

def PLLMv1_Small() -> PLLMv1Config:
    """
    ~45M parameters — safe intermediate step between Tiny (22.9M) and Medium (109M).
    
    Every axis is exactly 2× Tiny, making function-preserving transplant clean:
      layers: 6 → 8  (not quite 2×, but cycles cleanly)
      dim:    384 → 512 (ratio = 4/3, use interpolation in grow_model_v2.py)
      heads:  6 → 8
      head_dim: 64 → 64 (stays the same)
    
    Target: 500M–1B unique tokens before growing further.
    """
    return PLLMv1Config(
        n_layers=8, n_heads=8, n_kv_heads=8,
        dim=512, max_seq_len=1024,
        batch_size=8, max_steps=50000,
        dtype="float32",
    )

def PLLMv1_Base() -> PLLMv1Config:
    """~350M parameters — needs 24GB VRAM GPU."""
    return PLLMv1Config(
        n_layers=24, n_heads=16, n_kv_heads=8,
        dim=1024, max_seq_len=2048,
        batch_size=4, max_steps=100000,
        dtype="bfloat16",
    )

def PLLMv1_Large() -> PLLMv1Config:
    """~1B parameters — multi-GPU territory."""
    return PLLMv1Config(
        n_layers=32, n_heads=32, n_kv_heads=8,
        dim=2048, max_seq_len=4096,
        batch_size=2, gradient_accumulation_steps=16,
        max_steps=500000,
        dtype="bfloat16",
    )
