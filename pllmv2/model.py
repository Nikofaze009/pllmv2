"""
PLLMv1 Model Architecture
============================
Decoder-only Transformer with:
  - RoPE (Rotary Positional Embeddings)
  - SwiGLU feed-forward activation
  - RMSNorm normalization
  - Grouped Query Attention (GQA)
  - Causal (autoregressive) masking

Built from scratch — no pretrained weights.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from typing import Optional, Tuple
from .config import PLLMv1Config


# ── RMSNorm ──────────────────────────────────────────────────────────────────

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    More stable and efficient than standard LayerNorm.
    Used in LLaMA, Mistral, and now PLLMv1.
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize across last dimension
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ── Rotary Positional Embeddings (RoPE) ───────────────────────────────────────

def precompute_rope_freqs(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine frequency tables for RoPE.
    RoPE encodes position by rotating query/key vectors — no learned embeddings needed.
    """
    # Frequency for each dimension pair
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, freqs)  # (seq_len, head_dim/2)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply Rotary Positional Embedding to query or key tensor.
    x shape: (batch, n_heads, seq_len, head_dim)
    """
    # Split into pairs for rotation
    x1 = x[..., ::2]   # even indices
    x2 = x[..., 1::2]  # odd indices

    # Rotate: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    seq_len = x.shape[2]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim/2)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    rotated = torch.stack([
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos
    ], dim=-1)

    # Interleave back
    return rotated.flatten(-2)


# ── Grouped Query Attention ───────────────────────────────────────────────────

class PLLMAttention(nn.Module):
    """
    Multi-Head Attention with Grouped Query Attention (GQA) support.

    GQA: n_kv_heads < n_heads means multiple query heads share the same
    key/value heads — reduces memory and speeds up inference significantly.
    Set n_kv_heads == n_heads for standard Multi-Head Attention (MHA).
    """
    def __init__(self, config: PLLMv1Config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads  # Repetitions per KV head

        # Projections
        self.q_proj = nn.Linear(config.dim, config.n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * config.head_dim, config.dim, bias=False)

        self.dropout = nn.Dropout(config.dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to queries and keys
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Repeat KV heads to match query heads (GQA expansion)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Scaled dot-product attention
        # Use PyTorch's built-in flash attention if available
        if hasattr(F, 'scaled_dot_product_attention'):
            # is_causal handles the mask automatically
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Manual attention fallback
            attn = (q @ k.transpose(-2, -1)) / self.scale
            if mask is not None:
                attn = attn.masked_fill(mask == 0, float('-inf'))
            attn = F.softmax(attn, dim=-1)
            attn = self.dropout(attn)
            out = attn @ v

        # Merge heads and project output
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out)


# ── SwiGLU Feed-Forward Network ───────────────────────────────────────────────

class PLLMFFN(nn.Module):
    """
    Feed-Forward Network with SwiGLU activation.

    SwiGLU: FFN(x) = (xW1 ⊙ SiLU(xW3)) W2
    Better than ReLU/GELU — used in PaLM, LLaMA, Claude-style models.
    """
    def __init__(self, config: PLLMv1Config):
        super().__init__()
        hidden = config.ffn_hidden_dim

        self.gate_proj = nn.Linear(config.dim, hidden, bias=False)  # W1
        self.up_proj   = nn.Linear(config.dim, hidden, bias=False)  # W3
        self.down_proj = nn.Linear(hidden, config.dim, bias=False)  # W2
        self.dropout   = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: gate with SiLU * up projection
        gate = F.silu(self.gate_proj(x))
        up   = self.up_proj(x)
        return self.down_proj(self.dropout(gate * up))


# ── Transformer Block ─────────────────────────────────────────────────────────

class PLLMBlock(nn.Module):
    """
    A single PLLMv1 Transformer block.
    Pre-normalization: norm → attention/ffn → residual (more stable than post-norm).
    """
    def __init__(self, config: PLLMv1Config):
        super().__init__()
        self.attn_norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.ffn_norm  = RMSNorm(config.dim, config.rms_norm_eps)
        self.attention = PLLMAttention(config)
        self.ffn       = PLLMFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Attention with residual connection
        x = x + self.attention(self.attn_norm(x), cos, sin, mask)
        # FFN with residual connection
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ── PLLMv1 Model ────────────────────────────────────────────────────────────

class PLLMv1(nn.Module):
    """
    PLLMv1 — Decoder-only Language Model.

    A full transformer language model built from scratch.
    Architecture inspired by modern LLMs but entirely custom.
    """

    def __init__(self, config: PLLMv1Config):
        super().__init__()
        self.config = config

        # Token embedding
        self.token_emb = nn.Embedding(config.vocab_size, config.dim)

        # Transformer blocks
        self.layers = nn.ModuleList([
            PLLMBlock(config) for _ in range(config.n_layers)
        ])

        # Output normalization and projection
        self.norm = RMSNorm(config.dim, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Weight tying: share embedding and output projection weights
        # (reduces params, standard practice since GPT-2)
        self.token_emb.weight = self.lm_head.weight

        # Precompute RoPE frequencies
        cos, sin = precompute_rope_freqs(
            config.head_dim,
            config.max_seq_len,
            config.rope_theta,
        )
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

        # Initialize weights
        self.apply(self._init_weights)

        # Gradient Checkpointing flag
        self.gradient_checkpointing = False

        print(f"PLLMv1 initialized | Parameters: {self.num_params():,}")

    def gradient_checkpointing_enable(self):
        """Enables activation checkpointing to trade compute for massive VRAM savings."""
        self.gradient_checkpointing = True

    def _init_weights(self, module: nn.Module):
        """Custom weight initialization for stable training."""
        if isinstance(module, nn.Linear):
            # Scaled initialization for output projections
            std = 0.02
            if hasattr(module, '_is_output_proj'):
                std /= math.sqrt(2 * self.config.n_layers)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through PLLMv1.

        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            targets: Target token IDs for loss computation (optional)

        Returns:
            logits: (batch, seq_len, vocab_size)
            loss: Cross-entropy loss (None if targets not provided)
        """
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, \
            f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"

        # Token embeddings
        x = self.token_emb(input_ids)  # (B, T, dim)

        # Get RoPE frequencies for this sequence length
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]

        # Pass through transformer blocks
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint.checkpoint(layer, x, cos, sin)
            else:
                x = layer(x, cos, sin)

        # Final normalization
        x = self.norm(x)

        # Compute logits
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Compute loss if targets provided
        loss = None
        if targets is not None:
            # Flatten for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """
        Autoregressive token generation with temperature, top-k, and top-p sampling.

        Args:
            input_ids:      Starting token IDs (batch, seq_len)
            max_new_tokens: Number of tokens to generate
            temperature:    Controls randomness (lower = more focused)
            top_k:          Keep only top K tokens by probability
            top_p:          Nucleus sampling threshold

        Returns:
            Generated token IDs including the prompt
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Truncate if exceeding max context
            ctx = input_ids[:, -self.config.max_seq_len:]

            # Forward pass (no targets needed for generation)
            logits, _ = self(ctx)

            # Take logits at the last position
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Apply temperature
            if temperature > 0:
                logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float('-inf')

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                # Remove tokens with cumulative prob above top_p
                sorted_logits[cumprobs - F.softmax(sorted_logits, dim=-1) > top_p] = float('-inf')
                logits.scatter_(1, sorted_idx, sorted_logits)

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids
