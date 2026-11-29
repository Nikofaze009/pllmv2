"""
PLLMv1 Tokenizer
==================
Byte-Pair Encoding (BPE) tokenizer built from scratch using the
`tokenizers` library by HuggingFace (low-level, no model weights borrowed).

This learns vocabulary from YOUR data — purely custom.
"""

import os
import json
from pathlib import Path
from typing import List, Optional, Union


class PLLMTokenizer:
    """
    PLLMv1 BPE Tokenizer.

    Trains a custom vocabulary on your data.
    Handles special tokens for chat formatting.
    """

    # Special tokens
    PAD_TOKEN   = "<pad>"
    UNK_TOKEN   = "<unk>"
    BOS_TOKEN   = "<|PLLM_start|>"   # Beginning of sequence
    EOS_TOKEN   = "<|PLLM_end|>"     # End of sequence
    USER_TOKEN  = "<|user|>"           # User turn marker
    ASST_TOKEN  = "<|PLLM|>"         # PLLMv1 assistant turn marker
    SYS_TOKEN   = "<|system|>"         # System prompt marker

    SPECIAL_TOKENS = [
        PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
        USER_TOKEN, ASST_TOKEN, SYS_TOKEN,
    ]

    def __init__(self, tokenizer_path: Optional[str] = None):
        """
        Initialize the tokenizer.

        Args:
            tokenizer_path: Path to a saved tokenizer JSON. If None,
                            you must call train() before encoding.
        """
        self._tokenizer = None

        if tokenizer_path and os.path.exists(tokenizer_path):
            self.load(tokenizer_path)
            print(f"PLLMv1 Tokenizer loaded | Vocab size: {self.vocab_size}")

    # ── Training ─────────────────────────────────────────────────────────────

    def train(
        self,
        files: List[str],
        vocab_size: int = 32000,
        min_frequency: int = 2,
        save_path: Optional[str] = None,
    ):
        """
        Train BPE tokenizer on your text files.

        Args:
            files:         List of paths to .txt training files
            vocab_size:    Target vocabulary size (32k is standard)
            min_frequency: Minimum pair frequency to merge
            save_path:     Where to save the trained tokenizer
        """
        try:
            from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
        except ImportError:
            raise ImportError(
                "Please install: pip install tokenizers\n"
                "Then run this again."
            )

        print(f"🔤 Training PLLMv1 tokenizer on {len(files)} file(s)...")
        print(f"   Vocab size: {vocab_size:,}")

        # Build BPE tokenizer
        tokenizer = Tokenizer(models.BPE(unk_token=self.UNK_TOKEN))

        # Pre-tokenization: split on whitespace and punctuation
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        # Decoder to reconstruct text from tokens
        tokenizer.decoder = decoders.ByteLevel()

        # Trainer
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=self.SPECIAL_TOKENS,
            show_progress=True,
        )

        # Train!
        tokenizer.train(files, trainer)

        # Add post-processor for BOS/EOS
        bos_id = tokenizer.token_to_id(self.BOS_TOKEN)
        eos_id = tokenizer.token_to_id(self.EOS_TOKEN)
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{self.BOS_TOKEN}:0 $A:0 {self.EOS_TOKEN}:0",
            pair=f"{self.BOS_TOKEN}:0 $A:0 {self.EOS_TOKEN}:0 {self.BOS_TOKEN}:1 $B:1 {self.EOS_TOKEN}:1",
            special_tokens=[
                (self.BOS_TOKEN, bos_id),
                (self.EOS_TOKEN, eos_id),
            ],
        )

        self._tokenizer = tokenizer
        print(f"✅ Tokenizer trained! Vocab size: {self.vocab_size}")

        if save_path:
            self.save(save_path)

    # ── Encoding / Decoding ──────────────────────────────────────────────────

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to token IDs."""
        self._check_trained()
        encoding = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return encoding.ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back to text."""
        self._check_trained()
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_chat(self, messages: List[dict]) -> List[int]:
        """
        Encode a list of chat messages into token IDs.

        Args:
            messages: List of {"role": "user"/"assistant"/"system", "content": "..."}

        Returns:
            Token IDs for the full conversation
        """
        self._check_trained()
        text = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                text += f"{self.SYS_TOKEN}{content}"
            elif role == "user":
                text += f"{self.USER_TOKEN}{content}"
            elif role == "assistant":
                text += f"{self.ASST_TOKEN}{content}{self.EOS_TOKEN}"

        # Add assistant turn start for generation
        text += self.ASST_TOKEN
        return self.encode(text, add_special_tokens=False)

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def vocab_size(self) -> int:
        self._check_trained()
        return self._tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self._tokenizer.token_to_id(self.PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self._tokenizer.token_to_id(self.BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self._tokenizer.token_to_id(self.EOS_TOKEN)

    # ── Save / Load ──────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save tokenizer to disk."""
        self._check_trained()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._tokenizer.save(path)
        print(f"💾 Tokenizer saved to: {path}")

    def load(self, path: str):
        """Load tokenizer from disk."""
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise ImportError("Please install: pip install tokenizers")
        self._tokenizer = Tokenizer.from_file(path)

    def _check_trained(self):
        if self._tokenizer is None:
            raise RuntimeError(
                "Tokenizer not trained or loaded!\n"
                "Run tokenizer.train(files=[...]) first, or load a saved tokenizer."
            )
