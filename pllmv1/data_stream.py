"""
PLLMv1 Streaming Dataset
============================
Memory-efficient streaming data loader for very large datasets.
Reads data in chunks so you can train on terabytes without RAM issues.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader
from pathlib import Path
from typing import List, Iterator, Tuple
from .config import PLLMv1Config


class StreamingTextDataset(IterableDataset):
    """
    Streams token data from one or more .bin files.
    Shuffles chunks so training stays randomized.
    Works on datasets of any size — no RAM limit.
    """

    def __init__(
        self,
        data_files: List[str],
        seq_len: int,
        shuffle_chunks: bool = True,
        chunk_size: int = 100_000,   # tokens per chunk
    ):
        self.data_files  = [Path(f) for f in data_files if Path(f).exists()]
        self.seq_len     = seq_len
        self.shuffle     = shuffle_chunks
        self.chunk_size  = chunk_size

        if not self.data_files:
            raise FileNotFoundError(
                f"No .bin data files found in: {data_files}\n"
                "Run: python download_data.py"
            )

        total = sum(
            Path(f).stat().st_size // 2   # uint16 = 2 bytes per token
            for f in self.data_files
        )
        print(f"  📂 Streaming {len(self.data_files)} file(s) | ~{total:,} tokens")

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        files = list(self.data_files)
        if self.shuffle:
            random.shuffle(files)

        for file_path in files:
            data = np.memmap(file_path, dtype=np.uint16, mode='r')
            n    = len(data)

            # Build chunk start positions
            starts = list(range(0, n - self.seq_len - 1, self.chunk_size))
            if self.shuffle:
                random.shuffle(starts)

            for start in starts:
                end   = min(start + self.chunk_size, n - self.seq_len - 1)
                chunk = data[start:end + self.seq_len + 1]

                # Yield individual sequences from this chunk.
                # CRITICAL: stride = seq_len means ZERO overlap between sequences.
                # stride = 1 (old bug) would yield the same tokens 256× over.
                positions = list(range(0, len(chunk) - self.seq_len - 1, self.seq_len))
                if self.shuffle:
                    random.shuffle(positions)

                for pos in positions:
                    x = torch.from_numpy(chunk[pos     : pos + self.seq_len].astype(np.int64))
                    y = torch.from_numpy(chunk[pos + 1 : pos + self.seq_len + 1].astype(np.int64))
                    yield x, y


def find_stage_data(stage_dirs: List[str]) -> List[str]:
    """Find all .bin files for a curriculum stage."""
    files = []
    for d in stage_dirs:
        p = Path(d)
        if p.exists():
            files.extend([str(f) for f in p.glob("**/*.bin")])
    return files


def get_streaming_loaders(
    config: PLLMv1Config,
    stage_data_dirs: List[str],
    seq_len: int = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create streaming train/val dataloaders for a curriculum stage."""

    seq_len = seq_len or config.max_seq_len
    all_files = find_stage_data(stage_data_dirs)

    if not all_files:
        # Fall back to processed data
        fallback = [
            str(Path(config.data_dir) / "train.bin"),
            str(Path(config.data_dir) / "val.bin"),
        ]
        all_files = [f for f in fallback if Path(f).exists()]

    if not all_files:
        raise FileNotFoundError(
            "No training data found! Run: python download_data.py"
        )

    # 90/10 train/val split on files
    random.shuffle(all_files)
    split     = max(1, int(len(all_files) * 0.9))
    train_files = all_files[:split]
    val_files   = all_files[split:] or all_files[:1]

    train_ds = StreamingTextDataset(train_files, seq_len, shuffle_chunks=True)
    val_ds   = StreamingTextDataset(val_files,   seq_len, shuffle_chunks=False)

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=config.batch_size, num_workers=0)

    return train_loader, val_loader
