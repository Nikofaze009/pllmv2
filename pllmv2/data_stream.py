"""
data_stream.py — PLLMv2 Dynamic Streaming Engine
================================================
Manages memory-mapped loading of domain shards and dynamically
samples sequences according to the current curriculum weights.
"""

import torch
import numpy as np
import random
from pathlib import Path
from torch.utils.data import IterableDataset

class ShardManager:
    """
    Handles memory-mapping and traversing through a domain's shards without
    loading the entire 1B token corpus into RAM.
    """
    def __init__(self, domain_dir: Path):
        self.domain_dir = domain_dir
        self.shards = sorted(list(self.domain_dir.glob("train_shard_*.bin")))
        self.current_shard_idx = 0
        self.mmap_array = None
        self.offset = 0
        
        if self.shards:
            self._open_shard(self.shards[0])
            
    def _open_shard(self, path: Path):
        # Open in read-only mode to prevent accidental modification and save RAM
        self.mmap_array = np.memmap(path, dtype=np.uint16, mode='r')
        self.offset = 0

    def next_window(self, seq_len: int):
        if self.mmap_array is None or len(self.shards) == 0:
            raise StopIteration(f"No shards available in {self.domain_dir}")
            
        if self.offset + seq_len + 1 > len(self.mmap_array):
            # Advance to the next shard, wrap around if needed
            self.current_shard_idx = (self.current_shard_idx + 1) % len(self.shards)
            self._open_shard(self.shards[self.current_shard_idx])
            
        window = self.mmap_array[self.offset : self.offset + seq_len + 1]
        self.offset += seq_len
        
        # Convert uint16 to int64 for PyTorch embeddings
        window = window.astype(np.int64)
        x = torch.from_numpy(window[:-1])
        y = torch.from_numpy(window[1:])
        return x, y

class DomainSampler(IterableDataset):
    """
    Infinite iterator that samples from the ShardManagers according to
    the curriculum's weight distribution.
    """
    def __init__(self, data_dir: Path, curriculum, seq_len: int):
        self.data_dir = Path(data_dir)
        self.curriculum = curriculum
        self.seq_len = seq_len
        self.tokens_seen = 0
        
        self.shard_managers = {}
        for domain in ["books_stories", "wikipedia", "web", "code", "math", "synthetic"]:
            domain_path = self.data_dir / domain
            if domain_path.exists() and len(list(domain_path.glob("train_shard_*.bin"))) > 0:
                self.shard_managers[domain] = ShardManager(domain_path)

    def set_tokens_seen(self, tokens_seen: int):
        self.tokens_seen = tokens_seen

    def __iter__(self):
        while True:
            weights = self.curriculum.get_weights(self.tokens_seen)
            domains = [d for d in weights.keys() if d in self.shard_managers]
            probs = [weights[d] for d in domains]
            
            # Normalize probabilities in case some domains are missing during dev/testing
            total_prob = sum(probs)
            if total_prob == 0:
                raise ValueError("No active domains have a non-zero probability.")
            probs = [p / total_prob for p in probs]
            
            chosen_domain = random.choices(domains, weights=probs, k=1)[0]
            manager = self.shard_managers[chosen_domain]
            
            x, y = manager.next_window(self.seq_len)
            yield x, y

def get_streaming_loaders(data_dir: Path, curriculum, seq_len: int, batch_size: int, tokens_seen: int):
    dataset = DomainSampler(data_dir, curriculum, seq_len)
    dataset.set_tokens_seen(tokens_seen)
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=0 # Single process for reliable mmap coordination
    )
    return loader, dataset
