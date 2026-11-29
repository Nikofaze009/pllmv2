"""
train.py — PLLMv2 Dynamic Training Loop
=======================================
Orchestrates the 1B token pretraining run for PLLMv2.
Integrates the curriculum scheduler, shard manager, and
automatic milestone triggering.
"""

import os
import sys, io
import math
import time
import json
import torch
import random
import argparse
import subprocess
import numpy as np
import torch.nn as nn
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from pllmv2.model import PLLMv1 as PLLMv2Model
from pllmv2.config import PLLMv2_Small
from pllmv1.tokenizer import PLLMTokenizer
from pllmv2.curriculum import CurriculumScheduler
from pllmv2.data_stream import get_streaming_loaders

# Must be set BEFORE CUDA context creation for cuBLAS deterministic matmul.
# Allocates workspace for deterministic reduction algorithms.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

CHECKPOINT_DIR = Path("pllmv2/checkpoints")
LOG_DIR = Path("logs/pllmv2_runs")
TOKENIZER_PATH = "data/PLLMv1_tokenizer.json"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

MILESTONES = [50_000_000, 100_000_000, 300_000_000, 600_000_000, 1_000_000_000]

def get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode("ascii").strip()
    except Exception:
        return "unknown"

def cosine_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))

def save_checkpoint(model, optimizer, step, val_loss, tokens_seen, curriculum_weights, config, name=None):
    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    }
    
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "val_loss": val_loss,
        "tokens_seen": tokens_seen,
        "curriculum_state": curriculum_weights,
        "rng_state": rng_state,
        "config": config.__dict__,
        "metadata": {
            "git_commit": get_git_commit(),
            "config_hash": "mock_hash_placeholder", # Can be real sha256 later
            "dataset_manifest_hash": "mock_hash_placeholder",
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
            "pytorch_version": torch.__version__
        }
    }
    tag = name or f"step_{step:08d}"
    path = CHECKPOINT_DIR / f"PLLMv2_Small_{tag}.pt"
    torch.save(state, path)
    
    if not name:
        step_ckpts = sorted(CHECKPOINT_DIR.glob("PLLMv2_Small_step_*.pt"))
        for old in step_ckpts[:-5]:
            old.unlink()
            
    return path

def load_latest_checkpoint(model, optimizer, device):
    ckpts = sorted(CHECKPOINT_DIR.glob("PLLMv2_Small_step_*.pt"))
    if not ckpts:
        return 0, 0
    path = ckpts[-1]
    print(f"  [RESUME] Resuming from: {path.name}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    
    sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("rope_")}
    model.load_state_dict(sd, strict=False)
    optimizer.load_state_dict(ckpt["optimizer"])
    
    if "rng_state" in ckpt:
        rng = ckpt["rng_state"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        # CRITICAL: map_location=device moves ALL tensors to CUDA, including RNG states.
        # torch.set_rng_state() and torch.cuda.set_rng_state_all() BOTH require CPU tensors.
        # Always force .cpu() before restoration, regardless of checkpoint load device.
        cpu_rng = rng["torch_cpu"]
        if isinstance(cpu_rng, bytes):
            cpu_rng = torch.ByteTensor(list(cpu_rng))
        elif isinstance(cpu_rng, np.ndarray):
            cpu_rng = torch.from_numpy(cpu_rng).byte()
        elif isinstance(cpu_rng, torch.Tensor):
            cpu_rng = cpu_rng.cpu().byte()  # .cpu() is the key fix
        else:
            raise TypeError(f"[CHECKPOINT] Unsupported RNG state type: {type(cpu_rng)}")
        torch.set_rng_state(cpu_rng)
        if rng["torch_cuda"] and torch.cuda.is_available():
            # CUDA RNG states also land on CUDA via map_location; must restore as CPU tensors
            cuda_states = [
                s.cpu().byte() if isinstance(s, torch.Tensor) else s
                for s in rng["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
    else:
        # Fallback for old checkpoints
        if "rng_cpu" in ckpt: torch.set_rng_state(ckpt["rng_cpu"])
        if "rng_cuda" in ckpt and ckpt["rng_cuda"] is not None: torch.cuda.set_rng_state(ckpt["rng_cuda"])
    
    return ckpt.get("step", 0), ckpt.get("tokens_seen", 0)

@torch.no_grad()
def evaluate(model, val_loader, device, dtype, max_batches=30) -> float:
    model.eval()
    return float("inf")

def log_timeline(timeline_file, step, tokens_seen, phase, weights, train_loss, val_loss, perplexity):
    entry = {
        "step": step,
        "tokens_seen": tokens_seen,
        "model": "PLLMv2_110M",
        "phase": phase,
        "domain_weights": weights,
        "train_loss": round(train_loss, 6),
        "val_loss": round(val_loss, 4),
        "perplexity": round(perplexity, 4),
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
    with open(timeline_file, "a") as f:
        f.write(json.dumps(entry) + "\n")

class MockDataset:
    def __init__(self, start_tokens):
        self.current_tokens = start_tokens
    def set_tokens_seen(self, tokens):
        pass # The iterator tracks its own internal count

class MockLoader:
    def __init__(self, ds, config):
        self.ds = ds
        self.config = config
    def __iter__(self):
        return self
    def __next__(self):
        bs = self.config.batch_size
        sl = self.config.max_seq_len
        n = bs * sl
        start = self.ds.current_tokens
        
        # Deterministic synthetic token stream based on global position
        x = torch.arange(start, start + n, dtype=torch.long) % self.config.vocab_size
        y = torch.arange(start + 1, start + n + 1, dtype=torch.long) % self.config.vocab_size
        
        x = x.view(bs, sl)
        y = y.view(bs, sl)
        
        self.ds.current_tokens += n
        return x, y

def get_mock_loaders(config, tokens_seen):
    ds = MockDataset(tokens_seen)
    return MockLoader(ds, config), ds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many steps")
    parser.add_argument("--resume", type=str, default="", help="'latest' to resume")
    parser.add_argument("--crash_at", type=int, default=0, help="Simulate a crash at this step")
    parser.add_argument("--mock_data", action="store_true", help="Use deterministic mock data")
    parser.add_argument("--seed", type=int, default=-1, help="Fixed RNG seed for reproducibility (fresh starts only)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    print(f"Device: {device} | DType: {dtype}")

    # Deterministic CUDA kernel configuration.
    # Applied on BOTH fresh starts and resumes whenever --seed is provided.
    # The resumed process must use the same kernel selection as the original run,
    # otherwise different attention backends produce different numerical results.
    if args.seed >= 0:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Disable non-deterministic attention backends (flash/mem-efficient backward
        # kernels use parallel reductions with non-guaranteed floating-point order).
        # Forces fallback to math SDPA which is bit-identical across runs.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)

    # RNG seeding: only on fresh starts. On resume, RNG is restored from checkpoint.
    if args.seed >= 0 and args.resume != "latest":
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        print(f"[SEED] Fixed seed applied: {args.seed} | Deterministic CUDA + math SDPA enabled")
    elif args.seed >= 0:
        print(f"[SEED] Deterministic CUDA + math SDPA enabled (resume — RNG from checkpoint)")

    config = PLLMv2_Small()
    model = PLLMv2Model(config).to(device)
    model.gradient_checkpointing_enable()
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=config.weight_decay
    )
    
    step = 0
    tokens_seen = 0
    if args.resume == "latest":
        step, tokens_seen = load_latest_checkpoint(model, optimizer, device)
    elif args.resume:
        print("Resume path logic not implemented, only 'latest' supported.")
    
    curriculum = CurriculumScheduler()
    timeline_file = LOG_DIR / "timeline_v2.jsonl"
    
    print(f"Starting PLLMv2 Training... Step: {step} | Tokens seen: {tokens_seen:,}")
    
    if args.mock_data:
        train_loader, dataset = get_mock_loaders(config, tokens_seen)
        train_iter = iter(train_loader)
    else:
        train_loader, dataset = get_streaming_loaders(
            Path("data/v2_scale"), curriculum, config.max_seq_len, config.batch_size, tokens_seen
        )
        train_iter = iter(train_loader)
    
    total_tokens_target = 1_000_000_000
    grad_accum = getattr(config, "grad_accum", 8)
    if args.mock_data:
        grad_accum = 1 # Massively speed up the determinism test

    tokens_per_step = config.batch_size * config.max_seq_len * grad_accum
    total_steps = total_tokens_target // tokens_per_step
    warmup_steps = min(2000, int(total_steps * 0.05))
    
    model.train()
    
    # Pre-configure if max_steps is used
    end_step = total_steps
    if args.max_steps > 0:
        end_step = step + args.max_steps

    while step < end_step and tokens_seen < total_tokens_target:
        dataset.set_tokens_seen(tokens_seen)
        
        lr = cosine_lr(step, warmup_steps, total_steps, config.learning_rate, config.learning_rate * 0.1)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            
        accum_loss = 0.0
        
        # We must perform grad_accum forwards and backwards sequentially
        for _ in range(grad_accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
                
            x, y = x.to(device), y.to(device)
            
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype != torch.float32)):
                _, loss = model(x, y)
                loss = loss / grad_accum
                
            loss.backward()
            accum_loss += loss.item()
            tokens_seen += x.numel()
            
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        # Guaranteed strict boundary: optimizer step -> zero grad -> save checkpoint -> log
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        
        step += 1
        
        # Check crash before doing anything else
        if args.crash_at > 0 and step == args.crash_at:
            print(f"[CRASH] SIMULATED CRASH AT STEP {step}")
            raise RuntimeError("SIMULATED CRASH")
        
        if step % 10 == 0:
            print(f"Step {step} | Tokens: {tokens_seen:,} | Loss: {accum_loss:.6f} | LR: {lr:.2e}")
            
        # We save checkpoints very frequently in mock testing (every 5 steps instead of 500)
        # to ensure the determinism test can resume accurately.
        # But normally we save every 500 steps.
        checkpoint_freq = 25 if args.mock_data else 500
        
        if step % checkpoint_freq == 0 or step == end_step:
            val_loss = float('inf') 
            perplexity = math.exp(val_loss) if val_loss < 100 else float('inf')
            
            save_checkpoint(
                model, optimizer, step, val_loss, tokens_seen, 
                curriculum.get_weights(tokens_seen), config
            )
            
            log_timeline(
                timeline_file, step, tokens_seen, 
                curriculum.get_phase_name(tokens_seen),
                curriculum.get_weights(tokens_seen),
                accum_loss, val_loss, perplexity
            )
            
        for ms in MILESTONES:
            if tokens_seen - tokens_per_step < ms <= tokens_seen:
                print(f"\n======================================")
                print(f"[MILESTONE] REACHED: {ms:,} Tokens")
                print(f"======================================\n")
                save_checkpoint(
                    model, optimizer, step, val_loss=0, tokens_seen=tokens_seen, 
                    curriculum_weights=curriculum.get_weights(tokens_seen), 
                    config=config, name=f"milestone_{ms//1_000_000}M"
                )

if __name__ == "__main__":
    main()
