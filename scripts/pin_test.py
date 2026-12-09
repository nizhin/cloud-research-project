"""Step 0.3: host->GPU copy time, pageable vs pinned, and whether a large pinned allocation works under WSL."""
import time
import torch

def time_copy(src, reps=10):
    src.to("cuda"); torch.cuda.synchronize()  # warm-up
    t = time.perf_counter()
    for _ in range(reps):
        src.to("cuda", non_blocking=False)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3

print(f"{'MB':>5} {'pageable ms':>12} {'pinned ms':>10} {'pageable GB/s':>14} {'pinned GB/s':>12} {'ratio':>6}")
for mb in (2, 37, 148):
    x = torch.randn(mb * 2**20 // 2, dtype=torch.float16)
    p = x.pin_memory()
    a, b = time_copy(x), time_copy(p)
    print(f"{mb:5d} {a:12.2f} {b:10.2f} {mb/1024/(a/1e3):14.2f} {mb/1024/(b/1e3):12.2f} {a/b:6.2f}")

print("\nLarge pinned allocation (64 class-L adapters ~ 9.5 GB), in 148 MB pieces:")
pieces, total = [], 0
try:
    for _ in range(64):
        pieces.append(torch.empty(148 * 2**20 // 2, dtype=torch.float16, pin_memory=True))
        total += 148
    print(f"  pinned {total} MB OK")
except Exception as e:
    print(f"  failed after {total} MB: {type(e).__name__}: {e}")
