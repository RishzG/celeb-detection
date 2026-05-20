"""Test data loading performance with OpenCV optimization."""
import time
import torch
from src.data.celeba import CelebADataModule

dm = CelebADataModule(
    root_dir='data/raw/celeba',
    split_dir='data/processed/celeba/splits',
    image_size=224,
    batch_size=128,
    num_workers=0,  # Test single-threaded first
    pin_memory=True,
)
dm.setup()
loader = dm.train_dataloader()

print("Testing data loading speed with OpenCV (10 batches, batch_size=128)...")
print("This includes: disk read + OpenCV decode + transforms + GPU transfer")

total_start = time.time()
times = []
iterator = iter(loader)
for i in range(10):
    start = time.time()
    batch = next(iterator)
    x, y, _ = batch
    x_gpu = x.cuda()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    times.append(elapsed)
    print(f"  Batch {i+1}: {elapsed:.3f}s ({x.shape})")
    
total_time = time.time() - total_start
print(f"\nTotal time for 10 batches: {total_time:.2f}s")
print(f"Average: {sum(times)/len(times):.3f}s per batch")
print(f"Throughput: ~{10/total_time:.1f} batches/sec")
print(f"Images/sec: ~{10*128/total_time:.0f}")

# Calculate estimated epoch time
num_batches = 162770 // 128
print(f"\nWith {num_batches} batches, estimated epoch time: {num_batches * (sum(times)/len(times)) / 60:.1f} minutes")
