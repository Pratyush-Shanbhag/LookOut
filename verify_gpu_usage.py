#!/usr/bin/env python
"""Verify GPU is being used during training"""

import torch
import sys
import os

# Fix CUDA_VISIBLE_DEVICES
os.environ.pop('CUDA_VISIBLE_DEVICES', None)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

print("=" * 70)
print("GPU Usage Verification")
print("=" * 70)

# Check CUDA availability
print(f"\n1. CUDA Available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("   ❌ CUDA is NOT available!")
    sys.exit(1)

print(f"2. GPU Count: {torch.cuda.device_count()}")
print(f"3. GPU Name: {torch.cuda.get_device_name(0)}")
print(f"4. GPU Memory Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

# Check current memory usage
print(f"\n5. Current GPU Memory:")
print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
print(f"   Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
print(f"   Free: {(torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved(0)) / 1024**2:.2f} MB")

# Test creating a model on GPU
print(f"\n6. Testing model on GPU:")
device = torch.device('cuda:0')
model = torch.nn.Sequential(
    torch.nn.Linear(1000, 2000),
    torch.nn.ReLU(),
    torch.nn.Linear(2000, 1000)
).to(device)

print(f"   Model created on: {next(model.parameters()).device}")

# Test forward pass
x = torch.randn(100, 1000).to(device)
print(f"   Input tensor on: {x.device}")

try:
    with torch.cuda.device(0):
        y = model(x)
        print(f"   Output tensor on: {y.device}")
        print(f"   ✓ Forward pass successful!")
        
        # Check memory after forward pass
        print(f"\n7. GPU Memory After Forward Pass:")
        print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"   Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
        
        # Test backward pass
        loss = y.sum()
        loss.backward()
        print(f"   ✓ Backward pass successful!")
        
        print(f"\n8. GPU Memory After Backward Pass:")
        print(f"   Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"   Reserved: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
        
except Exception as e:
    print(f"   ❌ Error: {e}")
    sys.exit(1)

print("\n" + "=" * 70)
print("✅ GPU is working correctly!")
print("=" * 70)


