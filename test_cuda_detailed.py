#!/usr/bin/env python
"""Detailed CUDA diagnostic"""

import torch
import os
import sys

print("=" * 70)
print("DETAILED CUDA DIAGNOSTIC")
print("=" * 70)

print(f"\n1. PyTorch: {torch.__version__}")
print(f"2. Python: {sys.executable}")

print(f"\n3. Environment Variables:")
print(f"   LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', 'Not set')[:100]}")
print(f"   CUDA_HOME: {os.environ.get('CUDA_HOME', 'Not set')}")
print(f"   CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'Not set')}")
print(f"   CONDA_PREFIX: {os.environ.get('CONDA_PREFIX', 'Not set')}")

print(f"\n4. PyTorch CUDA Info:")
print(f"   torch.cuda.is_available(): {torch.cuda.is_available()}")
print(f"   torch.version.cuda: {torch.version.cuda if hasattr(torch.version, 'cuda') else 'N/A'}")

if torch.cuda.is_available():
    print(f"   Number of GPUs: {torch.cuda.device_count()}")
    print(f"   GPU 0: {torch.cuda.get_device_name(0)}")
else:
    print(f"   CUDA is NOT available")
    
    # Try to get more info about why
    print(f"\n5. Debugging CUDA unavailability:")
    try:
        # Try to import and check CUDA libraries
        import torch._C
        print(f"   torch._C._cuda_getDeviceCount(): ", end="")
        try:
            count = torch._C._cuda_getDeviceCount()
            print(f"{count}")
        except Exception as e:
            print(f"ERROR: {e}")
    except Exception as e:
        print(f"   Could not access torch._C: {e}")
    
    # Check if we can load CUDA libraries directly
    print(f"\n6. Checking CUDA library accessibility:")
    import ctypes
    lib_paths = [
        '/usr/local/cuda/lib64/libcudart.so',
        f"{os.environ.get('CONDA_PREFIX', '')}/lib/libcudart.so.12",
        f"{os.environ.get('CONDA_PREFIX', '')}/lib/libcudart.so",
    ]
    for lib_path in lib_paths:
        if os.path.exists(lib_path):
            print(f"   Found: {lib_path}")
            try:
                lib = ctypes.CDLL(lib_path)
                print(f"   ✓ Successfully loaded")
            except Exception as e:
                print(f"   ✗ Failed to load: {e}")
        else:
            print(f"   Not found: {lib_path}")

print("\n" + "=" * 70)


