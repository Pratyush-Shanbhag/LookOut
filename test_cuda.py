#!/usr/bin/env python
"""Simple CUDA diagnostic script"""

import torch
import sys

print("=" * 60)
print("CUDA Diagnostic Check")
print("=" * 60)

print(f"\n1. PyTorch Version: {torch.__version__}")
print(f"2. PyTorch Location: {torch.__file__}")

print(f"\n3. CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"4. CUDA Version: {torch.version.cuda}")
    print(f"5. cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"6. Number of GPUs: {torch.cuda.device_count()}")
    print(f"7. GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"8. GPU Capability: {torch.cuda.get_device_capability(0)}")
    
    # Test creating a tensor on GPU
    try:
        x = torch.randn(2, 3).cuda()
        print(f"9. Test Tensor Device: {x.device}")
        print("\n✅ SUCCESS: CUDA is fully functional!")
    except Exception as e:
        print(f"\n❌ ERROR creating tensor on GPU: {e}")
else:
    print("\n❌ CUDA is NOT available")
    print("\nChecking PyTorch build configuration...")
    print(f"   - torch.version.cuda exists: {hasattr(torch.version, 'cuda')}")
    if hasattr(torch.version, 'cuda'):
        print(f"   - torch.version.cuda value: {torch.version.cuda}")
    
    # Check if this is a CPU-only build
    try:
        import torch.version
        if not hasattr(torch.version, 'cuda') or torch.version.cuda is None:
            print("\n⚠️  This appears to be a CPU-only PyTorch build!")
            print("   You need to install PyTorch with CUDA support.")
    except:
        pass

print("\n" + "=" * 60)


