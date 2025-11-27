#!/usr/bin/env python3
"""
GPU/CUDA Diagnostic Test Script
Run with: uv run python test_gpu.py
"""

import sys

def main():
    print("=" * 60)
    print("GPU/CUDA DIAGNOSTIC TEST")
    print("=" * 60)
    
    # Check if torch is installed
    try:
        import torch
    except ImportError:
        print("\n❌ PyTorch is not installed!")
        print("Install with: uv pip install torch --index-url https://download.pytorch.org/whl/cu124")
        sys.exit(1)
    
    # Basic info
    print(f"\nPyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"CUDA Built With: {torch.version.cuda}")
    
    # cuDNN info
    print(f"cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"cuDNN Enabled: {torch.backends.cudnn.enabled}")
    
    if not torch.cuda.is_available():
        print("\n" + "=" * 60)
        print("❌ CUDA IS NOT AVAILABLE")
        print("=" * 60)
        print("\nPossible causes:")
        print("  1. PyTorch installed without CUDA support")
        print("  2. NVIDIA drivers not installed or outdated")
        print("  3. CUDA toolkit version mismatch")
        print("\nTry reinstalling PyTorch with CUDA:")
        print("  uv pip uninstall torch")
        print("  uv pip install torch --index-url https://download.pytorch.org/whl/cu124")
        sys.exit(1)
    
    # GPU Information
    print("\n" + "-" * 60)
    print("GPU INFORMATION")
    print("-" * 60)
    
    gpu_count = torch.cuda.device_count()
    print(f"GPU Count: {gpu_count}")
    print(f"Current GPU Index: {torch.cuda.current_device()}")
    
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"\n[GPU {i}] {props.name}")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Total Memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"  Multi-Processor Count: {props.multi_processor_count}")
    
    # Test tensor operations
    print("\n" + "-" * 60)
    print("GPU TENSOR OPERATIONS TEST")
    print("-" * 60)
    
    try:
        # Test 1: Create tensor on GPU
        print("\n1. Creating tensor on GPU...", end=" ")
        x = torch.randn(1000, 1000, device='cuda')
        print(f"✅ PASSED (shape: {x.shape}, device: {x.device})")
        
        # Test 2: Matrix multiplication
        print("2. Matrix multiplication...", end=" ")
        y = torch.randn(1000, 1000, device='cuda')
        z = torch.matmul(x, y)
        torch.cuda.synchronize()
        print(f"✅ PASSED (result shape: {z.shape})")
        
        # Test 3: GPU to CPU transfer
        print("3. GPU to CPU transfer...", end=" ")
        z_cpu = z.cpu()
        print(f"✅ PASSED (device: {z_cpu.device})")
        
        # Test 4: Neural network forward pass
        print("4. Neural network forward pass...", end=" ")
        model = torch.nn.Sequential(
            torch.nn.Linear(1000, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 10)
        ).cuda()
        input_tensor = torch.randn(32, 1000, device='cuda')
        output = model(input_tensor)
        torch.cuda.synchronize()
        print(f"✅ PASSED (output shape: {output.shape})")
        
        # Test 5: Backward pass (gradient computation)
        print("5. Backward pass (gradients)...", end=" ")
        loss = output.sum()
        loss.backward()
        torch.cuda.synchronize()
        print("✅ PASSED")
        
    except Exception as e:
        print(f"❌ FAILED: {e}")
        sys.exit(1)
    
    # Memory usage
    print("\n" + "-" * 60)
    print("GPU MEMORY USAGE")
    print("-" * 60)
    print(f"Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print(f"Memory Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")
    print(f"Max Memory Allocated: {torch.cuda.max_memory_allocated(0) / 1024**2:.2f} MB")
    
    # Benchmark (optional)
    print("\n" + "-" * 60)
    print("QUICK BENCHMARK")
    print("-" * 60)
    
    import time
    
    # Clear cache
    torch.cuda.empty_cache()
    
    sizes = [(2000, 2000), (5000, 5000), (10000, 10000)]
    
    for h, w in sizes:
        try:
            x = torch.randn(h, w, device='cuda')
            torch.cuda.synchronize()
            
            # Warm up
            _ = torch.matmul(x, x)
            torch.cuda.synchronize()
            
            # Benchmark
            start = time.perf_counter()
            for _ in range(10):
                _ = torch.matmul(x, x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            
            gflops = (2 * h * w * w * 10) / elapsed / 1e9
            print(f"{h}x{w} matmul (10 iters): {elapsed:.3f}s ({gflops:.1f} GFLOPS)")
            
            del x
            torch.cuda.empty_cache()
            
        except RuntimeError as e:
            print(f"{h}x{w}: Skipped (not enough memory)")
    
    # Final summary
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED - GPU IS WORKING CORRECTLY!")
    print("=" * 60)
    print(f"\nYour {torch.cuda.get_device_name(0)} is ready for deep learning.")


if __name__ == "__main__":
    main()