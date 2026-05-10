import sys
import traceback

def test_tf():
    try:
        import tensorflow as tf
        print(f"TF version: {getattr(tf, '__version__', 'Missing')}")
        print(f"TF file: {getattr(tf, '__file__', 'Missing')}")
        print(f"TF config: {getattr(tf, 'config', 'Missing')}")
    except Exception as e:
        print(f"TF Failed: {e}")
        traceback.print_exc()

def test_torch():
    try:
        import torch
        print(f"Torch version: {getattr(torch, '__version__', 'Missing')}")
        print(f"Torch file: {getattr(torch, '__file__', 'Missing')}")
        print(f"Torch CUDA: {torch.cuda.is_available() if hasattr(torch, 'cuda') else 'Missing'}")
    except Exception as e:
        print(f"Torch Failed: {e}")
        traceback.print_exc()

print("--- Testing TF ---")
test_tf()
print("\n--- Testing Torch ---")
test_torch()
