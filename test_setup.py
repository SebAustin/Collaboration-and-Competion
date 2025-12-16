#!/usr/bin/env python
"""
Test script to verify the environment is set up correctly.
"""

import sys
print("Python version:", sys.version)
print()

# Test imports
print("Testing imports...")
try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
except ImportError as e:
    print(f"✗ PyTorch: {e}")

try:
    import numpy as np
    print(f"✓ NumPy {np.__version__}")
except ImportError as e:
    print(f"✗ NumPy: {e}")

try:
    import matplotlib
    print(f"✓ Matplotlib {matplotlib.__version__}")
except ImportError as e:
    print(f"✗ Matplotlib: {e}")

try:
    from unityagents import UnityEnvironment
    print(f"✓ Unity ML-Agents (unityagents) installed")
except ImportError as e:
    print(f"✗ Unity ML-Agents: {e}")

try:
    import pandas as pd
    print(f"✓ Pandas {pd.__version__}")
except ImportError as e:
    print(f"✗ Pandas: {e}")

try:
    import scipy
    print(f"✓ SciPy {scipy.__version__}")
except ImportError as e:
    print(f"✗ SciPy: {e}")

print()
print("Testing PyTorch device availability...")
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print("MPS (Apple Silicon) is available")

print()
print("Checking for Tennis.app...")
import os
if os.path.exists("Tennis.app"):
    print("✓ Tennis.app found")
else:
    print("✗ Tennis.app not found")

print()
print("Setup verification complete!")

