import os
import sys

# Add torch\lib to DLL search path
dll_path = r"C:\Users\Asus\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\site-packages\torch\lib"
print(f"Adding DLL directory: {dll_path}")
if os.path.exists(dll_path):
    os.add_dll_directory(dll_path)
else:
    print("DLL path does not exist!")

try:
    import torch
    print(f"Torch loaded! Version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
except Exception as e:
    print(f"Failed to load torch: {e}")
    import traceback
    traceback.print_exc()
