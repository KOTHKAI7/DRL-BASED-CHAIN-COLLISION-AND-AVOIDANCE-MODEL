import ctypes
import os
import sys

lib_dir = r"C:\Users\Asus\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\site-packages\torch\lib"
print(f"Lib Dir: {lib_dir}")

if not os.path.exists(lib_dir):
    print("Lib dir does not exist!")
    sys.exit(1)

# Add to DLL directory to ensure dependent DLLs can load each other
os.add_dll_directory(lib_dir)

def load_dll(name):
    path = os.path.join(lib_dir, name)
    print(f"Loading {name}...")
    try:
        # Load with LoadLibraryEx flags to enable loading from same directory
        # CDLL uses ctypes.WinDLL internally on Windows or standard CDLL.
        # Let's try standard ctypes.CDLL first.
        ctypes.CDLL(path)
        print(f"  SUCCESS")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

# Order of likely dependency
# c10 -> torch_cpu -> torch_cuda (if applicable) -> torch -> shm
dlls = ["c10.dll", "torch_cpu.dll", "torch.dll", "shm.dll"]
for dll in dlls:
    load_dll(dll)
