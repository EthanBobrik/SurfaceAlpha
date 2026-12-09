# macOS: torch, scikit-learn and LightGBM / XGBoost each bring their own copy of the OpenMP
# runtime. With more than one of them running threads in the same process, a threaded torch
# CPU operation can crash the interpreter (segmentation fault). One OpenMP thread avoids it.
# The heavy work is not affected: models run on the GPU (MPS) and numpy uses its own BLAS threads.
# Set OMP_NUM_THREADS yourself to override.
import os as _os
import sys as _sys

if _sys.platform == "darwin" and "OMP_NUM_THREADS" not in _os.environ:
    _os.environ["OMP_NUM_THREADS"] = "1"
    if "torch" in _sys.modules:          # torch read the variable when it was imported: tell it directly
        _sys.modules["torch"].set_num_threads(1)
