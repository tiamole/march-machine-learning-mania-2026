#!/bin/bash
# Quick environment check for Sapelo2
module load PyTorch-Geometric/2.1.0-foss-2022a-PyTorch-1.12.0 2>&1 | tail -2
echo "=== PyG 2.1.0 env ==="
python3 -c "import torch; print('torch:', torch.__version__)" 2>&1
python3 -c "import torch_geometric; print('pyg:', torch_geometric.__version__)" 2>&1
python3 -c "import pandas; print('pandas:', pandas.__version__)" 2>&1
python3 -c "import sklearn; print('sklearn:', sklearn.__version__)" 2>&1
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1
python3 -c "import scipy; print('scipy:', scipy.__version__)" 2>&1
echo "=== Checking newer PyTorch ==="
module purge 2>/dev/null
module load PyTorch-bundle/2.1.2-foss-2023a-CUDA-12.1.1 2>&1 | tail -2
python3 -c "import torch; print('torch:', torch.__version__)" 2>&1
python3 -c "import pandas; print('pandas:', pandas.__version__)" 2>&1
python3 -c "import sklearn; print('sklearn:', sklearn.__version__)" 2>&1
python3 -c "import torch_geometric; print('pyg:', torch_geometric.__version__)" 2>&1 || echo "NO pyg in bundle"
echo "=== DONE ==="
