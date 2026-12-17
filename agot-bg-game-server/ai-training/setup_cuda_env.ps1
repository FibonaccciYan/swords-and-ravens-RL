$ErrorActionPreference = "Stop"

$EnvName = "agot-rl"
$PreferredPython = "D:\miniconda3\envs\$EnvName\python.exe"

function Resolve-CondaCommand {
    $cmd = Get-Command conda -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    foreach ($candidate in @(
        "D:\miniconda3\Scripts\conda.exe",
        "D:\miniconda3\condabin\conda.bat"
    )) {
        if (Test-Path $candidate) {
            return $candidate
        }
    }
    throw "Could not find 'conda' in PATH or D:\miniconda3\. Please install Miniconda/Anaconda or add conda to PATH."
}

$CondaCmd = Resolve-CondaCommand
Write-Host "[AGoT Setup] Using conda: $CondaCmd"

if (Test-Path $PreferredPython) {
    Write-Host "[AGoT Setup] Conda env '$EnvName' already exists at $PreferredPython"
} else {
    Write-Host "[AGoT Setup] Creating conda env '$EnvName' with Python 3.11..."
    & $CondaCmd create -n $EnvName python=3.11 -y
    if ($LASTEXITCODE -ne 0) {
        throw "conda create failed with exit code $LASTEXITCODE"
    }
}

$PythonExe = $PreferredPython
if (-not (Test-Path $PythonExe)) {
    $PythonExe = (& $CondaCmd run -n $EnvName python -c "import sys; print(sys.executable)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PythonExe)) {
        throw "Could not locate python.exe inside conda env '$EnvName'"
    }
}
Write-Host "[AGoT Setup] Target Python: $PythonExe"

Write-Host "[AGoT Setup] Upgrading pip..."
& $PythonExe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "pip upgrade failed with exit code $LASTEXITCODE"
}

Write-Host "[AGoT Setup] Installing PyTorch with CUDA 12.4..."
& $PythonExe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch cu124 installation failed with exit code $LASTEXITCODE"
}

Write-Host "[AGoT Setup] Installing numpy..."
& $PythonExe -m pip install numpy
if ($LASTEXITCODE -ne 0) {
    throw "numpy installation failed with exit code $LASTEXITCODE"
}

Write-Host "[AGoT Setup] Running CUDA verification check..."
$VerifyCode = @"
import sys
import numpy as np
import torch

print(f"Python       : {sys.version.split()[0]}")
print(f"NumPy        : {np.__version__}")
print(f"PyTorch      : {torch.__version__}")
print(f"CUDA Built   : {torch.version.cuda}")
print(f"CUDA Avail   : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is NOT available! Check NVIDIA driver / cu124 wheel compatibility.")

dev_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU Device 0 : {dev_name} ({vram_gb:.2f} GB VRAM)")

a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
c = a @ b
torch.cuda.synchronize()
print(f"CUDA Matmul  : OK (sum={float(c.sum().item()):.2f})")
"@

$VerifyCode | & $PythonExe -
if ($LASTEXITCODE -ne 0) {
    throw "CUDA verification failed with exit code $LASTEXITCODE"
}

Write-Host "[AGoT Setup] Environment '$EnvName' is ready for RTX 4070 Ti training!"
