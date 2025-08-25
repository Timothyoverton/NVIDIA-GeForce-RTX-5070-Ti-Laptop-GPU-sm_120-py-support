# RTX 5070 Ti PyTorch Setup Guide (sm_120 Support)

🎯 **Successfully running PyTorch on NVIDIA RTX 5070 Ti with sm_120 compute capability**

## Problem Summary

The NVIDIA RTX 5070 Ti (Blackwell architecture) introduces **sm_120 compute capability**, which is not supported by standard PyTorch releases. This causes the following error:

```
NVIDIA GeForce RTX 5070 Ti with CUDA capability sm_120 is not compatible with the current PyTorch installation.
The current PyTorch install supports CUDA capabilities sm_50 sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_90.
```

## ✅ Solution: PyTorch Nightly with CUDA 12.8

### Requirements
- **OS**: Windows 11 (tested), should work on Linux too
- **Python**: 3.10 or 3.11
- **GPU**: RTX 5070 Ti / RTX 5080 / RTX 5090 (sm_120 compute capability)
- **NVIDIA Driver**: 580.88+ (supports CUDA 13.0)
- **CUDA Toolkit**: 12.6+ installed locally (for development)

### Installation Steps

#### 1. Install CUDA Toolkit 12.6+
Download and install from: https://developer.nvidia.com/cuda-12-6-3-download-archive

Choose:
- Operating System: Windows
- Architecture: x86_64
- Version: 11 (Windows 11) 
- Installer Type: exe (local) - recommended

#### 2. Verify CUDA Installation
```bash
# Check NVIDIA driver and CUDA runtime
nvidia-smi

# Check CUDA toolkit (after installation)
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe" --version
```

Expected output:
```
CUDA Version: 13.0  (from nvidia-smi)
Cuda compilation tools, release 12.6, V12.6.85 (from nvcc)
```

#### 3. Uninstall Existing PyTorch
```bash
pip uninstall torch torchvision -y
```

#### 4. Install PyTorch Nightly cu128
```bash
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

**Important**: Use `cu128` (CUDA 12.8), not `cu124` (CUDA 12.4). Only cu128 has sm_120 support.

**Download size**: ~3GB (be patient!)

#### 5. Verify GPU Detection
```python
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available()) 
print('CUDA version:', torch.version.cuda)
print('GPU device:', torch.cuda.get_device_name(0))
print('GPU count:', torch.cuda.device_count())
```

Expected output:
```
PyTorch version: 2.9.0.dev20250825+cu128
CUDA available: True
CUDA version: 12.8
GPU device: NVIDIA GeForce RTX 5070 Ti Laptop GPU
GPU count: 1
```

## 🧪 Test Your Installation

Use the included `test_gpu_tft.py` script to verify GPU training works:

```bash
python test_gpu_tft.py
```

You should see:
- No compatibility warnings
- GPU memory usage reported  
- Successful training completion
- Loss decreasing over epochs

## 🔍 How We Solved This

### Research Process
1. **Initial Problem**: Standard PyTorch builds don't support sm_120
2. **Framework Testing**: Tried PyTorch, JAX, TensorFlow - all failed with standard releases
3. **CUDA Toolkit Upgrade**: Installed CUDA 12.6 - helped with tools but frameworks still incompatible
4. **Web Research**: Found community discussions about RTX 50-series compatibility issues
5. **Key Discovery**: PyTorch nightly builds with cu128 include sm_120 support

### Critical References Used

#### Web Search Results
- **PyTorch Forums**: Multiple threads about RTX 5070 Ti sm_120 issues
  - "Pytorch support for sm120 - deployment" 
  - "NVIDIA RTX 5070 with CUDA 12.8 (sm_120) Window 11 Error"
  - "RTX 5070 Ti (Blackwell) + PyTorch Nightly + Triton" discussions

- **GitHub Issues**: Community reports across multiple projects
  - ComfyUI Issue #7127 - RTX 5070 Ti compatibility
  - Stable Diffusion WebUI Issue #16884
  - 3D Slicer Community discussions

- **Community Solutions**: 
  - Medium article: "Complete guide for Nvidia RTX 5070 TI on Linux with PyTorch"
  - Custom builds: GitHub repo "torch-rtx50xx-cu128" (Linux-specific)

#### Key Insight
The breakthrough was discovering that **cu128** (CUDA 12.8) nightly builds specifically include Blackwell architecture support, while cu124 and stable releases do not.

### Technical Details
- **Architecture**: RTX 5070 Ti uses Blackwell architecture with sm_120 compute capability
- **CUDA Support**: Requires CUDA 12.8+ for sm_120 kernels
- **PyTorch Build**: Only nightly builds from August 2025+ include sm_120 support
- **File Size**: Large download (~3GB) due to comprehensive CUDA library inclusion

## 🚀 What's Working Now

✅ **Full PyTorch GPU Support**
- Tensor operations on GPU
- Neural network training 
- CUDA memory management
- Multi-head attention (tested with Transformer models)
- Automatic mixed precision (should work)

✅ **Tested Components**  
- Custom Temporal Fusion Transformer implementation
- Synthetic time series data generation
- Multi-epoch training with loss tracking
- GPU memory monitoring
- Inference testing

## ⚠️ Important Notes

### Version Dependency
- **Critical**: Must use cu128, not cu124 or cu121
- **Nightly builds only**: Stable releases don't support sm_120 yet
- **Future updates**: Once stable PyTorch includes sm_120, switch back to stable

### Installation Size
- PyTorch nightly cu128: ~3GB download
- Total disk space: ~8GB after installation
- Download time: 5-15 minutes depending on connection

### Compatibility
- **Windows**: Tested and working
- **Linux**: Should work with same cu128 nightly approach  
- **macOS**: N/A (no NVIDIA GPU support)

### Alternative Frameworks
- **JAX**: Currently no sm_120 support (tested)
- **TensorFlow**: Currently no sm_120 support (tested)
- **PyTorch**: ✅ Working with cu128 nightly

## 🔄 Setting Up Another System

For identical hardware (RTX 5070 Ti):

1. **Fast Setup** (if CUDA toolkit already installed):
```bash
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
```

2. **Complete Setup** (new system):
   - Follow all steps in "Installation Steps" above
   - Use same CUDA Toolkit 12.6+
   - Use same PyTorch nightly cu128 command

3. **Verification**:
   - Run the Python verification script
   - Test with included `test_gpu_tft.py`
   - Confirm no compatibility warnings

## 📚 Additional Resources

- **NVIDIA CUDA Toolkit**: https://developer.nvidia.com/cuda-toolkit-archive
- **PyTorch Nightly**: https://pytorch.org/get-started/locally/ (select nightly, cu128)
- **RTX 5070 Ti Specs**: 12GB GDDR7, 8960 CUDA cores, sm_120 compute capability

## 🎯 Success Metrics

After successful installation:
- `torch.cuda.is_available()` returns `True`
- No sm_120 compatibility warnings
- GPU training runs without errors
- GPU memory monitoring shows usage
- Training loss decreases normally

## 👥 Credits

Solution developed through systematic troubleshooting and community research:
- PyTorch community forum discussions
- GitHub issue threads across multiple projects  
- NVIDIA CUDA documentation
- Community custom build projects

**Key breakthrough**: Discovering that cu128 nightly builds specifically support Blackwell sm_120, while older CUDA versions do not.

---

*Last updated: August 25, 2025*  
*PyTorch version tested: 2.9.0.dev20250825+cu128*  
*Hardware tested: NVIDIA GeForce RTX 5070 Ti Laptop GPU*