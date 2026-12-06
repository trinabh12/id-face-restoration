```markdown
# ID Face Restoration (Pure-CPU GFPGAN Pipeline)

Lightweight, pure-CPU face restoration pipeline built around **GFPGAN (v1.3 / v1.4)** for restoring low-resolution or degraded portraits from ID cards. Designed to run independently of Conda with minimal resource overhead and deterministic CPU benchmarking across constrained hardware profiles.

---

## Project Structure

```text
id-face-restoration/
├── data/
│   ├── input/              # Raw or cropped low-quality ID images (gitignored)
│   └── output/             # Restored outputs and benchmark logs (gitignored)
├── models/                 # Pretrained weights: GFPGANv1.3.pth, GFPGANv1.4.pth (gitignored)
├── src/                    # Core restoration pipeline and CPU tuning utilities
├── tests/                  # Benchmarking scripts and Jupyter notebooks
├── reimg-env/              # Standalone Python 3.11 virtual environment (gitignored)
├── config.yaml             # Model paths, CPU thread limits, and inference settings
├── requirements.txt        # Core dependencies for reimg-env
├── .gitattributes
├── .gitignore
└── README.md

```

> **Note:** Always run scripts and notebooks from the **project root** (`id-face-restoration/`) so relative paths to `config.yaml`, `data/`, `models/`, and `src/` resolve cleanly.

---

## Starter `requirements.txt`

Create `requirements.txt` in the project root:

```text
torch
torchvision
gfpgan
facexlib
opencv-python
pyyaml
psutil
ipykernel

```

*(Install `torch` and `torchvision` from the CPU wheel index `--index-url https://download.pytorch.org/whl/cpu` so you do not pull CUDA binaries.)*

---

## Starter Config (`config.yaml`)

Create `config.yaml` in the project root to centralize model selection, CPU thread counts, and I/O paths:

```yaml
paths:
  input_dir: data/input
  output_dir: data/output
  models_dir: models

models:
  v1_3: models/GFPGANv1.3.pth
  v1_4: models/GFPGANv1.4.pth
  active: v1_4

inference:
  device: cpu
  upscale: 2
  bg_upsampler: null          # Keep null on CPU to avoid full-image upsampling cost
  only_center_face: false     # Set true if ID crop has a single centered portrait
  aligned: false
  weight: 0.5

cpu_profiles:
  default:
    num_threads: 4
    interop_threads: 1
  one_core:
    num_threads: 1
    interop_threads: 1
  two_core_max:
    num_threads: 2
    interop_threads: 1
  active_profile: default

```

---

## Complete Guide: How to Build the Environment From Scratch

This guide covers building `reimg-env` end-to-end—starting even on a machine with **no Python installed**—using Python **3.11.9** (64-bit) without Conda.

### Step 1: Install Python 3.11.9 (If Not Already Installed)

If you already have Python 3.11 available (`py -0`), skip to **Step 2**. Otherwise, on Windows:

1. Download the **64-bit installer for Python 3.11.9** from `python.org` (or run `winget install Python.Python.3.11` in Command Prompt / PowerShell).
2. During installation:
* Check **"Add python.exe to PATH"** and ensure the **`py` launcher** is enabled.
* Complete installation (select **Disable path length limit** at the end if prompted).


3. Open a **new** Windows Command Prompt and verify:
```cmd
python --version
py -0

```


*(If `py -0` shows Python 3.11 while `python` points elsewhere or is missing, use `py -3.11` wherever `python` is used to create the environment.)*

### Step 2: Create and Activate `reimg-env`

From the project root (`C:\Users\mitra\OneDrive\Documents\GitHub\id-face-restoration`):

```cmd
python -m venv reimg-env
reimg-env\Scripts\activate.bat

```

Confirm `(reimg-env)` appears in your prompt and that `python` and `pip` point inside `reimg-env`:

```cmd
python --version
where python
where pip

```

### Step 3: Upgrade `pip` and Install CPU-Only PyTorch

Inside `(reimg-env)`, upgrade `pip` and install the CPU-only PyTorch and TorchVision wheels:

```cmd
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

```

### Step 4: Install GFPGAN and Runtime Dependencies

Install `gfpgan`, `facexlib`, and supporting utilities without pulling in `realesrgan` (keeping background upsampling out of the CPU path):

```cmd
python -m pip install gfpgan facexlib opencv-python pyyaml psutil ipykernel

```

*(If `gfpgan` metadata triggers an unwanted `basicsr` or `tb-nightly` build/install step, install `python -m pip install gfpgan --no-deps` first, then install `facexlib opencv-python pyyaml psutil ipykernel`.)*

### Step 5: Patch `basicsr` for Modern `torchvision`

Older `basicsr` versions import `rgb_to_grayscale` from `torchvision.transforms.functional_tensor`, which was removed in newer `torchvision` releases. Patch `basicsr/data/degradations.py` inside `reimg-env`:

```cmd
python -c "import importlib.util, pathlib; spec = importlib.util.find_spec('basicsr'); assert spec and spec.origin; p = pathlib.Path(spec.origin).parent / 'data' / 'degradations.py'; txt = p.read_text(encoding='utf-8'); old = 'from torchvision.transforms.functional_tensor import rgb_to_grayscale'; new = 'try:\n    from torchvision.transforms.functional_tensor import rgb_to_grayscale\nexcept ImportError:\n    from torchvision.transforms.functional import rgb_to_grayscale'; assert old in txt; p.write_text(txt.replace(old, new, 1), encoding='utf-8'); print('Patched:', p)"

```

### Step 6: Register the Jupyter Kernel and Verify Pure-CPU Execution

Register `reimg-env` so notebooks in `tests/` can select it without Conda:

```cmd
python -m ipykernel install --user --name=reimg-env --display-name="Python (reimg-env)"

```

Run a full verification check:

```cmd
python -c "import sys, torch, cv2, facexlib; from gfpgan import GFPGANer; print('Python:', sys.version.split()[0], '| Env root:', sys.prefix, '| CPU only:', not torch.cuda.is_available())"

```

Expected output confirms Python `3.11.9`, your `reimg-env` path, and `CPU only: True`.

---

## Running Without Activation

You do not need to activate `reimg-env` or use Conda to run scripts or tests—invoke `reimg-env\Scripts\python.exe` directly from the project root:

```cmd
reimg-env\Scripts\python.exe -m tests.<test_module>

```

For `.ipynb` notebooks inside `tests/`, choose **`Python (reimg-env)`** from the kernel picker.

---

## CPU Optimization & Benchmarking Notes

* **Keep `bg_upsampler: null`:** Full-image background upsampling adds substantial CPU time and RAM overhead; focus compute on detected/cropped ID faces.
* **Test Constrained CPU Profiles:** Use `config.yaml` (and `torch.set_num_threads` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS`) to benchmark `1core`, `2core_max`, and multi-core baselines.
* **Offline Model Weights:** Place `GFPGANv1.3.pth` and `GFPGANv1.4.pth` inside `models/` so runs stay reproducible and offline-ready.

---

## Recommended `.gitignore`

```gitignore
reimg-env/
models/*.pth
data/input/*
data/output/*
!data/input/.gitkeep
!data/output/.gitkeep
__pycache__/
*.pyc
.ipynb_checkpoints/

```

```

<FollowUp label="Want a starter test script in tests/ using config.yaml?" query="Create a starter test script in tests/ that reads config.yaml, loads images from data/input/, runs GFPGAN v1.3 and v1.4 on CPU, logs timing and memory, and saves outputs under data/output/."/>

```