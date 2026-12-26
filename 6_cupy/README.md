# CuPy version

The vectorized version (`1_vectorized`), moved to the GPU.

**You need an NVIDIA GPU.** If you do not have one, use Google Colab.

## Google Colab

1. Choose *Runtime > Change runtime type*, and select a GPU (for example, T4).
2. Get the repository and go to its root folder:

   ```
   !git clone https://github.com/auralius/parallel-value-iteration
   %cd parallel-value-iteration
   ```

3. Check that CuPy finds the GPU:

   ```
   import cupy as cp
   print(cp.__version__, cp.cuda.runtime.getDeviceCount(), "GPU(s)")
   ```

   If CuPy is missing, install it with `!pip install cupy-cuda12x`, then choose
   *Runtime > Restart session*, and repeat `%cd parallel-value-iteration`.

4. Run a demo:

   ```
   %run ./6_cupy/demo1.py
   ```

NumPy, Matplotlib and Pillow are already installed on Colab.

## Your own computer

1. Install or update the NVIDIA driver, then run `nvidia-smi`. The top lines show the
   newest CUDA version that your driver supports. It must be 12.0 or newer.
2. Install the libraries. With `[ctk]`, you do not need to install the CUDA Toolkit
   separately:

   ```
   pip install numpy matplotlib pillow "cupy-cuda12x[ctk]"
   ```

   Install only **one** CuPy package. For CUDA 13.x there is also `cupy-cuda13x`. See the
   [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html).

3. Run a demo from the root folder of the repository:

   ```
   python ./6_cupy/demo1.py
   ```

## Common problems

**An error about CUDA libraries, such as `libnvrtc`.** Two CuPy packages may be
installed, or the package does not match your CUDA version. Remove all of them,
install one, and restart the session:

```
pip uninstall -y cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x
pip install cupy-cuda12x
```

In a notebook, put `!` in front of each command. On your own computer, use
`"cupy-cuda12x[ctk]"` in the last line.

**Another version runs instead of this one.** Every folder has its own
`path_planner.py`. A notebook loads the first one and keeps using it, without any
warning. **Restart the session before you run a demo from another folder**, for example
when you compare `3_numba` with `6_cupy`.

## Tested with

Google Colab, T4 GPU, Python 3.13, CuPy 14.3.0 (`cupy-cuda12x`), NumPy 2.4.6.
All three demos, with `n = 5` (665 x 665 cells):

| Demo | Map | Time |
|---|---|---|
| `demo1.py` | bugtrap1 | 1.76 s |
| `demo2.py` | maze | 2.35 s |
| `demo3.py` | brick_pattern | 2.12 s |
