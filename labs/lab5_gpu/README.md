# Lab 5: value iteration on a GPU

**Goal:** write the sweep as one operation, run it on a GPU, and find out when the
GPU is worth using.

## Tasks

1. Complete `sweep_minpool` in `minpool.py`. It is one line.
2. Complete `solve_minpool`.
3. Run `python run.py` on your own computer first. Without a GPU it runs the same
   code on the CPU, so you can check that it is correct.
4. Run it on a GPU.

## Using Google Colab

Choose a GPU under *Runtime > Change runtime type*. Upload the repository as a zip
file, including `maps` and `labs`, then run these in cells:

```
!unzip -q YOUR_FILE.zip
%cd YOUR_FOLDER/labs/lab5_gpu
!python run.py
```

If the output says "No GPU found", you have not measured a GPU.

## Questions

1. Explain why one sweep is the same as adding `T` and then taking the minimum of
   every 3 x 3 window.
2. For which map sizes does the GPU beat the best CPU version? Why does size matter?
3. What changes when you check for convergence every 1, 10 or 50 sweeps? What do you
   gain, and what do you lose?
4. Why is `T` copied to the GPU once, and not in every sweep?
5. A CNN pooling layer usually takes the maximum. How could you compute min-pooling
   if you only had max-pooling?
