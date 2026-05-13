# Debian AMD FirePro D700 OpenCL Setup & GPU Stress Testing

This guide sets up OpenCL compute support on Debian Linux for the dual AMD FirePro D700 GPUs found in the 2013 Mac Pro.

The goal is to:

* Verify Debian detects the GPUs
* Install OpenCL support
* Install Python dependencies
* Run a GPU stress test using PyOpenCL
* Monitor temperatures and GPU stability

---

# 1. Update Debian

Run:

```bash
sudo apt update && sudo apt upgrade -y
```

---

# 2. Install OpenCL + Development Packages

Install required packages:

```bash
sudo apt install -y \
python3-pip \
python3-dev \
build-essential \
mesa-opencl-icd \
ocl-icd-opencl-dev \
clinfo \
lm-sensors
```

These packages provide:

* OpenCL runtime support
* Python build tools
* GPU detection utilities
* Temperature monitoring tools

---

# 3. Verify GPU Detection

Check if Debian detects the D700 GPUs:

```bash
lspci | grep VGA
```

You should see AMD/Tahiti GPU entries.

Example:

```text
VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] Tahiti XT [FirePro D700]
```

---

# 4. Verify OpenCL Detection

Run:

```bash
clinfo | grep "Device Name"
```

Expected output should show:

```text
Device Name AMD FirePro D700
```

or Tahiti-based devices.

If no OpenCL devices appear:

* Reboot the system
* Verify the GPUs appear in lspci
* Ensure mesa-opencl-icd installed successfully

---

# 5. Install Python Dependencies

Install PyOpenCL and NumPy:

```bash
pip3 install pyopencl numpy
```

---

# 6. Create GPU Stress Test Script

Create the file:

```bash
nano d700_stress.py
```

Paste the following code:

```python
import pyopencl as cl
import numpy as np
import time
import subprocess


def gpu_stats():
    try:
        result = subprocess.check_output(
            "sensors",
            shell=True,
            text=True
        )
        print(result[:1000])
    except:
        pass


platforms = cl.get_platforms()

for p in platforms:
    print("Platform:", p.name)


device = platforms[0].get_devices()[0]

print("Using GPU:", device.name)

ctx = cl.Context([device])
queue = cl.CommandQueue(ctx)

size = 4096


a = np.random.rand(size, size).astype(np.float32)
b = np.random.rand(size, size).astype(np.float32)

mf = cl.mem_flags


a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
result_buf = cl.Buffer(ctx, mf.WRITE_ONLY, a.nbytes)

kernel_code = """
__kernel void matmul(
    __global const float *a,
    __global const float *b,
    __global float *c,
    const int width)
{
    int row = get_global_id(0);
    int col = get_global_id(1);

    float sum = 0.0f;

    for (int k = 0; k < width; k++)
    {
        sum += a[row * width + k] * b[k * width + col];
    }

    c[row * width + col] = sum;
}
"""

program = cl.Program(ctx, kernel_code).build()

print("Starting GPU workload...")

start = time.time()

for i in range(25):

    program.matmul(
        queue,
        (size, size),
        None,
        a_buf,
        b_buf,
        result_buf,
        np.int32(size)
    )

    queue.finish()

    elapsed = time.time() - start

    print(f"Iteration {i+1}/25")
    print(f"Elapsed: {elapsed:.2f}s")

    gpu_stats()

print("Finished.")
```

---

# 7. Run the Stress Test

Run:

```bash
python3 d700_stress.py
```

The script will:

* Allocate large matrices in VRAM
* Run OpenCL matrix multiplication
* Stress GPU compute cores
* Test memory bandwidth
* Monitor stability over time

---

# 8. Monitor Temperatures

In another terminal:

```bash
watch -n 1 sensors
```

If sensors returns no data:

```bash
sudo sensors-detect
```

Then reboot.

---

# 9. Optional OpenCL Device Test

Run Python manually:

```bash
python3
```

Then:

```python
import pyopencl as cl

for p in cl.get_platforms():
    print(p.name)
    for d in p.get_devices():
        print(" ", d.name)
```

This confirms PyOpenCL can see the GPUs.

---

# Notes

The AMD FirePro D700 is based on AMD Tahiti architecture and still provides:

* strong FP32 compute performance
* large memory bandwidth
* workstation-grade thermal design
* good OpenCL support under Linux

These GPUs remain useful for:

* compute experimentation
* OpenCL learning
* rendering workloads
* parallel processing
* Linux GPU testing
* legacy workstation compute
