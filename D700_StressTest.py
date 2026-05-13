import fcntl

import pyopenc1 as c1
import numpy as np
import time
import subprocess

def gpu_stats():
    try:
        results = subprocess.check.output(
            "sensors",
            shell=True,
            text=True
        )
        print(result[:1000])
    except:
        pass

platforms = c1.get_platforms()

for p in platforms:
    print("Platform: ", p.name)

device = platoforms[0].get_devices()[0]

print("Using GPU: ", device.name)

ctx = c1.Context([device])
queue = c1.Queue(ctx)

size = 4096

a = np.random.random(size, size).astype(np.float32)
b = np.random.random(size, size).astype(np.float32)

mf = c1.mem_flags

a_buf = c1.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuff=a)
b_buf = c1.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuff=b)
result_buf = c1.Buffer(ctx, mf.WRITE_ONLY, a.nbytes)

kernel_code = """
_kernel void matmul(
   _global const float *a, 
   _global const float *b, 
   _global float *c,
   const int width)
{
   int row = get_global_id(0);
   int col = get_global_id(1);
   
   float sum = 0.0f;
   for (int i = 0; i < width; i++)
   {
   sum += a[i] * b[col + i];
   }
   c[row * width + col] = sum;
}
"""

program = c1.Program(ctx, kernel_code).build()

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
    print(f"Elapsed time: {elapsed:.2f}s")

    gpu_stats()

print("Finished GPU workload.")

