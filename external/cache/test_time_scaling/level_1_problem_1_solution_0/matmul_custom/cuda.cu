#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <iostream> // Required for std::cerr for error logging

// Define the tile size. This must be a compile-time constant for shared memory allocation.
// A common choice for TILE_SIZE is 16, 32, or 64. 32 is used here for demonstration.
#define TILE_SIZE 32

__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int N) {
    // Block index (identifies which block of the output matrix C this thread block computes)
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Thread index within the block (identifies which element within the output block this thread computes)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Global row and column indices for the current thread's output element C[row, col]
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    // Accumulator for the C[row, col] element. Initialize to zero.
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B.
    // Each thread block will load a TILE_SIZE x TILE_SIZE block of A and B into shared memory.
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    // Loop over tiles along the K dimension (the inner product sum dimension).
    // `num_tiles` determines how many TILE_SIZE-sized blocks we need to iterate through
    // to cover the full N dimension. Equivalent to ceil(N / TILE_SIZE).
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;

    for (int t = 0; t < num_tiles; ++t) {
        // Each thread loads one element from global memory into shared memory.
        // For sA, thread (tx, ty) loads A[row, t*TILE_SIZE + tx] into sA[ty][tx].
        // For sB, thread (tx, ty) loads B[t*TILE_SIZE + ty, col] into sB[ty][tx].

        int A_global_col_idx = t * TILE_SIZE + tx; // Column index in A for the current tile
        int B_global_row_idx = t * TILE_SIZE + ty; // Row index in B for the current tile

        // Handle out-of-bounds accesses by zero-padding in shared memory.
        // This is important if N is not a multiple of TILE_SIZE.
        if (row < N && A_global_col_idx < N) {
            sA[ty][tx] = A[row * N + A_global_col_idx];
        } else {
            sA[ty][tx] = 0.0f;
        }

        if (B_global_row_idx < N && col < N) {
            sB[ty][tx] = B[B_global_row_idx * N + col];
        } else {
            sB[ty][tx] = 0.0f;
        }

        // Synchronize threads to ensure all tiles are loaded into shared memory
        // before any thread starts computing with them.
        __syncthreads();

        // Perform computation on the shared memory tiles.
        // Each thread calculates a partial sum for its Cvalue.
        for (int k = 0; k < TILE_SIZE; ++k) {
            Cvalue += sA[ty][k] * sB[k][tx];
        }

        // Synchronize threads again to ensure all reads from shared memory are complete
        // before the next iteration loads new data into shared memory.
        __syncthreads();
    }

    // Write the accumulated result to global memory.
    // Check bounds to avoid writing out-of-bounds if N is not a multiple of TILE_SIZE.
    if (row < N && col < N) {
        C[row * N + col] = Cvalue;
    }
}

// Wrapper function to expose the CUDA kernel to PyTorch
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    // Input validation checks
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Input matrices must be 2D.");
    TORCH_CHECK(A.size(1) == B.size(0), "Inner dimensions must match for matmul.");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "Inputs must be contiguous.");
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors.");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32, "Inputs must be float32.");

    // Assuming square matrices N x N as per the problem description.
    int N = A.size(0);
    TORCH_CHECK(A.size(0) == N && A.size(1) == N && B.size(0) == N && B.size(1) == N, "Matrices must be square N x N.");

    // Create the output tensor C with the same data type and device as A.
    auto C = torch::empty({N, N}, A.options());

    // Define grid and block dimensions for the kernel launch.
    // The block size is TILE_SIZE x TILE_SIZE.
    dim3 block_size(TILE_SIZE, TILE_SIZE);
    // The grid size is (N/TILE_SIZE) x (N/TILE_SIZE) blocks.
    // Use ceil division to ensure all elements are covered if N is not a multiple of TILE_SIZE.
    dim3 grid_size((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);

    // Launch the CUDA kernel.
    matmul_tiled_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), // Pointer to the data of tensor A
        B.data_ptr<float>(), // Pointer to the data of tensor B
        C.data_ptr<float>(), // Pointer to the data of tensor C (output)
        N                    // Dimension N
    );

    // Check for any CUDA errors that might have occurred during kernel execution.
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error in matmul_cuda: " << cudaGetErrorString(err) << std::endl;
        // Use AT_ERROR for proper PyTorch exception handling in C++ extensions.
        AT_ERROR("CUDA error: ", cudaGetErrorString(err));
    }

    return C;
}
