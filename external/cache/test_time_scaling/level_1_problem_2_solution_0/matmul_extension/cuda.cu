#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <torch/extension.h>
#include <cuda_runtime.h>

// CUDA kernel for matrix multiplication C = A * B
// Each thread computes one element of C. This is a basic, direct implementation.
// For optimal performance with large matrices, more advanced techniques like
// shared memory tiling, vectorization, and specialized memory access patterns
// (e.g., using __ldg for global memory reads) would be necessary.
__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Calculate the row and column of the output matrix C that this thread is responsible for
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we don't access out-of-range memory
    if (row < M && col < N) {
        float sum = 0.0f;
        // Compute the dot product of the 'row' from A and the 'col' from B
        // A is M x K, B is K x N, C is M x N
        // A[row, k] is A[row * K + k]
        // B[k, col] is B[k * N + col]
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// C++ wrapper function to launch the CUDA kernel from PyTorch
torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    // Input validation:
    // Ensure inputs are on CUDA, are float32, and are 2D.
    TORCH_CHECK(A.is_cuda(), "Input tensor A must be on CUDA.");
    TORCH_CHECK(B.is_cuda(), "Input tensor B must be on CUDA.");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "Input tensor A must be float32.");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "Input tensor B must be float32.");
    TORCH_CHECK(A.dim() == 2, "Input tensor A must be 2D.");
    TORCH_CHECK(B.dim() == 2, "Input tensor B must be 2D.");
    // Ensure tensors are contiguous for simple pointer arithmetic in kernel
    TORCH_CHECK(A.is_contiguous(), "Input tensor A must be contiguous.");
    TORCH_CHECK(B.is_contiguous(), "Input tensor B must be contiguous.");

    // Get dimensions
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    // Validate matrix compatibility for multiplication
    TORCH_CHECK(K == B.size(0), "Matrix A and B dimensions are not compatible for multiplication: A.size(1) != B.size(0).");

    // Create the output tensor C on the same device and with the same dtype as inputs
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for the CUDA kernel launch.
    // Using 2D blocks and 2D grids is natural for matrix operations.
    // These block sizes are heuristic; optimal values can vary by GPU and matrix size.
    const int BLOCK_SIZE_X = 32; // Threads per block in X dimension (for columns of C)
    const int BLOCK_SIZE_Y = 32; // Threads per block in Y dimension (for rows of C)

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X direction (to cover all N columns)
        (M + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y direction (to cover all M rows)
    );

    // Launch the CUDA kernel
    matmul_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(), // Pointer to data of tensor A
        B.data_ptr<float>(), // Pointer to data of tensor B
        C.data_ptr<float>(), // Pointer to data of output tensor C
        M, K, N              // Dimensions of the matrices
    );

    return C;
}
