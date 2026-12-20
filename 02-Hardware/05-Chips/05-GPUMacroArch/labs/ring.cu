// nvcc -std=c++17 -arch=sm_90 ring.cu -o ring && ./ring
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
namespace cg = cooperative_groups;

__global__ void __cluster_dims__(4, 1, 1) ring(int* out) {
    __shared__ int smem[1];
    auto cluster = cg::this_cluster();
    int rank = cluster.block_rank();
    if (threadIdx.x == 0) smem[0] = rank;
    cluster.sync();
    int peer = (rank + 1) % cluster.num_blocks();
    int* remote = cluster.map_shared_rank(smem, peer);
    if (threadIdx.x == 0) out[blockIdx.x] = remote[0];
    cluster.sync();
}

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n", #call, cudaGetErrorString(err)); return 1; } } while (0)
int main() {
    int *dev, host[8];
    CHECK(cudaMalloc(&dev,sizeof host));
    ring<<<8,128>>>(dev);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(host,dev,sizeof host,cudaMemcpyDeviceToHost));
    CHECK(cudaFree(dev));
    for (int i=0;i<8;++i) {
        std::printf("%d ",host[i]);
        if (host[i]!=(i+1)%4) return 1;
    }
    std::puts("OK");
}
