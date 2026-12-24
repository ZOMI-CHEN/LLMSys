// CUDA 12.6 example: nvcc -O2 peer.cu -o peer && ./peer 0 1
// Functional test only. Peer access may use PCIe. Inspect nvidia-smi topo -m.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(cudaError_t rc, const char* expr) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", expr, cudaGetErrorString(rc));
        std::exit(1);
    }
}
#define CUDA(call) check((call), #call)

__global__ void read_peer_4kb(const float* peer_b, float* local_a) {
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        local_a[i] = peer_b[i];
    }
}

int main(int argc, char** argv) {
    const int a = argc > 1 ? std::atoi(argv[1]) : 0;
    const int b = argc > 2 ? std::atoi(argv[2]) : 1;
    int n = 0, ok = 0;
    CUDA(cudaGetDeviceCount(&n));
    if (a < 0 || b < 0 || a == b || a >= n || b >= n) {
        std::fprintf(stderr, "Choose two distinct visible devices (count %d).\n", n);
        return 2;
    }
    CUDA(cudaDeviceCanAccessPeer(&ok, a, b));
    if (!ok) {
        std::fprintf(stderr, "GPU %d cannot access GPU %d.\n", a, b);
        return 2;
    }
    float src[1024], dst[1024], *peer_b = nullptr, *local_a = nullptr;
    for (int i = 0; i < 1024; i++) src[i] = float(i + 1);
    CUDA(cudaSetDevice(b));
    CUDA(cudaMalloc(&peer_b, sizeof(src)));
    CUDA(cudaMemcpy(peer_b, src, sizeof(src), cudaMemcpyHostToDevice));
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaSetDevice(a));
    CUDA(cudaDeviceEnablePeerAccess(b, 0));
    CUDA(cudaMalloc(&local_a, sizeof(dst)));
    // For cudaMalloc device memory, device identifies the owning GPU.
    // These queries do not reveal physical addresses or the packet route.
    cudaPointerAttributes remote{}, local{};
    CUDA(cudaPointerGetAttributes(&remote, peer_b));
    CUDA(cudaPointerGetAttributes(&local, local_a));
    int atomic = 0;
    CUDA(cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported, a, b));
    std::printf("Reader GPU %d, peer_b owner %d, local_a owner %d, native atomics %d\n",
                a, remote.device, local.device, atomic);
    if (remote.type != cudaMemoryTypeDevice || local.type != cudaMemoryTypeDevice ||
        remote.device != b || local.device != a) {
        std::fprintf(stderr, "Unexpected memory type or allocation owner.\n");
        return 1;
    }
    CUDA(cudaMemset(local_a, 0, sizeof(dst)));
    read_peer_4kb<<<1, 256>>>(peer_b, local_a);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(dst, local_a, sizeof(dst), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(local_a));
    CUDA(cudaDeviceDisablePeerAccess(b));
    CUDA(cudaSetDevice(b));
    CUDA(cudaFree(peer_b));
    for (int i = 0; i < 1024; i++) {
        if (src[i] != dst[i]) {
            std::fprintf(stderr, "Mismatch at %d, expected %g, got %g\n", i, src[i], dst[i]);
            return 1;
        }
    }
    std::printf("Verified 4096 B from GPU %d to GPU %d.\n", b, a);
}
