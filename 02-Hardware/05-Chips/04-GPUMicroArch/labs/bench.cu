// sm_80 or later. Build and run with run.sh. Dimensions are exact, no edge tiles.
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace nvcuda;
#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));std::exit(1);} } while(0)

extern "C" __global__ void vector_fma(const float* A,const float* B,const float* C,float* D){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  D[i]=fmaf(A[i],B[i],C[i]);
}
extern "C" __global__ void tile_half(const half* A,const half* B,float* D){
  wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
  wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
  wmma::fragment<wmma::accumulator,16,16,16,float> d;
  wmma::fill_fragment(d,0.f);
  wmma::load_matrix_sync(a,A,16);
  wmma::load_matrix_sync(b,B,16);
  wmma::mma_sync(d,a,b,d);
  wmma::store_matrix_sync(D,d,16,wmma::mem_row_major);
}
// One warp. Four 8x8 panels, each row holds four packed BF16 pairs.
extern "C" __global__ void load_a(const unsigned* src,unsigned* dst){
  __shared__ __align__(16) unsigned s[4][8][4];
  unsigned lane=threadIdx.x;
  for(int j=0;j<4;j++) s[lane/8][lane%8][j]=src[lane*4+j];
  __syncwarp();
  unsigned addr=__cvta_generic_to_shared(&s[lane/8][lane%8][0]);
  unsigned a[4];
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      :"=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]):"r"(addr):"memory");
  for(int j=0;j<4;j++) dst[lane*4+j]=a[j];
}
__device__ __forceinline__ void mma(float* d,unsigned a,unsigned b){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a),"r"(b));
}
// Repeat a group of eight instructions to keep loop-control work comparable.
// Runtime operands are uniform ones; this is a dependency test, not an RF traffic test.
template<bool Matrix,int P>
__global__ void chain(float* out,unsigned long long* ticks,int groups,
                      unsigned a,unsigned b,float x,float y){
  constexpr int Q=Matrix?4:1;
  float acc[P][Q];
  __syncthreads();
  unsigned long long begin=clock64();
  // Tie initialization to the timestamp. Adding the low bit is checked on the host.
  const float seed=float(begin&1);
  #pragma unroll
  for(int j=0;j<P;j++)
    #pragma unroll
    for(int k=0;k<Q;k++) acc[j][k]=seed+j+k;
  #pragma unroll 1
  for(int i=0;i<groups;i++){
    #pragma unroll
    for(int u=0;u<8;u++){
      float* d=acc[u%P];
      if constexpr(Matrix) mma(d,a,b);
      else asm volatile("fma.rn.f32 %0,%0,%1,%2;":"+f"(d[0]):"f"(x),"f"(y));
    }
  }
  float sum=0;
  #pragma unroll
  for(int j=0;j<P;j++)
    #pragma unroll
    for(int k=0;k<Q;k++) sum+=acc[j][k];
  // Consume every chain before recording the end. The slope removes fixed work.
  unsigned long long end;
  asm volatile("{ .reg .pred ok; setp.ge.f32 ok,%1,0f00000000; "
               "@ok mov.u64 %0,%%clock64; @!ok mov.u64 %0,0; }"
               :"=l"(end):"f"(sum):"memory");
  int id=blockIdx.x*blockDim.x+threadIdx.x;
  out[id]=sum-seed*(P*Q);
  ticks[id]=end-begin;
}
template<bool M,int P>
void test(int w,int sms,float* out,unsigned long long* ticks){
  const int t=w*32;
  cudaFuncAttributes attr{};
  CHECK(cudaFuncGetAttributes(&attr,chain<M,P>));
  int active;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,chain<M,P>,t,0));
  if(!active){std::fprintf(stderr,"unschedulable: %d warps, %d chains\n",w,P);return;}
  auto launch=[&](int blocks,int n){
    chain<M,P><<<blocks,t>>>(out,ticks,n/8,0x3f803f80u,0x3f803f80u,1.f,1.f);
    CHECK(cudaGetLastError());
  };
  launch(1,256); CHECK(cudaDeviceSynchronize());
  auto median=[&](int n){
    std::vector<unsigned long long> times(t),samples;
    std::vector<float> result(t);
    for(int i=0;i<21;i++){
      launch(1,n);
      CHECK(cudaMemcpy(times.data(),ticks,t*sizeof(times[0]),cudaMemcpyDeviceToHost));
      samples.push_back(*std::max_element(times.begin(),times.end()));
    }
    CHECK(cudaMemcpy(result.data(),out,t*sizeof(float),cudaMemcpyDeviceToHost));
    int q=M?4:1;
    float expected=q*n*(M?16:1)+P*q*(P+q-2)/2;
    for(float v:result)if(v!=expected){std::fprintf(stderr,"checksum: %g vs %g\n",v,expected);std::exit(2);}
    std::sort(samples.begin(),samples.end());
    return double(samples[10]);
  };
  double shortRun=median(2048),longRun=median(8192);
  // Separate saturated grid, same block size; includes kernel overhead.
  int blocks=sms*active*4;
  cudaEvent_t start,stop;
  CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
  launch(blocks,2048);
  CHECK(cudaEventRecord(start));
  for(int i=0;i<10;i++)launch(blocks,2048);
  CHECK(cudaEventRecord(stop)); CHECK(cudaEventSynchronize(stop));
  float ms; CHECK(cudaEventElapsedTime(&ms,start,stop));
  double rate=double(blocks)*w*2048*10*1000/ms;
  std::printf("%s,%d,%d,%d,%d,%.0f,%.0f,%.5f,%.6g,%.6f\n",M?"mma":"ffma",P,w,
    attr.numRegs,active,shortRun,longRun,(longRun-shortRun)/6144,rate,rate*(M?4096:64)/1e12);
  CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(stop));
}
int main(){
  cudaDeviceProp d{};CHECK(cudaGetDeviceProperties(&d,0));
  if(d.major<8)return 3;
  std::fprintf(stderr,"%s, sm_%d%d, %d SMs\n",d.name,d.major,d.minor,d.multiProcessorCount);
  size_t n=size_t(d.multiProcessorCount)*d.maxThreadsPerMultiProcessor*4;
  float* out; unsigned long long* ticks;
  CHECK(cudaMalloc(&out,n*sizeof(float)));CHECK(cudaMalloc(&ticks,n*sizeof(*ticks)));
  // Verify the x4 fragment order against a panel serialized as row-major words.
  unsigned src[128],got[128];
  for(unsigned i=0;i<128;i++)src[i]=i;
  auto words=reinterpret_cast<unsigned*>(ticks);
  CHECK(cudaMemcpy(words,src,sizeof(src),cudaMemcpyHostToDevice));
  load_a<<<1,32>>>(words,words+128);CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(got,words+128,sizeof(got),cudaMemcpyDeviceToHost));
  for(int l=0;l<32;l++)for(int r=0;r<4;r++)if(got[4*l+r]!=32*r+l)return 4;
  std::puts("op,ilp,warps_per_cta,registers,active_ctas_limit,cycles2048,cycles8192,cycles_per_step,grid_warp_instructions_s,grid_tflops");
  for(int w:{1,2,4,8,16,32}){
    #define PAIR(P) test<false,P>(w,d.multiProcessorCount,out,ticks); test<true,P>(w,d.multiProcessorCount,out,ticks)
    PAIR(1);PAIR(2);PAIR(4);PAIR(8);
    #undef PAIR
  }
  CHECK(cudaFree(out));CHECK(cudaFree(ticks));
}
