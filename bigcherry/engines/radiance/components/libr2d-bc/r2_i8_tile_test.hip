// Standalone actual-device test, not part of the production plugin.
#include "r3_compat.h"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr int tiles = 8;  // K=128 accumulated in eight 16-K tiles.
constexpr int cases = 4;
constexpr int side = 16;
constexpr int K = tiles*16;
constexpr int elements = side*K;
constexpr int outputs = side*side;

__device__ unsigned pack4(const int8_t* p) {
    unsigned v=0;
    for (unsigned j=0;j<4;++j)
        v |= static_cast<unsigned>(static_cast<uint8_t>(p[j])) << (8*j);
    return v;
}

__global__ void run_tile(const int8_t* a,const int8_t* b,int* result) {
    unsigned lane=threadIdx.x;
    unsigned col=lane&15u, half=lane>>4;
    a+=blockIdx.x*elements;
    b+=blockIdx.x*elements;
    result+=blockIdx.x*outputs;
    r3_i8 acc;
    for (unsigned j=0;j<8;++j) acc[j]=int((8*half+j)*19+col*7)-101;
    for (int t=0;t<tiles;++t) {
        // Same K ordering as upstream staging: both operands take the
        // same contiguous 8-byte slice per half, equivalent under permutation.
        auto ap=a+col*K+t*16+half*8;
        auto bp=b+col*K+t*16+half*8;
        r3_i2 af={static_cast<int>(pack4(ap)),static_cast<int>(pack4(ap+4))};
        r3_i2 bf={static_cast<int>(pack4(bp)),static_cast<int>(pack4(bp+4))};
        acc=r3_wmma_i32_16x16x16_iu8_w32_gfx12<true,true>(af,bf,acc);
    }
    for (unsigned j=0;j<8;++j) result[(8*half+j)*side+col]=acc[j];
}

void check(hipError_t s,const char* what) {
    if (s!=hipSuccess) { std::fprintf(stderr,"%s: %s\n",what,hipGetErrorString(s)); std::exit(1); }
}
int value(int c,int r,int k,bool rhs) {
    switch(c) {
    case 0: return ((r*(rhs?43:17)+k*(rhs?31:13)+r*k*3+11)%256)-128;
    case 1: return ((k+r*(rhs?3:1))&1)?127:-128;
    case 2: return k==(r*(rhs?7:5)+3)%K?(rhs?-117:103):0;
    default: return (k/16+r*(rhs?3:2))%3==0?0:((k*7+r*29+(rhs?51:0))%251)-125;
    }
}
}
int main() {
    int8_t a[cases*elements], b[cases*elements];
    int got[cases*outputs];
    for (int c=0;c<cases;++c)
        for (int r=0;r<side;++r)
            for (int k=0;k<K;++k) {
                a[c*elements+r*K+k]=static_cast<int8_t>(value(c,r,k,false));
                b[c*elements+r*K+k]=static_cast<int8_t>(value(c,r,k,true));
            }
    int8_t *da=nullptr,*db=nullptr; int* dy=nullptr;
    check(hipMalloc(&da,sizeof(a)),"alloc a");
    check(hipMalloc(&db,sizeof(b)),"alloc b");
    check(hipMalloc(&dy,sizeof(got)),"alloc result");
    check(hipMemcpy(da,a,sizeof(a),hipMemcpyHostToDevice),"copy a");
    check(hipMemcpy(db,b,sizeof(b),hipMemcpyHostToDevice),"copy b");
    hipLaunchKernelGGL(run_tile,dim3(cases),dim3(32),0,0,da,db,dy);
    check(hipGetLastError(),"launch");
    check(hipDeviceSynchronize(),"sync");
    check(hipMemcpy(got,dy,sizeof(got),hipMemcpyDeviceToHost),"copy result");
    check(hipFree(da),"free a"); check(hipFree(db),"free b"); check(hipFree(dy),"free result");
    for (int c=0;c<cases;++c)
        for (int r=0;r<side;++r)
            for (int n=0;n<side;++n) {
                int want=r*19+n*7-101;
                for(int k=0;k<K;++k)
                    want+=int(a[c*elements+r*K+k])*int(b[c*elements+n*K+k]);
                int actual=got[c*outputs+r*side+n];
                if(actual!=want) {
                    std::fprintf(stderr,"FAIL case=%d row=%d col=%d got=%d expected=%d\n",c,r,n,actual,want);
                    return 1;
                }
            }
    std::printf("PASS %d signed INT8 tile outputs (K=128)\n",cases*outputs);
    return 0;
}
