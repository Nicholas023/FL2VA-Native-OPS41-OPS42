#pragma once
#include "op42_weights.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <chrono>
using H=__half; using Clock=chrono::steady_clock;
double seconds(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
void cu(cudaError_t r){if(r!=cudaSuccess)throw runtime_error(cudaGetErrorString(r));}
void cb(cublasStatus_t r){if(r!=CUBLAS_STATUS_SUCCESS)throw runtime_error(cublasGetStatusString(r));}
cublasHandle_t handle;
template<class T>T* device(U n){T* d=nullptr;cu(cudaMalloc(&d,n*sizeof(T)));return d;}
template<class T>void pull(T* h,const T* d,U n){cu(cudaMemcpy(h,d,n*sizeof(T),cudaMemcpyDeviceToHost));}
template<class T>void push(T* d,const T* h,U n){cu(cudaMemcpy(d,h,n*sizeof(T),cudaMemcpyHostToDevice));}
// GGUF Q6_K: the warp reads a contiguous 32-byte stripe at a time.
__global__ void unpack6(const B* src,H* out,int n){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,lane=tid%32,b=tid/32; if(b>=n)return;
    const B* p=src+210*b; const signed char* sc=(const signed char*)(p+192);
    float d=__half2float(*(const H*)(p+208));
    #pragma unroll
    for(int h=0;h<2;h++){
        unsigned hi=p[128+32*h+lane],a=p[64*h+lane],c=p[64*h+32+lane];
        #pragma unroll
        for(int k=0;k<4;k++){
            int lo=(((k&1)?c:a)>>(k>=2?4:0))&15;
            int q=lo+int(((hi>>(k*2))&3)<<4)-32;
            int i=h*128+k*32+lane;out[256*b+i]=__float2half_rn(d*sc[i/16]*q);
        }
    }
}
__global__ void unpack8(const B* src,H* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    const B* p=src+34*(i/32);out[i]=__float2half_rn(__half2float(*(const H*)p)*((const signed char*)p)[2+i%32]);
}
__global__ void unpackBF(const unsigned short* src,H* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__float2half_rn(__uint_as_float(unsigned(src[i])<<16));
}
void unpack(const B* src,H* dst,unsigned type,int n,cudaStream_t s=0){
    if(type==14)unpack6<<<(n/256+7)/8,256,0,s>>>(src,dst,n/256);
    else if(type==8)unpack8<<<(n+255)/256,256,0,s>>>(src,dst,n);
    else if(type==30)unpackBF<<<(n+255)/256,256,0,s>>>((const unsigned short*)src,dst,n);
    else throw runtime_error("expected compressed weights");
    cu(cudaGetLastError());
}
void mm(const H* w,const H* x,float* y,int m,int n,int k,float scale=1){
    const float zero=0;cb(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&scale,w,CUDA_R_16F,k,x,CUDA_R_16F,k,&zero,y,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
struct Event {cudaEvent_t e; Event(){cu(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}void record(cudaStream_t s=0){cu(cudaEventRecord(e,s));}
    void wait(){cu(cudaEventSynchronize(e));} float ms(Event& a){wait();float f;cu(cudaEventElapsedTime(&f,a.e,e));return f;}};
