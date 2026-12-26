// Fixed FL2VA decoder, 256 x 288 balanced tiles, two temporal windows.
// FP32 residuals, FP16 Tensor Core operands, FP32 GEMM accumulation.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>
#include <cmath>
namespace op41 {
constexpr int D=2048, H=32, K=64, W=16, Y=18, T=7, P=W*Y, N=P*T+5, S=2048;
constexpr int NX=6, NY=3, Tiles=NX*NY, Windows=Tiles*2, Rows=Windows*S;
constexpr int B=2, R=B*S, A=8; // scratch bounded separately from resident hidden states
static_assert(N<=S && S%256==0 && Windows%B==0 && H%A==0);
inline void gpu(cudaError_t e){if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
inline void blas(cublasStatus_t e){if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status "+std::to_string(int(e)));}
template<class F> F* dev(size_t count){F* ptr=nullptr;gpu(cudaMalloc(&ptr,count*sizeof(F)));return ptr;}
__global__ void narrow(const float* x,half* y,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<size) y[i]=__float2half_rn(x[i]);
}
__device__ float warp_sum(float a){
    #pragma unroll
    for(int k=16;k;k/=2)a+=__shfl_xor_sync(0xffffffff,a,k);return a;
}
template<bool Max=false> __device__ float reduce(float x){
    __shared__ float buf[8]; int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int k=16;k;k/=2){float y=__shfl_xor_sync(0xffffffff,x,k);x=Max?fmaxf(x,y):x+y;}
    if(!lane)buf[warp]=x;__syncthreads();
    x=buf[lane%8];__syncthreads();
    #pragma unroll
    for(int k=4;k;k/=2){float y=__shfl_xor_sync(0xffffffff,x,k);x=Max?fmaxf(x,y):x+y;}
    return x;
}
// Combine affine residual update with the following RMSNorm; no intermediate activation reload.
template<bool Update,bool Center=false> __global__ void norm(float* x,const float* y,const float* bias,const float* scale,const float* gamma,const float* beta,half* z){
    int row=blockIdx.x*D, t=threadIdx.x; float a[8],s=0.f,mean=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){int c=t+j*256, i=row+c;float v=x[i];
        if(Update){v=fmaf(y[i]+bias[c],scale[c],v);x[i]=v;} a[j]=v;if(Center)mean+=v;}
    if(Center)mean=reduce(mean)/D;
    #pragma unroll
    for(int j=0;j<8;++j){a[j]-=mean;s+=a[j]*a[j];}
    float inv=rsqrtf(reduce(s)/D+1.e-5f);
    #pragma unroll
    for(int j=0;j<8;++j){int c=t+j*256;z[row+c]=__float2half_rn(a[j]*inv*gamma[c]+(Center?beta[c]:0.f));}
}
__global__ void residual(float* x,const float* update,const float* bias,const float* scale){
    int i=blockIdx.x*256+threadIdx.x,c=i%D;x[i]=fmaf(update[i]+bias[c],scale[c],x[i]);
}
__global__ void gate(const float* x,const float* b,half* out){
    int i=blockIdx.x*256+threadIdx.x, c=i%(4*D), j=i*2-c;
    float a=x[j]+b[c],v=x[j+4*D]+b[c+4*D];
    out[i]=__float2half_rn((a/(1.f+__expf(-a)))*v);
}
// QKV storage is [window,token,head,3,64]. Normalize each head separately,
// rotate split halves of the first 48 lanes; transpose directly into batch-major GEMM planes.
__global__ void qkv(const float* x,const float* b,const float2* phase,half* q,half* k,half* v){
    int lane=threadIdx.x%32, h=blockIdx.x*8+threadIdx.x/32, row=h/H,head=h%H, token=row%S;
    int p=h*192,bc=head*192,base=((row/S*H+head)*S+token)*64;
    #pragma unroll
    for(int t=0;t<2;++t){
        int j=lane<24?lane:48+lane-24, l=lane<24?j+24:j+8;
        float a=x[p+j]+b[bc+j],z=x[p+l]+b[bc+l];
        float r=rsqrtf(warp_sum(a*a+z*z)/64.f+1.e-5f);
        float2 u=phase[token*32+lane];half* dst=t?k:q;
        dst[base+j]=__float2half_rn((a*u.x-z*u.y)*r);dst[base+l]=__float2half_rn((z*u.x+a*u.y)*r);
        p+=64;bc+=64;
    }
    v[base+lane]=__float2half_rn(x[p+lane]+b[bc+lane]);
    v[base+lane+32]=__float2half_rn(x[p+lane+32]+b[bc+lane+32]);
}
__global__ void softmax(half* scores){
    int base=blockIdx.x*S+threadIdx.x;float a[8],m=-1.e30f;
    #pragma unroll
    for(int j=0;j<8;++j){int c=j*256; a[j]=(c+threadIdx.x<N)?__half2float(scores[base+c]):-1.e30f;m=fmaxf(m,a[j]);}
    m=reduce<true>(m);float sum=0;
    #pragma unroll
    for(int j=0;j<8;++j){a[j]=__expf(a[j]-m);sum+=a[j];}
    float inv=1.f/reduce(sum);
    #pragma unroll
    for(int j=0;j<8;++j)scores[base+j*256]=__float2half_rn(a[j]*inv);
}
inline void gemm(cublasHandle_t h,const half* w,const half* x,float* y,int n,int k,int m=R){
    const float one=1,zero=0;
    blas(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,w,CUDA_R_16F,k,x,CUDA_R_16F,k,&zero,y,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// A heads at a time. Write AV directly into [token,head,64] using disjoint strided head slots.
inline void attention(cublasHandle_t h,half* q,half* k,half* v,half* scores,half* result){
    const float factor=0.125f,zero=0,one=1;
    for(int g=0;g<B*H;g+=A){
        blas(cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,S,S,K,&factor,k+g*S*K,CUDA_R_16F,K,S*K,q+g*S*K,CUDA_R_16F,K,S*K,
            &zero,scores,CUDA_R_16F,S,S*S,A,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        softmax<<<A*S,256>>>(scores);
        blas(cublasGemmStridedBatchedEx(h,CUBLAS_OP_N,CUBLAS_OP_N,K,S,S,&one,v+g*S*K,CUDA_R_16F,K,S*K,scores,CUDA_R_16F,S,S*S,
            &zero,result+(g/H)*S*D+(g%H)*K,CUDA_R_16F,D,K,A,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}
}
