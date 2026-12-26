#pragma once
#include "op42_time.cuh"
// 256 threads reduce one hidden vector; modulation is looked up rather than broadcast.
__device__ float sum32(float x){for(int i=16;i;i/=2)x+=__shfl_xor_sync(0xffffffff,x,i);return x;}
__device__ float normf42(const float* x,int n){
    __shared__ float s[8];int i=threadIdx.x;float sum=0;for(int j=i;j<n;j+=256)sum+=x[j]*x[j];
    sum=sum32(sum);if(i%32==0)s[i/32]=sum;__syncthreads();float r=sum32(i%32<8?s[i%32]:0.f);return rsqrtf(r/n+1e-5f);
}
__device__ int which(int i,int text){return i<text?1:i<text+AT?2:0;}
__global__ void normalize(const float* x,const float* wt,const float* mod,H* y,float* z,int text,int base,int slot,float scale){
    int t=blockIdx.x;const float* v=x+t*D;float f=normf42(v,D);
    if(mod && slot>=0)mod+=which(base+t,text)*MOD+slot*D;
    for(int j=threadIdx.x;j<D;j+=256){float a=v[j]*f*wt[j];if(mod)a=a*(1.f+mod[D+j])+mod[j];
        if(y)y[t*D+j]=__float2half_rn(a*scale);else z[t*D+j]=a;}
}
__global__ void residual(float* x,const H* y,const float* mod,int text,int base,int slot,int size,float scale){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){float g=mod?mod[which(base+i/D,text)*MOD+slot*D+i%D]:1.f;x[i]+=g*(__half2float(y[i])*scale);}
}
__global__ void swiglu42(const H* packed,H* y,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<size){int j=i+i/F*F;float a=__half2float(packed[j])*128.f;
        y[i]=__float2half_rn((a/(1.f+expf(-a)))*__half2float(packed[j+F]));}
}
// One warp per token/head. Q and K are normalized before the 3x16 complex rotations.
__global__ void split42(const H* packed,float* q,H* k,H* v,const float2* pe,const float* qn,const float* kn,int base,int rows,int n){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,h=tid/32;if(h>=rows*NH)return;
    int l=tid%32,t=base+h/NH,head=h%NH;int dst=(head*n+t)*HEAD;const H* p=packed+(h/NH)*3*INNER+head*HEAD;
    #pragma unroll
    for(int a=0;a<2;a++){float z[4];float sum=0;
        #pragma unroll
        for(int j=0;j<4;j++){int i=j*32+l;float u=__half2float(p[a*INNER+i])*128.f;z[j]=u;sum+=u*u;
            if(!a)v[dst+i]=p[2*INNER+i];}
        float inv=rsqrtf(sum32(sum)/HEAD+1e-5f);const float* w=a?kn:qn;
        #pragma unroll
        for(int j=0;j<4;j++)z[j]*=inv*w[j*32+l];
        #pragma unroll
        for(int j=0;j<4;j++){int i=l+j*32;float val=z[j];if(pe && i<96){int ix=i<48?i+48:i-48;
                float a0=__shfl_sync(0xffffffff,z[0],ix%32),a1=__shfl_sync(0xffffffff,z[1],ix%32),a2=__shfl_sync(0xffffffff,z[2],ix%32);
                float other=ix<32?a0:ix<64?a1:a2;float2 rot=pe[t*48+i%48];val=val*rot.x+(i<48?-other:other)*rot.y;}
            if(a)k[dst+i]=__float2half_rn(val/128.f);else q[dst+i]=val;}
    }
}
void dense42(H* w,H* x,H* y,int m,int n,int k,bool fast){
    const float f1=1,f0=0;const H one=__float2half(1),zero=__float2half(0);
    const void* alpha=fast?(const void*)&one:(const void*)&f1;const void* beta=fast?(const void*)&zero:(const void*)&f0;
    cb(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,alpha,w,CUDA_R_16F,k,x,CUDA_R_16F,k,beta,y,CUDA_R_16F,m,fast?CUBLAS_COMPUTE_16F:CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
