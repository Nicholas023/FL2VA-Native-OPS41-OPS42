#pragma once
#include "op42_cuda.cuh"
__global__ void pattern42(H* x,int k,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<k*n)x[i]=__float2half_rn(((i%k*37+i/k*31)%127-63)/64.f);}
void bench(Weights& model){
    const int tile=2048,tokens=11283;
    for(string name:{"attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2","adaln_proj.linear"}){
        auto& a=model.at("blocks.0."+name+".weight");int k=int(a.dims[1]),m=int(a.dims[0]);
        int N=a.type==8?40:tokens,T=min(tile,N);U bytes=model.size(a);vector<B> host(bytes);model.read(a,host.data(),bytes);
        B* data=device<B>(bytes);H* w=device<H>(m*k);H* x=device<H>(k*T);float* y=device<float>(m*T);push(data,host.data(),bytes);
        pattern42<<<(k*T+255)/256,256>>>(x,k,T);
        auto run=[&](bool reuse){
            for(int j=0;j<N;j+=T){if(!reuse||!j)unpack(data,w,a.type,m*k);mm(w,x,y,m,min(T,N-j),k);}
        };
        run(true);cu(cudaDeviceSynchronize());Event before,after;vector<float> times[2];
        for(int rep=0;rep<6;rep++){for(int i=0;i<2;i++){int r=i^(rep%2);before.record();run(bool(r));after.record();times[r].push_back(after.ms(before));}}
        for(auto& t:times)sort(t.begin(),t.end());
        float msHalf=0,msFp=0; if(a.type==14){
            H one=__float2half(1),zero=__float2half(0);
            before.record();for(int i=0;i<6;i++)cb(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,T,k,&one,w,CUDA_R_16F,k,x,CUDA_R_16F,k,&zero,y,CUDA_R_16F,m,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));after.record();msHalf=after.ms(before);
            float f1=1,f0=0;before.record();for(int i=0;i<6;i++)cb(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,T,k,&f1,w,CUDA_R_16F,k,x,CUDA_R_16F,k,&f0,y,CUDA_R_16F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));after.record();msFp=after.ms(before);run(true);
        }
        vector<H> wd(k),xd(k);vector<float> got(m);double err=0,ref=0;int count=0;
        for(int t:{0,1,17,32}){pull(got.data(),y+t*m,m);pull(xd.data(),x+t*k,k);
            for(int row:{0,1,91,m/2,m-1}){pull(wd.data(),w+row*k,k);double sum=0;
                int b=a.type==14?256:32,sz=a.type==14?210:34;
                for(int i=0;i<k;i++){float f=decode(host.data()+((row*k+i)/b)*sz,a.type,i%b);
                    check(__half2float(wd[i])==__half2float(__float2half(f)),"dequant mismatch");sum+=double(__half2float(wd[i]))*__half2float(xd[i]);count++;}
                double delta=sum-got[row];err+=delta*delta;ref+=sum*sum;
            }
        }
        double rel=sqrt(err/ref);check(rel<5e-5,"GEMM accuracy");
        cout<<name<<" fp16_acc_12288="<<msHalf<<" fp32_acc_12288="<<msFp<<" k="<<k<<" m="<<m<<" tokens="<<N<<" checks="<<count<<" relative_l2="<<rel;
        for(int i=0;i<2;i++)cout<<(i?" once_ms=":" per_tile_ms=")<<.5*(times[i][2]+times[i][3]);cout<<endl;
        cu(cudaFree(y));cu(cudaFree(x));cu(cudaFree(w));cu(cudaFree(data));
    }
}
