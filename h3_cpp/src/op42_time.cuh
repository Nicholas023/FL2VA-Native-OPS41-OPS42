#pragma once
#include "op42_layout.cuh"
// Precompute only the three used (step,modality) rows; do not store unused conditions.
__global__ void castH(const float* x,H* y,int n,float scale=1){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)y[i]=__float2half_rn(x[i]*scale);}
struct Schedule {
    Vec sig,table,finalMod; int first,count; H* he=nullptr;
    static constexpr U cap=U(MOD)*TD/32*34;
    const float* mods(int layer,int step){return &table[(size_t(layer)*count+step-first)*ROWS];}
    Schedule(Weights& m,string key,int start,int end):sig(npy(path42(key),"21",21)),first(start),count(end-start){
        check(sig[0]==1&&sig.back()==0,"bad schedule");for(int i=0;i<20;i++)check(sig[i]>sig[i+1],"sigma not decreasing");
        auto t=Clock::now();int n=2*count;Vec feat(n*256);
        for(int i=0;i<n;i++){float s=sig[start+i/2]*1000.f/1000.f,time=1.f-((i%2)?sigmaA(s):s);
            for(int j=0;j<128;j++){float a=time*float(exp(-log(10000.)*j/128));feat[i*256+j]=cosf(a);feat[i*256+j+128]=sinf(a);}}
        float *x=upload(feat),*hidden=device<float>(n*D),*emb=device<float>(n*TD);
        linear32(m,"time_embedder.proj_in",D,256,n,x,hidden,true);linear32(m,"time_embedder.proj_out",TD,D,n,hidden,emb,true);
        cu(cudaFree(x));cu(cudaFree(hidden));he=device<H>(n*TD);castH<<<(n*TD+255)/256,256>>>(emb,he,n*TD);
        table.resize(U(50)*count*ROWS);
        float* dst=device<float>(2*D*n);
        linear32(m,"final_layer.adaln_proj.linear",2*D,TD,n,emb,dst);finalMod.resize(2*D*n);pull(finalMod.data(),dst,finalMod.size());
        cu(cudaFree(dst));cu(cudaFree(emb));cout<<"schedule_s="<<seconds(t)<<" step_count="<<count<<" compact_MiB="<<table.size()/262144<<" weight_MiB="<<m.readBytes/1048576<<endl;
    }
    ~Schedule(){if(he)cudaFree(he);}
    // First step only. Reuse the main GEMM buffers before queuing that layer’s Q6 transfers.
    void prepare(int l,const B* host,B* packed,H* w,float* dst,const float* bias){
        const int n=2*count;
        for(int part=0;part<3;part++){
            push(packed,host+part*cap,cap);unpack(packed,w,8,MOD*TD);mm(w,he,dst,MOD,n,TD);
            bias42<<<(n*MOD+255)/256,256>>>(dst,bias+part*MOD,MOD,n*MOD,false);
            cu(cudaMemcpy2D(table.data()+U(l)*count*ROWS+part*MOD,ROWS*sizeof(float),
                            dst+(part==2?MOD:0),MOD*2*sizeof(float),MOD*sizeof(float),count,cudaMemcpyDeviceToHost));
        }
        cu(cudaStreamSynchronize(0));
    }
};
