#pragma once
#include <cublasLt.h>
#include "op42_layers.cuh"
struct Plan42 {
    cublasLtMatmulDesc_t op{};cublasLtMatrixLayout_t a{},b{},c{};cublasLtMatmulAlgo_t algo{};bool valid=false;int width;
    static constexpr size_t budget=32ULL<<20;
    Plan42(int m,int n,int k):width(n){
        cb(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_16F,CUDA_R_16F));cublasOperation_t trans=CUBLAS_OP_T;
        cb(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        cb(cublasLtMatrixLayoutCreate(&a,CUDA_R_16F,k,m,k));cb(cublasLtMatrixLayoutCreate(&b,CUDA_R_16F,k,n,k));cb(cublasLtMatrixLayoutCreate(&c,CUDA_R_16F,m,n,m));
    }
    ~Plan42(){cublasLtMatmulDescDestroy(op);cublasLtMatrixLayoutDestroy(a);cublasLtMatrixLayoutDestroy(b);cublasLtMatrixLayoutDestroy(c);}
    cublasStatus_t run(cublasLtHandle_t h,void* tmp,H* w,H* x,H* y){
        H one=__float2half(1),zero=__float2half(0);return cublasLtMatmul(h,op,&one,w,a,x,b,&zero,y,c,y,c,&algo,tmp,budget,0);
    }
    // Only the number of independent columns changes. Keep the selected algorithm and leading dimensions.
    void columns(int n){
        if(n==width)return;uint64_t cols=n;
        cb(cublasLtMatrixLayoutSetAttribute(b,CUBLASLT_MATRIX_LAYOUT_COLS,&cols,sizeof(cols)));
        cb(cublasLtMatrixLayoutSetAttribute(c,CUBLASLT_MATRIX_LAYOUT_COLS,&cols,sizeof(cols)));
        width=n;
    }
    void select(cublasLtHandle_t h,int rank){
        cublasLtMatmulPreference_t pref;cb(cublasLtMatmulPreferenceCreate(&pref));size_t size=budget;
        cb(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&size,sizeof(size)));
        cublasLtMatmulHeuristicResult_t result[12];int count=0;cb(cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,c,pref,12,result,&count));
        cb(cublasLtMatmulPreferenceDestroy(pref));if(rank<count&&result[rank].state==CUBLAS_STATUS_SUCCESS){algo=result[rank].algo;valid=true;}
    }
    void choose(cublasLtHandle_t h,void* tmp,H* w,H* x,H* y,int m,int n,int k){
        cublasLtMatmulPreference_t pref;cb(cublasLtMatmulPreferenceCreate(&pref));size_t size=budget;
        cb(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&size,sizeof(size)));
        cublasLtMatmulHeuristicResult_t candidates[12];int count=0;cb(cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,c,pref,12,candidates,&count));
        cb(cublasLtMatmulPreferenceDestroy(pref));Event t0,t1;float best=1e9f,defaultTime=0;int which=-1;auto chosen=algo;
        for(int i=-1;i<count;i++){if(i>=0){if(candidates[i].state!=CUBLAS_STATUS_SUCCESS)continue;algo=candidates[i].algo;}
            if(i>=0&&run(h,tmp,w,x,y)!=CUBLAS_STATUS_SUCCESS)continue;
            t0.record();for(int j=0;j<2;j++){if(i<0)dense42(w,x,y,m,n,k,true);else cb(run(h,tmp,w,x,y));}t1.record();float ms=t1.ms(t0)*.5f;
            if(i<0)defaultTime=ms;if(ms<best){best=ms;which=i;chosen=algo;}
        }
        algo=chosen;valid=which>=0;cout<<"shape="<<m<<"x"<<n<<"x"<<k<<" default_ms="<<defaultTime<<" best_ms="<<best<<" candidates="<<count<<" winner="<<which<<endl;
    }
};
void tune42(){
    cublasLtHandle_t h;cb(cublasLtCreate(&h));void* tmp=device<B>(Plan42::budget);H *w=device<H>(2*F*D),*x=device<H>(4096*F),*y=device<H>(4096*2*F);
    cu(cudaMemset(w,45,2*2*F*D));cu(cudaMemset(x,43,4096*F*2));
    for(int n:{3072,4096,2048}){for(auto s:vector<pair<int,int>>{{3*INNER,D},{D,INNER},{2*F,D},{D,F}}){
        int m=s.first,k=s.second;Plan42 p(m,n,k);p.choose(h,tmp,w,x,y,m,n,k);}}
    cu(cudaFree(x));cu(cudaFree(y));cu(cudaFree(w));cu(cudaFree(tmp));cb(cublasLtDestroy(h));
}
// Deterministic choices measured on this SM86 laptop. Pad only the last GEMM, never attention.
struct Projections {
    cublasLtHandle_t h;B* temp;Plan42 qkv,attn,gate,down;
    Projections(int n):qkv(3*INNER,n,D),attn(D,n,INNER),gate(2*F,n,D),down(D,n,F){
        cb(cublasLtCreate(&h));temp=device<B>(Plan42::budget);
        qkv.select(h,4);attn.select(h,4);gate.select(h,4);down.select(h,5);
    }
    ~Projections(){cudaFree(temp);cublasLtDestroy(h);}
    void dense(H* w,H* x,H* y,int m,int n,int k,bool fast){
        if(!fast){dense42(w,x,y,m,n,k,false);return;}
        Plan42& p=m==3*INNER?qkv:m==2*F?gate:k==INNER?attn:down;
        const int padded=(n+127)/128*128;
        if(n<padded)cu(cudaMemsetAsync(x+n*k,0,(padded-n)*k*sizeof(H)));
        p.columns(padded);
        if(!p.valid||p.run(h,temp,w,x,y)!=CUBLAS_STATUS_SUCCESS){p.valid=false;dense42(w,x,y,m,n,k,true);}
    }
};
