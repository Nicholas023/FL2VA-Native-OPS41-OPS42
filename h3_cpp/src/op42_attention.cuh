#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "op42_cuda.cuh"
// Opaque handles: only the C exports of the accompanying sd.cpp release are used.
// The backend owns all Q/K/V and output storage; never depend on tensor offsets.
struct GG {
    using P=void*;struct Init {size_t bytes;void* buffer;bool no_alloc;};
    HMODULE base=nullptr,cuda=nullptr; P backend=nullptr;
    template<typename T>static T symbol(HMODULE m,const char* key){auto p=GetProcAddress(m,key);check(p!=nullptr,string("missing ggml export ")+key);return reinterpret_cast<T>(p);}
    #define API42(ret,name,...) using name##_t=ret(*)(__VA_ARGS__); name##_t name=nullptr;
    API42(P,init,Init) API42(P,new_graph,P) API42(P,new_tensor_3d,P,int,int64_t,int64_t,int64_t)
    API42(P,flash_attn_ext,P,P,P,P,P,float,float,float) API42(void,prec_set_acc,P,int)
    API42(void,build_forward_expand,P,P) API42(P,backend_alloc_ctx_tensors,P,P)
    API42(P,get_data,P) API42(int,backend_graph_compute,P,P) API42(void,backend_buffer_free,P)
    API42(void,free,P) API42(void,backend_free,P) API42(bool,backend_supports_op,P,P)
    #undef API42
    GG(){
        auto bin=fs::absolute(L"work/upstream/sdrelease/bin");
        auto load=[&](const wchar_t* lib){HMODULE m=LoadLibraryExW((bin/lib).c_str(),nullptr,LOAD_WITH_ALTERED_SEARCH_PATH);check(m!=nullptr,"load backend: "+to_string(GetLastError()));return m;};
        base=load(L"ggml-base.dll");cuda=load(L"ggml-cuda.dll");
        #define BIND42(n) n=symbol<n##_t>(base,"ggml_" #n);
        BIND42(init) BIND42(new_graph) BIND42(new_tensor_3d) BIND42(flash_attn_ext) BIND42(prec_set_acc)
        BIND42(build_forward_expand) BIND42(backend_alloc_ctx_tensors) BIND42(get_data) BIND42(backend_graph_compute)
        BIND42(backend_buffer_free) BIND42(free) BIND42(backend_free) BIND42(backend_supports_op)
        #undef BIND42
        backend=symbol<P(*)(int)>(cuda,"ggml_backend_cuda_init")(0);check(backend!=nullptr,"ggml cuda init");
    }
    ~GG(){backend_free(backend);}
};
constexpr int HEAD=128,NH=56,INNER=HEAD*NH,D=5376,F=14336;
// For any row of softmax probabilities P, P(V - mean(V)) + mean(V) == PV.
// Center each head/channel before the long reduction and restore in float on output.
__global__ void valueMean42(const H* v,float* mean,int n){
    int h=blockIdx.x,j=threadIdx.x;float s=0;
    for(int t=0;t<n;t++)s+=__half2float(v[(h*n+t)*HEAD+j]);
    mean[h*HEAD+j]=s/n;
}
__global__ void center42(H* v,const float* mean,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*INNER){
        int channel=(i/(HEAD*n))*HEAD+i%HEAD;v[i]=__float2half_rn(__half2float(v[i])-mean[channel]);
    }
}
__global__ void restore42(float* x,const float* mean,int elems){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<elems)x[i]+=mean[i%INNER];
}
struct Attention {
    GG& g;GG::P ctx,buf,graph;float *q,*out;H *k,*v;int tokens;float* mean=nullptr;
    Attention(GG& gg,int n,bool centered=false):g(gg),tokens(n){
        ctx=g.init({4194304,nullptr,true});check(ctx!=nullptr,"ggml init");graph=g.new_graph(ctx);
        auto Q=g.new_tensor_3d(ctx,0,HEAD,n,NH);auto K=g.new_tensor_3d(ctx,1,HEAD,n,NH);auto V=g.new_tensor_3d(ctx,1,HEAD,n,NH);
        auto A=g.flash_attn_ext(ctx,Q,K,V,nullptr,128.f/sqrtf(128.f),0,0);g.prec_set_acc(A,10);
        check(g.backend_supports_op(g.backend,A),"flash attention unsupported");g.build_forward_expand(graph,A);
        buf=g.backend_alloc_ctx_tensors(ctx,g.backend);check(buf!=nullptr,"flash buffers");
        q=(float*)g.get_data(Q);k=(H*)g.get_data(K);v=(H*)g.get_data(V);out=(float*)g.get_data(A);
        check(q&&k&&v&&out,"attention data");if(centered)mean=device<float>(INNER);
    }
    // run consumes V; the next projection supplies a fresh V.
    void run(){
        int count=tokens*INNER;
        if(mean){valueMean42<<<NH,HEAD>>>(v,mean,tokens);center42<<<(count+255)/256,256>>>(v,mean,tokens);cu(cudaGetLastError());}
        cu(cudaStreamSynchronize(0));check(g.backend_graph_compute(g.backend,graph)==0,"flash execution");
        if(mean){restore42<<<(count+255)/256,256>>>(out,mean,count);cu(cudaGetLastError());}
    }
    ~Attention(){if(mean)cudaFree(mean);g.backend_buffer_free(buf);g.free(ctx);}
};
void flashTest(bool centered){
    GG g;constexpr int n=11283;Attention a(g,n,centered);cu(cudaMemset(a.q,0,n*INNER*4));cu(cudaMemset(a.k,0,n*INNER*2));
    vector<H> v(n*HEAD);vector<float> row(INNER);bool pass=true;
    for(int c=0;c<3;c++){
        for(int j=0;j<n*HEAD;j++)v[j]=__float2half(c==2?((j/128)%2?.5f:1.f):c?.75f:(j%128<64?1.f:-1.f)*((j/128)%2==0?-1.f:1.f));
        for(int h=0;h<NH;h++)push(a.v+h*n*HEAD,v.data(),v.size());
        auto t=Clock::now();a.run();cu(cudaDeviceSynchronize());double dt=seconds(t);
        float worst=0;for(int r:{0,n/2,n-1}){
            pull(row.data(),a.out+r*INNER,INNER);
            for(int j=0;j<INNER;j++){float expected=c==2?.75f+.25f/n:c?.75f:(j%128<64?1.f:-1.f)*(-1.f/n);
                check(isfinite(row[j]),"nonfinite attention");worst=max(worst,fabsf(row[j]-expected));}
        }
        cout<<"case="<<(c==2?"biased":c?"constant":"alternating")<<" seconds="<<dt<<" last="<<row.back()<<" max_abs="<<worst<<" within_0.002="<<(worst<.002f)<<endl;
        pass=pass && worst<.002f;
    }
    check(pass,"FA validation: analytic tolerance exceeded");
}
