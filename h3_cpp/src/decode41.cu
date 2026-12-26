// Native decoder for the fixed FL2VA 20-step Euler state. One layer transfer for all 36 windows.
#define NOMINMAX
#include "op41_video.cuh"
namespace op41 {
struct Layer {
    static constexpr int DD=D*D, count=16*DD+17*D;
    float* host=nullptr; float* data=dev<float>(count);half* mat=dev<half>(16*DD);
    Layer(){gpu(cudaMallocHost(&host,count*sizeof(float)));}
    void load(Model& m,int l){
        string prefix="decoder.transformer_blocks."+std::to_string(l)+".";
        auto get=[&](string key,int pos,int n,int k=0){
            vector<uint64_t> shape={uint64_t(n)};if(k)shape.push_back(k);m.load(prefix+key,shape,host+pos);
        };
        get("attn.to_out.bias",16*DD,D);get("attn.to_out.weight",0,D,D);
        get("attn.to_qkv.bias",16*DD+D,3*D);get("attn.to_qkv.weight",DD,3*D,D);
        get("ff.w1.bias",16*DD+4*D,8*D);get("ff.w1.weight",4*DD,8*D,D);
        get("ff.w2.bias",16*DD+12*D,D);get("ff.w2.weight",12*DD,D,4*D);
        get("norm1.weight",16*DD+13*D,D);get("norm2.weight",16*DD+14*D,D);
        get("scale1",16*DD+15*D,D);get("scale2",16*DD+16*D,D);
        gpu(cudaMemcpy(data,host,count*sizeof(float),cudaMemcpyHostToDevice));
        narrow<<<16*DD/256,256>>>(data,mat,16*DD);
    }
    void release(){gpu(cudaFreeHost(host));gpu(cudaFree(data));gpu(cudaFree(mat));}
};
void run_blocks(Model& model,float* x,cublasHandle_t h){
    const auto start=Clock::now();Layer l; auto pe=phases();
    auto q=dev<half>(R*D),k=dev<half>(R*D),v=dev<half>(R*D),scores=dev<half>(A*S*S);
    auto tmp=dev<half>(R*D),g=dev<half>(R*4*D);
    auto y=dev<float>(R*8*D);constexpr int DD=D*D;auto b=l.data+16*DD;
    // Default stream owns device buffers. Once the blocking H2D copy has returned,
    // the CPU can fill the same pinned buffer for l+1 while l computes.
    for(int layer=0;layer<36;++layer){
        l.load(model,layer);
        for(int i=0;i<Rows;i+=R){
            auto a=x+i*D;
            norm<false><<<R,256>>>(a,nullptr,nullptr,nullptr,b+13*D,nullptr,tmp);
            gemm(h,l.mat+DD,tmp,y,3*D,D);
            qkv<<<R*H/8,256>>>(y,b+D,pe,q,k,v);
            attention(h,q,k,v,scores,tmp);
            gemm(h,l.mat,tmp,y,D,D);
            norm<true><<<R,256>>>(a,y,b,b+15*D,b+14*D,nullptr,tmp);
            gemm(h,l.mat+4*DD,tmp,y,8*D,D);
            gate<<<R*4*D/256,256>>>(y,b+4*D,g);
            gemm(h,l.mat+12*DD,g,y,D,4*D);
            residual<<<R*D/256,256>>>(a,y,b+12*D,b+16*D);
            gpu(cudaGetLastError());
        }
        if((layer+1)%6==0){gpu(cudaDeviceSynchronize());std::cerr<<"blocks="<<layer+1<<" elapsed_s="<<seconds(start)<<std::endl;}
    }
    for(auto p:{q,k,v,scores,tmp,g})gpu(cudaFree(p));gpu(cudaFree(y));gpu(cudaFree(pe));l.release();
}
vector<unsigned char> finish(Model& m,float* x,cublasHandle_t h){
    constexpr int C=3072;vector<float> host(D*C+C+2*D);
    m.load("decoder.proj_out.weight",{C,D},host.data());m.load("decoder.proj_out.bias",{C},host.data()+D*C);
    m.load("decoder.norm_out.weight",{D},host.data()+D*C+C);m.load("decoder.norm_out.bias",{D},host.data()+D*C+C+D);
    auto w=dev<float>(host.size()),b=w+D*C,aff=b+C;gpu(cudaMemcpy(w,host.data(),host.size()*4,cudaMemcpyHostToDevice));
    auto tmp=dev<half>(S*D),mw=dev<half>(D*C);narrow<<<D*C/256,256>>>(w,mw,D*C);
    auto y=dev<float>(S*C),rgb=dev<float>(3*Pixels);gpu(cudaMemset(rgb,0,3*Pixels*4));
    auto bad=dev<int>(1);gpu(cudaMemset(bad,0,sizeof(int)));
    for(int i=0;i<Windows;++i){
        norm<false,true><<<P*T,256>>>(x+i*S*D,nullptr,nullptr,nullptr,aff,aff+D,tmp);
        gemm(h,mw,tmp,y,C,D,P*T);
        compose<<<P*22,256>>>(y,b,rgb,i,bad);
    }
    int err=0;gpu(cudaMemcpy(&err,bad,4,cudaMemcpyDeviceToHost));ensure(!err,"nonfinite output");
    auto bytes=dev<unsigned char>(3*Pixels);pack<<<(3*Pixels+255)/256,256>>>(rgb,bytes);
    vector<unsigned char> out(3*Pixels);gpu(cudaMemcpy(out.data(),bytes,out.size(),cudaMemcpyDeviceToHost));
    for(auto ptr:{y,rgb,w})gpu(cudaFree(ptr));gpu(cudaFree(bytes));gpu(cudaFree(tmp));gpu(cudaFree(mw));gpu(cudaFree(bad));return out;
}
int main_impl(int argc,wchar_t** argv){
    const auto start=Clock::now();ensure(argc==4,"expected latent, output ID, FFmpeg");
    std::wstring id=argv[2];ensure(!id.empty() && id.size()<=40 && id.find_first_not_of(L"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==std::wstring::npos,"bad id");
    auto dst=L"output/ops41_"+id+L"_720p.mp4";ensure(!fs::exists(dst),"target exists");
    ensure(fs::is_regular_file(argv[3]) && fs::space(L".").available>=5376ULL*1048576,"FFmpeg or space check");
    Model model;auto z=latent(argv[1]);cudaDeviceProp prop{};gpu(cudaGetDeviceProperties(&prop,0));
    size_t free=0,total=0;gpu(cudaMemGetInfo(&free,&total));ensure(prop.major>=8 && free>=2800ULL*1048576,"need SM86-compatible CUDA and at least 2800 MiB available");
    std::cerr<<prop.name<<" free_MiB="<<free/1048576<<" windows="<<Windows<<" batches="<<Windows/B<<std::endl;
    cublasHandle_t h;blas(cublasCreate(&h));auto x=dev<float>(Rows*D);
    init_hidden(model,z,x,h);run_blocks(model,x,h);auto out=finish(model,x,h);
    gpu(cudaFree(x));blas(cublasDestroy(h));gpu(cudaDeviceSynchronize());
    std::cerr<<"vae_s="<<seconds(start)<<" weight_bytes="<<model.readBytes<<" frames=39 finite=yes"<<std::endl;
    encode(argv[3],dst,out);std::cerr<<"decode_encode_s="<<seconds(start)<<std::endl;return 0;
}
}
int wmain(int argc,wchar_t** argv)try{return op41::main_impl(argc,argv);}
catch(const std::exception& e){std::cerr<<"decode41: "<<e.what()<<std::endl;return 2;}
