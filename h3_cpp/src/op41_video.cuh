#pragma once
#include "op41_input.hpp"
#include "op41_kernels.cuh"
#include <windows.h>
namespace op41 {
constexpr int FW=1280,FH=720,F=39,Pixels=FW*FH*F;
// 6 x 3 tiles, W=16 H=18; offsets in latent pixels for 0.18 overlap.
__host__ __device__ inline int left(int ix){return ix*64/5;}
__host__ __device__ inline int top(int iy){return iy*14;}
inline float2* phases(){
    vector<float2> tab(S*32);
    for(int i=0;i<S;++i) for(int j=0;j<32;++j){
        float coords[]={(i/P+0.5f)/T,((i/W)%Y+0.5f)/Y,(i%W+0.5f)/W};
        float a=(j<24 && i<T*P)?(2.f*coords[j/8]-1.f)*6.28318530718f/powf(100.f,(j%8)/8.f):0.f;
        tab[i*32+j]=make_float2(cosf(a),sinf(a));
    }
    auto* p=dev<float2>(tab.size());gpu(cudaMemcpy(p,tab.data(),tab.size()*sizeof(float2),cudaMemcpyHostToDevice));return p;
}
// Expand tiles from one shared 12-frame embedding. No duplicate patch projections.
__global__ void expand(float* x,const float* emb,const float* regs,const float* bias){
    int i=blockIdx.x*256+threadIdx.x,c=i%D,row=i/D,w=row/S,t=row%S;
    int xx=left(w%NX)+t%W, yy=top((w/NX)%NY)+(t/W)%Y, f=(w/Tiles)*5+t/P;
    x[i]=t<P*T?emb[((f*46+yy)*80+xx)*D+c]+bias[c]:(t<P*T+4?regs[(t-P*T)*D+c]:0.f);
}
inline void init_hidden(Model& m,vector<float>& z,float* x,cublasHandle_t h){
    constexpr int M=80*46*12;
    constexpr float mean[24]={0.858090341091156f,-0.960659146308899f,1.066164016723633f,-0.509032547473907f,-0.272758185863495f,-1.367541432380676f,-0.255325496196747f,-0.269075542688370f,-0.537684082984924f,-0.046409729868174f,0.665737032890320f,0.196901276707649f,-0.546060800552368f,-0.403534203767776f,-0.236830249428749f,0.259284526109695f,-0.301339447498322f,0.211341992020607f,-1.120684862136841f,0.358193337917328f,-0.042251437902451f,0.260482996702194f,0.228640928864479f,0.705603182315826f};
    constexpr float sd[24]={1.222377419471741f,1.276726365089417f,1.683177471160889f,1.754945516586304f,1.563621640205383f,2.194143533706665f,0.965313792228699f,1.056988596916199f,0.841948926448822f,0.772995293140411f,1.895593762397766f,0.946841835975647f,0.799680948257446f,0.449889004230499f,0.719739973545075f,0.693629324436188f,2.961095094680786f,2.769419908523560f,3.049618482589722f,2.108805418014527f,3.276226282119751f,3.162735700607300f,2.281681299209595f,2.612784385681153f};
    vector<float> w(24*24),b(24),buf(M*24),we(24*D),bias(D),regs(4*D);
    m.load("post_quant_conv.weight",{24,24,1,1,1},w.data());m.load("post_quant_conv.bias",{24},b.data());
    m.load("decoder.register_tokens",{1,4,D},regs.data());
    m.load("decoder.x_embedder.weight",{D,24},we.data());m.load("decoder.x_embedder.bias",{D},bias.data());
    for(int i=0;i<M;i++){
        float a[24];for(int j=0;j<24;++j)a[j]=z[j*M+i]*sd[j]+mean[j];
        for(int k=0;k<24;++k){float s=b[k];for(int j=0;j<24;++j)s+=a[j]*w[k*24+j];buf[i*24+k]=s;}
    }
    auto upload=[](const vector<float>& a){auto p=dev<float>(a.size());gpu(cudaMemcpy(p,a.data(),a.size()*4,cudaMemcpyHostToDevice));return p;};
    auto dz=upload(buf),dw=upload(we),db=upload(bias),dr=upload(regs),e=dev<float>(M*D);
    const float one=1,zero=0;
    blas(cublasSgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,D,M,24,&one,dw,24,dz,24,&zero,e,D));
    expand<<<Rows*D/256,256>>>(x,e,dr,db);gpu(cudaGetLastError());
    for(auto p:{dz,dw,db,dr,e})gpu(cudaFree(p));
}
__device__ float fade(int i,int size,int before,int after){
    float a=1.f;if(i<before)a=float(i)/before;else if(i>=size-after)a=float(size-i)/after;
    return a*a*a*(a*(6.f*a-15.f)+10.f);
}
// Launch one window at a time on the same stream. No atomics for blending.
__global__ void compose(const float* patch,const float* bias,float* rgb,int w,int* bad){
    int i=blockIdx.x*256+threadIdx.x, u=i%256, p=(i/256)%P, t=i/(P*256);
    int ix=w%NX,iy=(w/NX)%NY,window=w/Tiles;
    int x=(p%W)*16+u%16, y=(p/W)*16+u/16,xx=16*left(ix)+x, yy=16*top(iy)+y-8;
    if(yy<0 || yy>=FH)return;
    int src=t+3+(t>=17?3:0),f=t+17*window;
    float wt=window?(t<5?t*.2f:1.f):(t>=17?(22-t)*.2f:1.f);
    wt*=fade(x,W*16,ix?(left(ix-1)+W-left(ix))*16:0,ix+1<NX?(left(ix)+W-left(ix+1))*16:0);
    wt*=fade(y,Y*16,iy?64:0,iy+1<NY?64:0);
    const float mu[]={.485f,.456f,.406f},sd[]={.229f,.224f,.225f};
    for(int c=0;c<3;++c){int j=c*1024+(src%4)*256+u;
        float val=(patch[(src/4*P+p)*3072+j]+bias[j])*sd[c]+mu[c];
        if(!isfinite(val))atomicExch(bad,1);
        rgb[((f*FH+yy)*FW+xx)*3+c]+=wt*fminf(1.f,fmaxf(0.f,val));
    }
}
__global__ void pack(const float* rgb,unsigned char* bytes){
    int i=blockIdx.x*256+threadIdx.x;if(i<3*Pixels)bytes[i]=(unsigned char)__float2uint_rn(255.f*fminf(1.f,fmaxf(rgb[i],0.f)));
}
// Native pipe directly to one no-clobber x264 encode. No AVI or raw frames on disk.
inline void encode(const std::wstring& ff,const std::wstring& dst,const vector<unsigned char>& frames){
    ensure(ff.find(L'"')==std::wstring::npos && fs::is_regular_file(ff),"missing ffmpeg");
    std::wstring cmd=L"\""+ff+L"\" -nostdin -hide_banner -loglevel error -xerror -n -f rawvideo -pixel_format rgb24 -video_size 1280x720 -framerate 24 -i pipe:0 -an -vf setsar=1 -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart "+dst;
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};HANDLE rd=nullptr,wr=nullptr;
    ensure(CreatePipe(&rd,&wr,&sa,1<<20)!=0,"pipe");
    ensure(SetHandleInformation(wr,HANDLE_FLAG_INHERIT,0)!=0,"pipe inheritance");
    STARTUPINFOW si{};si.cb=sizeof(si);si.dwFlags=STARTF_USESTDHANDLES;si.hStdInput=rd;
    si.hStdOutput=GetStdHandle(STD_OUTPUT_HANDLE);si.hStdError=GetStdHandle(STD_ERROR_HANDLE);PROCESS_INFORMATION pi{};
    BOOL ok=CreateProcessW(ff.c_str(),cmd.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&si,&pi);
    CloseHandle(rd);ensure(ok!=FALSE,"cannot start ffmpeg");CloseHandle(pi.hThread);size_t n=0;
    while(n<frames.size()){DWORD m=0;if(!WriteFile(wr,frames.data()+n,DWORD(std::min<size_t>(1<<20,frames.size()-n)),&m,nullptr)||!m)break;n+=m;}
    CloseHandle(wr);DWORD code=1;bool done=WaitForSingleObject(pi.hProcess,INFINITE)==WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);
    ensure(done && code==0 && n==frames.size() && fs::file_size(dst)>0,"incomplete video output");
}
}
