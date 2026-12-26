#pragma once
#include "op42_attention.cuh"
#include <array>
#include <thread>
#include <future>
constexpr int VT=11040,AT=130,SP=44160,VS=SP*24,ALL=SP*25,AS=AT*32,TD=2688,MOD=D*6,ROWS=MOD*3;
using Vec=vector<float>;
string npyHeader(const string& dims,const char* type="<f4"){
    string h("\x93NUMPY\x01\x00v\x00",10);h+="{'descr': '"+string(type)+"', 'fortran_order': False, 'shape': ("+dims+", ), }";h.resize(127,' ');return h+"\n";
}
const string latentShape="1, 25, 12, 46, 80";
template<typename T=float>vector<T> npy(const string& path,const string& dims,size_t n,const char* type="<f4"){
    check(fs::file_size(path)==128+n*sizeof(T),"NPY size: "+path);ifstream f(path,ios::binary);string h(128,0);f.read(h.data(),128);
    check(h==npyHeader(dims,type),"incompatible NPY: "+path);vector<T> v(n);check(bool(f.read((char*)v.data(),sizeof(T)*n)),"short "+path);
    for(T x:v)check(isfinite(float(x)),"invalid "+path);return v;
}
void saveState(string p,const Vec& v){
    check(v.size()==ALL,"state size");for(float f:v)check(isfinite(f),"non-finite state");
    auto h=npyHeader(latentShape);auto file=CreateFileA(p.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    check(file!=INVALID_HANDLE_VALUE,"cannot create fresh "+p);DWORD out=0;bool ok=WriteFile(file,h.data(),128,&out,nullptr)&&out==128&&WriteFile(file,v.data(),ALL*4,&out,nullptr)&&out==ALL*4;
    CloseHandle(file);check(ok,"checkpoint write failed");
}
string path42(const string& key){check(!key.empty()&&key.size()<95&&key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==string::npos,"bad id");return "h3_cpp/build/"+key+".npy";}
void compareState(string a,string b,string base){
    auto x=npy(path42(a),latentShape,ALL),y=npy(path42(b),latentShape,ALL);Vec z(ALL);if(base!="-")z=npy(path42(base),latentShape,ALL);
    for(int m:{0,1,2}){int start=m==0?0:m==1?VS:VS+AS,end=m==0?VS:m==1?VS+AS:ALL;
        double xx=0,yy=0,xy=0,err=0,peak=0,norm=0;for(int i=start;i<end;i++){double u=x[i]-z[i],v=y[i]-z[i];xx+=u*u;yy+=v*v;xy+=u*v;err+=(u-v)*(u-v);peak=max(peak,abs(u-v));norm+=double(y[i])*y[i];}
        cout<<(m==0?"video":m==1?"audio":"pad")<<" state_l2="<<sqrt(err/max(norm,1e-30))<<" delta_l2="<<sqrt(err/max(yy,1e-30))<<" cosine="<<xy/sqrt(max(1e-30,xx*yy))<<" max="<<peak<<" ref_rms="<<sqrt(yy/(end-start))<<" actual_rms="<<sqrt(xx/(end-start))<<endl;
    }
}
float sigmaA(float s){float b=s/(12.f-11.f*s);return 3.f*b/(1.f+2.f*b);}
int patchIndex(int t,int c){return (c/4)*SP+(t/40)*160+(c/2%2)*80+(t%40)*2+c%2;}
float axis42(int i,int dim){float r=dim/sqrtf(80*46.f);return (i*(r/(dim/2))+(1.f-r)*.5f)*32.f;}
vector<float2> phases(const Vec& inv,int text){
    vector<float2> p;auto add=[&](float t,float h,float w){for(float a:{t,h,w})for(float f:inv)p.push_back(make_float2(cosf(a*f),sinf(a*f)));};
    for(int i=0;i<text;i++)add(float(i),0,0);for(int i=0;i<AT;i++)add(float(text+i%65),0,axis42(i<65?0:39,80));
    float cursor=float(text);for(int t=0;t<12;t++){for(int h=0;h<23;h++)for(int w=0;w<40;w++)add(cursor,axis42(h,46),axis42(w,80));cursor+=5.f/3*(t%5?4:1);}return p;
}
Vec small(Weights& model,string key,int n){
    auto& a=model.at(key);check((a.type==30||a.type==0)&&model.size(a)==U(n)*(a.type?2:4),key);Vec v(n);
    if(a.type==0)model.read(a,v.data(),4*n);else{vector<uint16_t> h(n);model.read(a,h.data(),2*n);for(int i=0;i<n;i++)v[i]=f32(unsigned(h[i])<<16);}return v;
}
template<typename T>T* upload(const vector<T>& v){auto p=device<T>(v.size());push(p,v.data(),v.size());return p;}
__global__ void bias42(float* y,const float* b,int m,int total,bool silu){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<total){float v=y[i]+b[i%m];y[i]=silu?v/(1.f+expf(-v)):v;}}
void linear32(Weights& m,string key,int rows,int cols,int n,float* x,float* y,bool silu=false){
    auto w=upload(small(m,key+".weight",rows*cols));auto b=upload(small(m,key+".bias",rows));
    float one=1,zero=0;cb(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,n,cols,&one,w,cols,x,cols,&zero,y,rows));
    bias42<<<(rows*n+255)/256,256>>>(y,b,rows,rows*n,silu);
    cu(cudaFree(w));cu(cudaFree(b));
}
