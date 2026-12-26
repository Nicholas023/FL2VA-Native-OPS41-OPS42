// Input contract: the joint Euler state is retained; only VAE channels 0..23 are decoded.
#pragma once
#include "h3_safetensors_header.hpp"
#include <map>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <chrono>
namespace op41 {
using std::string; using std::vector; using std::runtime_error;
using Clock=std::chrono::steady_clock;
inline double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
inline void ensure(bool b,const string& what){if(!b)throw runtime_error(what);}
struct Model {
    std::ifstream f; std::map<string,TensorInfo> ts; uint64_t off=0, readBytes=0;
    Model(){
        const char* p="models/MiniMax-H3/FL2VA/video_vae/model.safetensors";
        f.open(p,std::ios::binary); ensure(f.good(),"missing VAE");
        auto size=fs::file_size(p),len=readU64LE(f);
        ensure(len>0 && len<=1048576 && (off=8+len)<size,"VAE header length");
        string header(size_t(len),0);ensure(bool(f.read(header.data(),len)),"VAE header");
        vector<TensorInfo> list;JsonParser(header).parseHeader(list);
        for(auto& t:list){ensure(t.begin<t.end && t.end<=size-off,"bad tensor offsets");ts.emplace(t.name,t);}
    }
    void load(string key,vector<uint64_t> shape,float* dst){
        auto it=ts.find(key);ensure(it!=ts.end(),"missing "+key);const auto& t=it->second;
        size_t n=sizeof(float);for(auto d:shape)n*=d;
        ensure(t.dtype=="F32" && t.shape==shape && n==t.end-t.begin,"incompatible tensor: "+key);
        f.seekg(off+t.begin);ensure(bool(f.read(reinterpret_cast<char*>(dst),n)),"short VAE read: "+key);readBytes+=n;
    }
};
inline vector<float> latent(const fs::path& path){
    ensure(fs::file_size(path)==4416128,"bad latent size");
    std::ifstream f(path,std::ios::binary); string hdr(128,0);
    ensure(bool(f.read(hdr.data(),128)),"bad NPY header");
    const string spec("\x93NUMPY\x01\x00\x76\x00",10);
    ensure(hdr.substr(0,10)==spec && hdr.substr(10, hdr.find_last_not_of(" \n")-9)=="{'descr': '<f4', 'fortran_order': False, 'shape': (1, 25, 12, 46, 80, ), }","unsupported NPY dtype/order/shape");
    vector<float> z(25*12*46*80);ensure(bool(f.read(reinterpret_cast<char*>(z.data()),z.size()*4)),"short NPY");
    for(float a:z)ensure(std::isfinite(a),"nonfinite latent");return z;
}
}
