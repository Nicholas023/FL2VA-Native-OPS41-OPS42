#pragma once
// Independent Windows x64 verifier for the FL2VA DiT (GGUF v3, little endian).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <fstream>
#include <filesystem>
#include <vector>
#include <string>
#include <cstdint>
namespace fs=std::filesystem;
using namespace std;
using U=uint64_t;
using B=unsigned char;
void check(bool ok,const string &msg){ if(!ok) throw runtime_error(msg); }
template<class T> T getv(ifstream &f){ T x{}; f.read(reinterpret_cast<char*>(&x),sizeof x); check(bool(f),"truncated input");return x; }
string str(ifstream &f){ U n=getv<U>(f);check(n<1048576,"string length");string s(n,0);f.read(s.data(),n);check(bool(f),"short string");return s; }
void skip(ifstream &f,unsigned k,int depth=0){
    static const int sz[]={1,1,2,2,4,4,4,1,0,0,8,8,8};check(k<13&&depth<4,"metadata type");
    if(k==8){str(f);return;}if(k==9){unsigned tag=getv<unsigned>(f);U n=getv<U>(f);check(n<10000000,"array length");while(n--)skip(f,tag,depth+1);return;}
    f.seekg(sz[k],ios::cur);
}
struct Item{ vector<U> dims; unsigned type; U offset; };
float f32(unsigned x){float v;memcpy(&v,&x,4);return v;}
float halfval(const B *p){int h=p[0]+256*p[1],e=(h>>10)&31;check(e!=31,"non-finite scale");return ldexpf(float((h&1023)+(e?1024:0)),(e?e:1)-25)*(h&32768?-1.f:1.f);}
float decode(const B *b,unsigned t,int i){
    if(t==8) return halfval(b)*int(int8_t(b[2+i]));
    // Q6_K: two 128-value halves, each with four interleaved 32-value lanes.
    int h=i/128,l=i%32,g=(i/32)%4;
    int lo=(b[h*64+(g%2)*32+l]>>(g>=2?4:0))&15;
    int hi=(b[128+h*32+l]>>(2*g))&3;
    return halfval(b+208)*int(int8_t(b[192+i/16]))*(lo+16*hi-32);
}
struct Weights {
    map<string,Item> index; ifstream gg; U start=0,bytes=0,readBytes=0;
    static U size(const Item& a){
        U n=1;for(auto d:a.dims){check(d&&n<=1000000000ULL/d,"bad dimensions");n*=d;}
        U q=a.type==14?256:a.type==8?32:1; U sz=a.type==14?210:a.type==8?34:a.type==30?2:a.type==0?4:0;
        check(sz && a.dims.back()%q==0,"GGUF unsupported dtype or row width");return n/q*sz;
    }
    Weights(){
        const char* path="h3_cpp/build/fl2va_dit_q6k_q8.gguf";
        gg.open(path,ios::binary);bytes=fs::file_size(path);check(bytes==31330787200ULL,"need repacked FL2VA Q6_K/Q8_0");
    check(getv<unsigned>(gg)==0x46554747 && getv<unsigned>(gg)==3,"expected GGUF v3");
    U count=getv<U>(gg),meta=getv<U>(gg),align=32;check(count==535&&meta<100000,"unexpected checkpoint");
    for(U i=0;i<meta;i++){string k=str(gg);unsigned t=getv<unsigned>(gg);if(k=="general.alignment"&&t==4) align=getv<unsigned>(gg);else skip(gg,t);}
    check(align&&align<=4096&&!(align&(align-1)),"alignment");
    for(U i=0;i<count;i++){string k=str(gg);unsigned n=getv<unsigned>(gg);check(n>=1&&n<=4,k);Item a;while(n--)a.dims.push_back(getv<U>(gg));reverse(a.dims.begin(),a.dims.end());a.type=getv<unsigned>(gg);a.offset=getv<U>(gg);check(index.emplace(k,a).second,"duplicate "+k);}
    start=(U(gg.tellg())+align-1)/align*align;
        check(start<=bytes,"invalid header");
        vector<pair<U,U>> spans;for(auto& [key,a]:index){
            U n=size(a);check(a.offset%align==0 && a.offset<=bytes-start && n<=bytes-start-a.offset,"bounds "+key);
            spans.emplace_back(a.offset,a.offset+n);
        }
        sort(spans.begin(),spans.end());for(size_t i=1;i<spans.size();i++) check(spans[i-1].second<=spans[i].first,"overlapping tensors");
    }
    const Item& at(const string& key){auto it=index.find(key);check(it!=index.end(),"missing "+key);return it->second;}
    void read(const Item& a,void* dest,U cap,U offset=0,U take=0){
        U bytesHere=size(a);if(!take)take=bytesHere;check(offset<=bytesHere&&take<=bytesHere-offset&&take<=cap,"range");
        gg.seekg(start+a.offset+offset);check(bool(gg.read((char*)dest,take)),"short weight read");readBytes+=take;
    }
    void describe(){
        U total=0;for(const auto& [k,a]:index){total+=size(a);if(k.find("blocks.")==string::npos || k.find("blocks.0.")!=string::npos){
            cout<<k<<" type="<<a.type<<" shape=";for(auto d:a.dims)cout<<d<<" ";cout<<"offset="<<a.offset<<endl;}}
        cout<<"tensors="<<index.size()<<" bytes="<<total<<endl;
    }
};
