// Independent Windows x64 verifier for the FL2VA DiT (GGUF v3, little endian).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include "h3_safetensors_header.hpp"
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
struct Stats {U count=0;int tensors=0;double err=0,ref=0,worst=0;string worstName;};
int main(int argc,char **argv) try {
    check(argc==3,"usage: check_fl2va.exe <GGUF> <original transformer directory>");
    ifstream gg(argv[1],ios::binary);U bytes=fs::file_size(argv[1]);
    check(getv<unsigned>(gg)==0x46554747 && getv<unsigned>(gg)==3,"expected GGUF v3");
    U count=getv<U>(gg),meta=getv<U>(gg),align=32;check(count==535&&meta<100000,"unexpected checkpoint");
    for(U i=0;i<meta;i++){string k=str(gg);unsigned t=getv<unsigned>(gg);if(k=="general.alignment"&&t==4) align=getv<unsigned>(gg);else skip(gg,t);}
    check(align&&align<=4096&&!(align&(align-1)),"alignment");map<string,Item> index;
    for(U i=0;i<count;i++){string k=str(gg);unsigned n=getv<unsigned>(gg);check(n>=1&&n<=4,k);Item a;while(n--)a.dims.push_back(getv<U>(gg));reverse(a.dims.begin(),a.dims.end());a.type=getv<unsigned>(gg);a.offset=getv<U>(gg);check(index.emplace(k,a).second,"duplicate "+k);}
    U start=(U(gg.tellg())+align-1)/align*align;map<unsigned,Stats> sums; Stats round16;vector<pair<U,U>> spans;int shards=0;U original=0;
    for(auto &e:fs::directory_iterator(argv[2])){
        if(e.path().extension()!=".safetensors")continue; ++shards;ifstream sf(e.path(),ios::binary);U size=fs::file_size(e.path()),n=readU64LE(sf);check(n<=16777216&&n+8<=size,"bad header");
        string h(n,0);sf.read(h.data(),n);vector<TensorInfo> info;JsonParser(h).parseHeader(info);
        for(auto &raw:info){
            const string &key=raw.name;auto it=index.find(key);check(it!=index.end(),"missing "+key+" first GGUF key: "+(index.empty()?string("none"):index.begin()->first));
            Item a=it->second;index.erase(it);check(raw.shape==a.dims,"shape "+key);unsigned t=a.type;
            check(t==0||t==30||t==8||t==14,"type "+to_string(t)+" "+key);
            U N=1;for(U v:a.dims){check(v&&v<10000000&&N<=1000000000/v,"dimension "+key);N*=v;}
            unsigned width=raw.dtype=="F32"?4:2;check(raw.dtype=="F32"||raw.dtype=="BF16",key);
            unsigned block=t==14?256:t==8?32:1, bs=t==14?210:t==8?34:t==0?4:2;
            check(N%block==0&&a.dims.back()%block==0&&raw.end>=raw.begin&&raw.end-raw.begin==N*width&&raw.end<=size-n-8,"source extent "+key);
            U packed=N/block*bs;check(a.offset%align==0&&start<=bytes&&a.offset<=bytes-start&&packed<=bytes-start-a.offset,"GGUF extent "+key);
            spans.emplace_back(a.offset,a.offset+packed);original+=N*width;bool demote=t==30&&width==4;auto &s=demote?round16:sums[t];s.tensors++;
            if(key.find("token_refiner.")==0||key.find("time_embedder.")==0)check(block==1,"protected layer "+key);
            double norm=0,delta=0;U blocks=N/block,take=min<U>(blocks,4096/block);
            // Sample disjoint start, center and end windows when possible.
            set<U> pos={0};if(blocks>=3*take){pos.insert((blocks-take)/2);pos.insert(blocks-take);}else take=blocks;
            for(U k:pos){
                vector<B> buf(take*bs),src(take*block*width);sf.seekg(8+n+raw.begin+k*block*width);gg.seekg(start+a.offset+k*bs);
                sf.read((char*)src.data(),src.size());gg.read((char*)buf.data(),buf.size());check(sf&&gg,"payload "+key);s.count+=take*block;
                if(demote){
                    check(key.find("patch_proj.")!=string::npos||key.find("text_proj.")!=string::npos,"unexpected demotion "+key);
                    for(U j=0;j<take;++j){
                        unsigned bits;memcpy(&bits,&src[4*j],4);unsigned bf=unsigned(buf[2*j])+(unsigned(buf[2*j+1])<<8);
                        check(isfinite(f32(bits))&&bf==((bits+0x7fffu+((bits>>16)&1))>>16),"BF16 round-to-nearest mismatch "+key);
                        double x=f32(bits),y=f32(bf<<16);norm+=x*x;delta+=(x-y)*(x-y);
                    }continue;
                }
                if(block==1){
                    if((t==0)!=(width==4)||buf!=src){
                        size_t j=0;while(j<min(src.size(),buf.size())&&buf[j]==src[j])++j;
                        cerr<<key<<" raw="<<raw.dtype<<" type="<<t<<" src_offset="<<8+n+raw.begin+k*width<<" gg_offset="<<start+a.offset+k*bs<<" first_mismatch="<<j<<" source/gguf (hex):";
                        for(size_t l=0;l<min<size_t>(16,min(src.size(),buf.size())-j);++l)cerr<<" "<<hex<<int(src[j+l])<<"/"<<int(buf[j+l]);cerr<<dec<<endl;
                        throw runtime_error("not byte-identical: "+key);
                    }
                    continue;
                }
                check(width==2,"quantized F32 "+key);for(U j=0;j<take*block;j++){
                    double x=f32((unsigned(src[2*j])+unsigned(src[2*j+1])*256)<<16),y=decode(buf.data()+(j/block)*bs,t,int(j%block));
                    check(isfinite(x)&&isfinite(y),"nonfinite "+key);norm+=x*x;delta+=(x-y)*(x-y);
                }
            }
            if(block>1||demote){double err=sqrt(delta/max(norm,1e-60));s.err+=delta;s.ref+=norm;if(err>s.worst){s.worst=err;s.worstName=key;}}
        }
    }
    check(index.empty()&&shards==13,"coverage");sort(spans.begin(),spans.end());U end=0;for(auto p:spans){check(p.first==end,"gap or overlap");end=(p.second+align-1)/align*align;}check(start+end==bytes||start+spans.back().second==bytes,"end of file");
    cout<<"shards="<<shards<<" tensors="<<count<<" raw_payload="<<original<<" gguf_file="<<bytes<<endl;
    for(auto &[type,s]:sums){ cout<<"type="<<type<<" tensors="<<s.tensors<<" sampled="<<s.count;
        if(s.ref>0)cout<<" relative_L2="<<sqrt(s.err/s.ref)<<" worst="<<s.worst<<" key="<<s.worstName;else cout<<" bytes_equal";cout<<endl; }
    if(round16.tensors)cout<<"F32_to_BF16 RNE tensors="<<round16.tensors<<" sampled="<<round16.count<<" worst="<<round16.worst<<" key="<<round16.worstName<<endl;
    check(sums[14].tensors==200&&sums[8].tensors>=50&&sums[14].worst<0.08&&sums[8].worst<0.04,"quantization policy or error bound");
    cout<<"PASS: layout and sampled values only"<<endl;return 0;
} catch(const exception &e){cerr<<"FAIL: "<<e.what()<<endl;return 1;}
