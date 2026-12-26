// Reversible FL2VA GGUF row permutation. Only the locally converted file is writable.
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <iomanip>
#include <sstream>
#pragma comment(lib,"bcrypt.lib")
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
using Buf=vector<B>;using Sum=array<B,32>;
const char *model="h3_cpp/build/fl2va_dit_q6k_q8.gguf", *backup="h3_cpp/build/qkv_original.v1.bin";
Sum sha(const Buf& v){Sum a{};check(v.size()<UINT32_MAX && BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,const_cast<B*>(v.data()),ULONG(v.size()),a.data(),32)==0,"sha256");return a;}
string hexsum(Sum s){ostringstream q;for(auto a:s)q<<hex<<setfill('0')<<setw(2)<<int(a);return q.str();}
struct File{HANDLE h=INVALID_HANDLE_VALUE;File(const char*p,DWORD access,DWORD how){
 h=CreateFileA(p,access,0,nullptr,how,FILE_FLAG_OPEN_REPARSE_POINT,nullptr);check(h!=INVALID_HANDLE_VALUE,string("lock/open ")+p+" "+to_string(GetLastError()));
 BY_HANDLE_FILE_INFORMATION a{};check(GetFileInformationByHandle(h,&a)&&a.nNumberOfLinks==1&&!(a.dwFileAttributes&(FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_DIRECTORY)),"unsafe target");}
 ~File(){if(h!=INVALID_HANDLE_VALUE)CloseHandle(h);}void seek(U offset){LARGE_INTEGER d{};d.QuadPart=offset;check(SetFilePointerEx(h,d,nullptr,FILE_BEGIN),"seek");}
 void read(void*p,size_t n){DWORD got=0;check(n<UINT32_MAX&&ReadFile(h,p,DWORD(n),&got,nullptr)&&got==n,"read");}
 void write(const void*p,size_t n){DWORD got=0;check(n<UINT32_MAX&&WriteFile(h,p,DWORD(n),&got,nullptr)&&got==n,"write");}
 void flush(){check(FlushFileBuffers(h),"flush");}
};
struct Span{U pos,len;bool refiner;};
Buf permute(const Buf& in){check(in.size()%168==0,"lane size");const size_t lane=in.size()/168;Buf out(in.size());
 for(size_t h=0;h<56;++h)for(size_t k=0;k<3;++k)memcpy(out.data()+(k*56+h)*lane,in.data()+(h*3+k)*lane,lane);return out;}
int main(int argc,char** argv)try{
 check(argc==2,"plan | backup | status | apply | trunk | restore");string mode=argv[1];bool edit=mode=="apply"||mode=="trunk"||mode=="restore";check(edit||mode=="backup"||mode=="plan"||mode=="status","mode");
 ifstream gg(model,ios::binary);U bytes=fs::file_size(model);check(bytes==31330787200ULL,"unexpected file");
    check(getv<unsigned>(gg)==0x46554747 && getv<unsigned>(gg)==3,"expected GGUF v3");
    U count=getv<U>(gg),meta=getv<U>(gg),align=32;check(count==535&&meta<100000,"unexpected checkpoint");
    for(U i=0;i<meta;i++){string k=str(gg);unsigned t=getv<unsigned>(gg);if(k=="general.alignment"&&t==4) align=getv<unsigned>(gg);else skip(gg,t);}
    check(align&&align<=4096&&!(align&(align-1)),"alignment");map<string,Item> index;
    for(U i=0;i<count;i++){string k=str(gg);unsigned n=getv<unsigned>(gg);check(n>=1&&n<=4,k);Item a;while(n--)a.dims.push_back(getv<U>(gg));reverse(a.dims.begin(),a.dims.end());a.type=getv<unsigned>(gg);a.offset=getv<U>(gg);check(index.emplace(k,a).second,"duplicate "+k);}
    U start=(U(gg.tellg())+align-1)/align*align;
 check(start<1024*1024,"bounds");gg.close();vector<Span> spans;vector<pair<U,U>> ranges;U total=0;
 for(const auto& kv:index){auto a=kv.second;U elems=1;for(auto dim:a.dims){check(dim>0&&elems<=1000000000ULL/dim,"dimensions");elems*=dim;}
 U unit=a.type==0?4:a.type==30?2:a.type==8?34:a.type==14?210:0;U block=a.type==8?32:a.type==14?256:1;U n=elems/block*unit;
 check(unit&&elems%block==0&&a.offset%align==0&&a.offset<bytes-start&&n<=bytes-start-a.offset,"range");ranges.emplace_back(a.offset,a.offset+n);}
 sort(ranges.begin(),ranges.end());for(size_t i=1;i<ranges.size();++i)check(ranges[i-1].second<=ranges[i].first,"overlap");
 for(int i=0;i<52;i++){bool ref=i>=50;string key=string(ref?"token_refiner.":"")+"blocks."+to_string(i%50)+".attn.qkv_proj.weight";const auto& a=index.at(key);
 check(a.dims==vector<U>{21504,5376} && a.type==(ref?30u:14u),key);U n=21504ULL*(ref?10752:4410);spans.push_back({start+a.offset,n,ref});total+=n;}
 cout<<"matrices="<<spans.size()<<" protected_bytes="<<total<<" available="<<fs::space("h3_cpp/build").available<<endl;
 if(mode=="plan")return 0;bool create=mode=="backup";if(create)check(fs::space("h3_cpp/build").available>total+4294967296ULL,"reserve 4GiB");
 File target(model,GENERIC_READ|(edit?GENERIC_WRITE:0),OPEN_EXISTING);Buf header(start);target.read(header.data(),header.size());auto tag=sha(header);cout<<"header="<<hexsum(tag)<<endl;
 File bak(backup,GENERIC_READ|(create?GENERIC_WRITE:0),create?CREATE_NEW:OPEN_EXISTING);
 if(create){bak.write(tag.data(),32);for(auto s:spans){Buf b(s.len);target.seek(s.pos);target.read(b.data(),b.size());auto sum=sha(b);bak.write(sum.data(),32);bak.write(b.data(),b.size());}bak.flush();}
 LARGE_INTEGER len{};check(GetFileSizeEx(bak.h,&len)&&U(len.QuadPart)==total+53*32,"backup length");
 auto pass=[&](bool doWrite,bool finalCheck){bak.seek(0);Sum sig{};bak.read(sig.data(),32);check(sig==tag,"wrong backup");int raw=0,converted=0,unknown=0,changed=0;
 for(auto s:spans){Buf before(s.len),now(s.len);bak.read(sig.data(),32);bak.read(before.data(),before.size());check(sha(before)==sig,"backup corrupt");target.seek(s.pos);target.read(now.data(),now.size());auto after=permute(before);
 if(now==before)raw++;else if(now==after)converted++;else unknown++;
 if(create)check(now==before,"backup compare failed");if(mode!="restore")check(!unknown,"unknown model state; do not apply");
 const Buf& wanted=(mode=="apply"||(mode=="trunk"&&!s.refiner))?after:before;
 if(doWrite && now!=wanted){target.seek(s.pos);target.write(wanted.data(),wanted.size());target.flush();target.seek(s.pos);target.read(now.data(),now.size());check(now==wanted,"write verification");++changed;}
 if(finalCheck)check(now==wanted,"final check");}
 cout<<"raw="<<raw<<" reordered="<<converted<<" other="<<unknown<<" writes="<<changed<<endl;};
 pass(false,false);if(edit){pass(true,false);pass(false,true);}cout<<"PASS "<<mode<<endl;return 0;
}catch(const exception& e){cerr<<"FAIL: "<<e.what()<<endl;return 1;}
