#define NOMINMAX
#include <windows.h>
#include <filesystem>
#include <iostream>
#include <chrono>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>
using namespace std;
namespace fs=std::filesystem;
using Args=vector<wstring>;
using Clock=chrono::steady_clock;
void require(bool ok,const char* why){if(!ok)throw runtime_error(why);}
wstring quote(const wstring &s){wstring r(1,34);size_t b=0;for(auto c:s){if(c==92){++b;continue;}
    r.append(c==34?2*b+1:b,92);r+=c;b=0;}r.append(2*b,92);r+=wchar_t(34);return r;}
void spaceCheck(){
    ULARGE_INTEGER freeBytes{};
    require(GetDiskFreeSpaceExW(L".",&freeBytes,nullptr,nullptr)!=0 && freeBytes.QuadPart>=5376ULL*1048576,"Keep 5 GiB plus 256 MiB margin");
    cerr<<"volume_free_MiB="<<freeBytes.QuadPart/1048576<<endl;
}
void run(const wstring& stage,const wstring& exe,const Args& argv){
    spaceCheck();
    wstring command=quote(exe); for(const auto& a:argv)command+=L" "+quote(a);
    STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
    const auto started=Clock::now();
    wcerr<<L"Starting "<<stage<<endl;
    require(CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,TRUE,0,nullptr,nullptr,&si,&pi)!=0,"cannot start native process");
    CloseHandle(pi.hThread); DWORD code=1;
    bool waited=WaitForSingleObject(pi.hProcess,INFINITE)==WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess,&code);
    CloseHandle(pi.hProcess);
    wcerr<<L"stage="<<stage<<L" exit="<<code<<L" seconds="<<chrono::duration<double>(Clock::now()-started).count()<<endl;
    require(waited && !code,"stage failed; existing outputs retained");
}

// Only a short, flat ASCII run id may be used in an artifact name.
bool valid(const wstring& s){
    return !s.empty() && s.size()<=40 && s.find_first_not_of(L"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")==wstring::npos;
}
void fresh(const wstring& path){
    if(fs::exists(path)){wcerr<<L"Existing output: "<<path<<endl;throw runtime_error("choose a new run id");}
}
void asset(const wstring& path, uintmax_t size=0){
    if(!fs::is_regular_file(path) || (size?fs::file_size(path)!=size:fs::file_size(path)==0)){
        wcerr<<L"Missing or invalid: "<<path<<endl;throw runtime_error("invalid input or incomplete output");
    }
}
int wmain(int argc,wchar_t** argv) try {
    if(argc<2 || wstring(argv[1])==L"--help"){
        cerr<<"ops42.exe ID [--prompt TEXT] [--seed N]\n"
              "  [--stage all|cond|10|20|finish|check] [--ffmpeg PATH]\n"
              "Run in the project root. Default: all stages; original 1-10, centered CUDA 11-20. Choose a fresh ID.\n";
        return argc<2?2:0;
    }
    wstring id=argv[1],stage=L"all",seed=L"12345",prompt;
    require(valid(id) && id.size()<=37 && id.substr(0,2)!=L"--","invalid run id");
    wstring ff=L"tools/ffmpeg.exe";
    bool givenSeed=false;
    for(int i=2;i<argc;i+=2){
        require(i+1<argc,"option needs value");wstring k=argv[i],v=argv[i+1];
        require(!v.empty(),"empty option");
        if(k==L"--stage")stage=v;
        else if(k==L"--ffmpeg")ff=v;
        else if(k==L"--seed"){seed=v;givenSeed=true;}
        else if(k==L"--prompt")prompt=v;
        else throw runtime_error("unknown option");
    }
    require(seed.size()<=10 && seed.find_first_not_of(L"0123456789")==wstring::npos && stoull(seed)<=2147483647,"seed out of range");
    seed=to_wstring(stoull(seed));
    require(prompt.size()<=4000,"prompt too long");
    const bool check=stage==L"check",all=stage==L"all" || check;
    const Args pipeline={L"cond",L"10",L"20",L"finish"};
    require(all || find(pipeline.begin(),pipeline.end(),stage)!=pipeline.end(),"unknown stage");
    require(prompt.empty() || all || stage==L"cond","supply prompt only for cond or all");
    require(!givenSeed || all || stage==L"10","supply seed only for 10 or all");
    const wstring key=L"ops42_"+id, videoId=L"42_"+id;
    const wstring base=L"h3_cpp/build/"+key+L"_",mp4=L"output/ops41_"+videoId+L"_720p.mp4";
    const wstring runFast=L"h3_cpp/build/run_fast.exe", decode=L"h3_cpp/build/guard41.exe",sample=L"h3_cpp/build/guard42.exe";
    const wstring cond=L"h3_cpp/ops41_cond.dgl",firstHalf=L"h3_cpp/ops42_10.dgl";
    auto tensor=[&](const wstring& k){return base+k+L".npy";};
    const auto start=Clock::now();
    require(fs::is_directory(L"output")&&fs::is_directory(L"h3_cpp/build"),"run from project root");
    HANDLE lock=CreateMutexW(nullptr,TRUE,L"Local\\H3FL2VAQuickRender4GB");
    require(lock && GetLastError()!=ERROR_ALREADY_EXISTS,"another render is active");spaceCheck();
    auto selected=[&](const wstring& s){return all || stage==s;};
    if(selected(L"finish")){asset(ff);asset(decode);asset(L"h3_cpp/build/decode41.exe");
        asset(L"models/MiniMax-H3/FL2VA/video_vae/model.safetensors");fresh(mp4);}
    if(selected(L"cond")||selected(L"10")){asset(runFast);asset(L"work/upstream/sdrelease/bin/sd-cli.exe");}
    if(selected(L"cond")){asset(cond);fresh(tensor(L"ctx"));fresh(tensor(L"tags"));}
    if(selected(L"10")){asset(firstHalf);fresh(tensor(L"sigma"));fresh(tensor(L"10"));}
    if(selected(L"20"))fresh(tensor(L"20"));
    if(selected(L"10")||selected(L"20")){
        asset(sample);asset(L"h3_cpp/build/dit42.exe");asset(L"h3_cpp/build/fl2va_dit_q6k_q8.gguf",31330787200ULL);
        asset(L"work/upstream/sdrelease/bin/ggml-base.dll");asset(L"work/upstream/sdrelease/bin/ggml-cuda.dll");
    }
    auto dgl=[&](bool text){
        Args a={L"-M",L"dgl",L"--max-ram",L"2.5",L"--max-vram",L"3",L"--flash-attn",L"on",L"--params-backend",L"disk",L"--script",text?cond:firstHalf};
        auto opt=[&](wstring k,wstring v){a.push_back(L"--dgl-arg");a.push_back(k+L"="+v);};
        opt(L"file_ctx",tensor(L"ctx"));opt(L"file_tags",tensor(L"tags"));
        if(text){if(!prompt.empty())opt(L"prompt",prompt);}else{opt(L"file_10",tensor(L"10"));opt(L"file_sigma",tensor(L"sigma"));opt(L"seed",seed);}
        if(check)a.push_back(L"--check");run(text?L"cond":L"10",runFast,a);
    };
    if(selected(L"cond"))dgl(true);
    if(!check && stage!=L"finish"){asset(tensor(L"ctx"));asset(tensor(L"tags"));}
    if(selected(L"10")){
        dgl(false);
        if(!check){asset(tensor(L"10"),4416128);asset(tensor(L"sigma"),212);}
    }
    if(!check){
        if(selected(L"20")){
            asset(tensor(L"10"),4416128);asset(tensor(L"sigma"),212);fresh(tensor(L"20"));
            run(L"20",sample,{L"full",key,key,key+L"_10",key+L"_20",L"10",L"20",L"center"});
            asset(tensor(L"20"),4416128);
        }
        if(selected(L"finish")){asset(tensor(L"20"),4416128);fresh(mp4);run(L"finish",decode,{tensor(L"20"),videoId,ff});asset(mp4);wcout<<mp4<<endl;}
    }
    ReleaseMutex(lock);CloseHandle(lock);
    cerr<<"ops42_seconds="<<chrono::duration<double>(Clock::now()-start).count()<<endl;return 0;
}catch(const exception& e){cerr<<"ops42: "<<e.what()<<endl;return 2;}
