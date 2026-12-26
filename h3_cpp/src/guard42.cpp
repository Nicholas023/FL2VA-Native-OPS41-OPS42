#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <iostream>
#include <algorithm>
#include <string>
#include <chrono>
#include <filesystem>
using namespace std;
struct Mem { unsigned long long total,free,used; };
// Free bytes on the project volume, including any per-user quota. Fail closed.
static unsigned long long remaining() {
    ULARGE_INTEGER n{}; return GetDiskFreeSpaceExW(L".",&n,nullptr,nullptr)?n.QuadPart:0;
}
struct Nv {
    struct Rates {unsigned gpu,mem;};
    using Util=int(*)(void*,Rates*);using Traffic=int(*)(void*,unsigned,unsigned*);
    Util activity=nullptr;
    Traffic traffic=nullptr;
    unsigned long long busy=0,memBusy=0,rx=0;unsigned ticks=0,rxTicks=0;
    void sample(){
        Rates r{};unsigned rate=0;
        if(dev && activity && !activity(dev,&r)){busy+=r.gpu;memBusy+=r.mem;++ticks;}
        if(dev && traffic && !traffic(dev,1,&rate)){rx+=rate;++rxTicks;}
    }
    void report(){
        if(ticks)cerr<<" GPU_busy_pct="<<double(busy)/ticks<<" GPU_mem_busy_pct="<<double(memBusy)/ticks;
        if(rxTicks)cerr<<" PCIe_RX_sample_KiBs="<<double(rx)/rxTicks;
    }
    HMODULE dll=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    void *dev=nullptr;
    template<class F> F load(const char *s){return dll?reinterpret_cast<F>(GetProcAddress(dll,s)):nullptr;}
    using Simple=int(*)();using GetDev=int(*)(unsigned,void**);using Query=int(*)(void*,Mem*);
    Query query=load<Query>("nvmlDeviceGetMemoryInfo");bool ready=false;
    Nv(){activity=load<Util>("nvmlDeviceGetUtilizationRates");traffic=load<Traffic>("nvmlDeviceGetPcieThroughput");auto init=load<Simple>("nvmlInit_v2");auto find=load<GetDev>("nvmlDeviceGetHandleByIndex_v2");
        if(init&&find&&query&&init()==0){ready=true;if(find(0,&dev))dev=nullptr;}}
    unsigned long long used(){Mem m{};return dev&&query(dev,&m)==0?m.used:0;}
    ~Nv(){if(ready){auto end=load<Simple>("nvmlShutdown");if(end)end();}if(dll)FreeLibrary(dll);}
};
wstring quote(const wstring &s){wstring r(1,34);size_t b=0;for(auto c:s){if(c==92){++b;continue;}
    r.append(c==34?2*b+1:b,92);r+=c;b=0;}r.append(2*b,92);r+=wchar_t(34);return r;}
int fail(const char *s){cerr<<s<<" Win32="<<GetLastError()<<endl;return 2;}
int wmain(int argc,wchar_t **argv){
    if(argc<2){cerr<<"usage: guard42.exe index | bench | tune | fa | fa-raw | compare ... | full ..."<<endl;return 2;}
    wchar_t path[32767];DWORD n=GetEnvironmentVariableW(L"PATH",path,32767);
    if(!n || n>=32767)return fail("PATH");
    wchar_t cuda[32767];
    DWORD len=GetEnvironmentVariableW(L"H3_CUDA",cuda,32767);
    if(!len)len=GetEnvironmentVariableW(L"CUDA_PATH_V12_6",cuda,32767);
    if(len>=32767)return fail("CUDA root too long");
    wstring root=len?wstring(cuda):L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.6";
    if(!SetEnvironmentVariableW(L"PATH",(root+L"\\bin;"+path).c_str()))return fail("CUDA path");
    const wchar_t *exe=L"h3_cpp/build/dit42.exe";wstring cmd=quote(exe);
    const bool limited=wstring(argv[1])==L"tune" || wstring(argv[1])==L"bench" || wstring(argv[1])==L"fa" || wstring(argv[1])==L"fa-raw" || wstring(argv[1])==L"full";
    for(int i=1;i<argc;++i){wstring a(argv[i]);if((a==L"-o"||a==L"--output")&&i+1<argc&&filesystem::exists(argv[i+1])){cerr<<"Refusing existing output"<<endl;return 3;}cmd+=L" "+quote(a);}
    MEMORYSTATUSEX sys{};sys.dwLength=sizeof(sys);if(!GlobalMemoryStatusEx(&sys))return fail("memory");
    constexpr unsigned long long Mi=1048576;auto low=sys.ullAvailPhys;Nv nv;auto baseline=nv.used(),gpu=baseline;
    cerr<<"profile begin host_available_MiB="<<low/Mi<<" gpu_used_MiB="<<baseline/Mi<<" interval_ms=200"<<endl;
    auto freeMin=remaining(); cerr<<"project_volume_free_MiB="<<freeMin/Mi<<endl;
    if(wstring(argv[1])==L"full"&&(!baseline||baseline>555*Mi)){cerr<<"GPU busy or telemetry unavailable"<<endl;return 7;}
    if(freeMin<5376*Mi){cerr<<"Refusing start: keep 5 GiB plus 256 MiB working margin"<<endl;return 7;}
    if(argc==2 && wstring(argv[1])==L"--memory-status"){
        cerr<<"commit_available_MiB="<<sys.ullAvailPageFile/Mi<<endl;return 0;
    }
    // Disk-backed streaming can still commit more than its working set.
    const auto threshold=(wstring(argv[1])==L"full"?3072:limited?1792:3072)*Mi;
    auto ready=[&](){return sys.ullAvailPhys>=threshold && sys.ullAvailPageFile>=8192*Mi;};
    if(!ready()){
        cerr<<"Waiting for "<<threshold/Mi<<" MiB RAM and 8192 MiB commit headroom"<<endl;
        for(int i=0;i<45 && !ready();++i){
            Sleep(1000);if(!GlobalMemoryStatusEx(&sys))return fail("memory");
        }
        if(!ready()){cerr<<"Insufficient available memory: RAM="<<sys.ullAvailPhys/Mi<<" commit="<<sys.ullAvailPageFile/Mi<<endl;return 4;}
        low=sys.ullAvailPhys;
    }
    cerr<<"ready RAM_MiB="<<low/Mi<<" commit_available_MiB="<<sys.ullAvailPageFile/Mi<<endl;
    unsigned pressure=0;
    HANDLE job=CreateJobObjectW(nullptr,nullptr);if(!job)return fail("job");
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION j{};j.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if(!SetInformationJobObject(job,JobObjectExtendedLimitInformation,&j,sizeof(j)))return fail("job limit");
    STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};auto start=chrono::steady_clock::now();
    if(!CreateProcessW(exe,cmd.data(),nullptr,nullptr,TRUE,CREATE_SUSPENDED,nullptr,nullptr,&si,&pi))return fail("create");
    if(limited){
        // Restrict only this suspended child. Never trim unrelated applications.
        const SIZE_T cap=min<SIZE_T>(limited && wstring(argv[1])==L"full" ? 3072*Mi : 2048*Mi,low-768*Mi);
        if(!SetProcessWorkingSetSizeEx(pi.hProcess,32*Mi,cap,QUOTA_LIMITS_HARDWS_MAX_ENABLE)){
            DWORD e=GetLastError();TerminateProcess(pi.hProcess,5);WaitForSingleObject(pi.hProcess,INFINITE);
            CloseHandle(pi.hThread);CloseHandle(pi.hProcess);CloseHandle(job);SetLastError(e);return fail("cap");
        }
        cerr<<"working_set_cap_MiB="<<cap/Mi<<endl;
    }
    if(!AssignProcessToJobObject(job,pi.hProcess)||ResumeThread(pi.hThread)==DWORD(-1)){DWORD e=GetLastError();TerminateProcess(pi.hProcess,5);WaitForSingleObject(pi.hProcess,INFINITE);SetLastError(e);return fail("start");}
    CloseHandle(pi.hThread);SIZE_T peak=0,priv=0;unsigned reads=0;
    for(;;){PROCESS_MEMORY_COUNTERS_EX p{};p.cb=sizeof(p);if(GetProcessMemoryInfo(pi.hProcess,reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&p),sizeof(p))){peak=max(peak,p.PeakWorkingSetSize);priv=max(priv,p.PrivateUsage);++reads;}
        if(GlobalMemoryStatusEx(&sys)){
            low=min(low,sys.ullAvailPhys);
            pressure=(sys.ullAvailPhys<640*Mi || sys.ullAvailPageFile<1536*Mi)?pressure+1:0;
            if(pressure>=10 || sys.ullAvailPageFile<768*Mi){
                cerr<<"Stopped this render because of memory pressure"<<endl;
                TerminateJobObject(job,6);WaitForSingleObject(pi.hProcess,5000);
                CloseHandle(pi.hProcess);CloseHandle(job);return 6;
            }
        }
        const auto current=nv.used();gpu=max(gpu,current);nv.sample();
        if(wstring(argv[1])==L"full" && (!current || gpu>3700*Mi)){cerr<<"Stopping: GPU telemetry lost or above 3700 MiB total GPU memory"<<endl;TerminateJobObject(job,8);WaitForSingleObject(pi.hProcess,5000);CloseHandle(pi.hProcess);CloseHandle(job);return 8;}
        if(reads%5==0){
            freeMin=min(freeMin,remaining());
            if(freeMin<5120*Mi){
                cerr<<"Stopping this job: below volume reserve"<<endl;
                TerminateJobObject(job,7);WaitForSingleObject(pi.hProcess,5000);
                CloseHandle(pi.hProcess);CloseHandle(job);return 7;
            }
        }
        DWORD w=WaitForSingleObject(pi.hProcess,200);if(w==WAIT_OBJECT_0)break;if(w!=WAIT_TIMEOUT){CloseHandle(job);return fail("wait");}}
    IO_COUNTERS io{};cerr<<"telemetry min_free_MiB="<<freeMin/Mi;nv.report();
    if(GetProcessIoCounters(pi.hProcess,&io))cerr<<" process_read_MiB="<<io.ReadTransferCount/Mi<<" process_write_MiB="<<io.WriteTransferCount/Mi;
    cerr<<endl;
    DWORD code=1;GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);CloseHandle(job);
    cerr<<"profile end exit="<<code<<" elapsed_s="<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<" peak_working_set_MiB="<<peak/Mi<<" sampled_private_peak_MiB="<<priv/Mi<<" system_min_available_MiB="<<low/Mi<<" sampled_gpu_global_peak_MiB="<<gpu/Mi<<" samples="<<reads<<endl;
    if(!gpu)cerr<<"NVML unavailable; GPU memory unknown"<<endl;return int(code);
}
