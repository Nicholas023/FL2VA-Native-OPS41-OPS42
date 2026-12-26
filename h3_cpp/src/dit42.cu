#include "op42_engine.cuh"
#include "op42_plan.cuh"
#include "op42_bench.cuh"
void sample42(Weights& w,int argc,char** argv){
    check(argc==9,"full CONDITION_PREFIX SCHEDULE_PREFIX START_KEY NEW_KEY FIRST END fast|safe|center");
    string c=argv[2],s=argv[3],dest=path42(argv[5]),mode=argv[8];int start=stoi(argv[6]),end=stoi(argv[7]);
    check(!fs::exists(dest)&&start>=0&&end>start&&end<=20&&(mode=="fast"||mode=="safe"||mode=="center"),"bad range/mode or output exists");
    U sz=fs::file_size(path42(c+"_tags"));check(sz>=132&&sz<=128+4*512,"token count");int text=int((sz-128)/4);
    auto tags=npy<int>(path42(c+"_tags"),to_string(text),text,"<i4");for(int v:tags)check(v==1,"only text-to-video supported");
    Vec cond=npy(path42(c+"_ctx"),to_string(text)+", 5120",text*5120),z=npy(path42(argv[4]),latentShape,ALL);
    auto t=Clock::now();cout<<"mode="<<mode<<" text="<<text<<" steps="<<start+1<<".."<<end<<endl;
    Schedule time(w,s+"_sigma",start,end);Engine engine(w,text,mode!="safe",mode=="center");engine.refine(cond);
    for(int i=start;i<end;i++)engine.step(i,z,time);saveState(dest,z);cout<<"saved="<<dest<<" total_s="<<seconds(t)<<endl;
}
int main(int argc,char** argv)try{
    Weights w;string mode=argc>1?argv[1]:"index";if(mode=="index"){w.describe();return 0;}
    if(mode=="compare"&&argc==5){compareState(argv[2],argv[3],argv[4]);return 0;}
    cu(cudaSetDevice(0));cb(cublasCreate(&handle));
    if(mode=="tune") tune42();else if(mode=="bench") bench(w); else if(mode=="fa"||mode=="fa-raw")flashTest(mode=="fa");else if(mode=="full")sample42(w,argc,argv);
    else throw runtime_error("unknown mode");
    cb(cublasDestroy(handle));cu(cudaDeviceSynchronize());return 0;
}catch(const exception& e){cerr<<"dit42: "<<e.what()<<endl;return 2;}
