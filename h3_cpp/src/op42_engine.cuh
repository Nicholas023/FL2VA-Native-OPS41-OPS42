#pragma once
#include "op42_plan.cuh"
constexpr int TILE=4096, MAXW=2*F*D;
// The compressed read for block L+1 overlaps GEMM and attention for block L.
// Two pinned host slots and one compressed GPU slot with an independent DMA stream. Each read completes before DMA.
struct Block {
    Weights& w;B* pinned=nullptr;B* raw;U cap=0,nbytes=0;string p;future<void> pending;map<string,U> offset;
    explicit Block(Weights& m,B* shared):w(m),raw(shared){}
    void load(string name,bool withTime=false){
        p=name;offset.clear();nbytes=0;vector<pair<U,string>> items;
        for(string s:{"attn.k_norm","attn.q_norm","norm1","norm2","attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2"}){
            auto key=p+s+".weight";items.emplace_back(w.at(key).offset,key);}
        sort(items.begin(),items.end());for(auto& item:items){offset[item.second]=nbytes;nbytes+=w.size(w.at(item.second));}
        check(nbytes<=317000000||p.find("token_refiner.")==0,"large block");
        if(withTime){
            string key=p+"adaln_proj.linear";auto& mat=w.at(key+".weight");auto& bias=w.at(key+".bias");
            check(mat.type==8&&mat.dims==vector<U>{ROWS,TD}&&bias.type==30&&bias.dims==vector<U>{ROWS},key);
            // Append after all main tensors so their offsets in the smaller device slot stay unchanged.
            for(auto suffix:{".bias",".weight"}){auto id=key+suffix;offset[id]=nbytes;nbytes+=w.size(w.at(id));items.emplace_back(w.at(id).offset,id);}
            sort(items.begin(),items.end());
        }
        if(cap<nbytes){if(pinned)cu(cudaFreeHost(pinned));pinned=nullptr;cap=nbytes;check(cap<900000000,"refiner bounds");cu(cudaMallocHost(&pinned,cap));}
        pending=async(launch::async,[this,items](){for(auto& e:items){auto off=offset.at(e.second);w.read(w.at(e.second),pinned+off,nbytes-off);}});
    }
    void prepare(Schedule& s,int layer,H* matrix,H* out,float* bias){
        const auto key=p+"adaln_proj.linear";auto b=(const uint16_t*)(pinned+offset.at(key+".bias"));
        Vec values(ROWS);for(int j=0;j<ROWS;j++)values[j]=f32(unsigned(b[j])<<16);push(bias,values.data(),ROWS);
        s.prepare(layer,pinned+offset.at(key+".weight"),raw,matrix,reinterpret_cast<float*>(out),bias);
    }
    const B* at(string key,int n,unsigned type=30){const Item& a=w.at(p+key+".weight");
        check(a.type==type&&accumulate(a.dims.begin(),a.dims.end(),U(1),multiplies<U>())==U(n),key);return pinned+offset.at(p+key+".weight");}
    void norm(float* dest,string key,int n){auto src=(const uint16_t*)at(key,n);Vec a(n);for(int i=0;i<n;i++)a[i]=f32(unsigned(src[i])<<16);push(dest,a.data(),n);}
    ~Block(){if(pending.valid())pending.wait();if(pinned)cudaFreeHost(pinned);}
};
struct Engine {
    Weights& w;GG gg;Projections proj{TILE};int text,total;bool fast,centered;float *x,*norm,*mods,*ctx;H *work,*out,*up,*matrix;float2* pe;
    Engine(Weights& model,int length,bool fp16,bool center):w(model),text(length),total(text+AT+VT),fast(fp16),centered(center){
        x=device<float>(total*D);ctx=device<float>(text*D);norm=device<float>(D*2+256);mods=device<float>(ROWS);
        pe=upload(phases(small(w,"rope.inv_freq",16),text));matrix=device<H>(MAXW);
        work=device<H>(TILE*INNER);out=device<H>(TILE*F*2);up=device<H>(F*((total+TILE-1)/TILE)*TILE);
    }
    ~Engine(){for(void* p:array<void*,9>{x,ctx,norm,mods,pe,matrix,work,out,up})cudaFree(p);}
    template<class Fn> void tiles(int n,Fn fn){for(int b=0;b<n;b+=TILE)fn(b,min(n-b,TILE));}
    void layers(int step,Schedule* time){
        bool ref=!time;int n=ref?text:total,depth=ref?2:50;const float* modulation=ref?nullptr:mods;
        Attention a(gg,n,centered&&!ref);B* shared=device<B>(ref?2*MAXW:317000000);
        cudaStream_t copy;cu(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));Block even(w,shared),odd(w,shared);auto name=[&](int l){return string(ref?"token_refiner.blocks.":"blocks.")+to_string(l)+".";};
        bool prepare=time && step==time->first;auto t=Clock::now();even.load(name(0),prepare);
        for(int l=0;l<depth;l++){
            Block& block=l%2?odd:even;Block& next=l%2?even:odd;
            Event events[10];double cpu=seconds(t);block.pending.get();double wait=seconds(t)-cpu;
            if(!ref&&l+1<depth)next.load(name(l+1),prepare);
            if(prepare)block.prepare(*time,l,matrix,out,mods);
            events[0].record();block.norm(norm,"norm1",D);block.norm(norm+D,"norm2",D);block.norm(norm+2*D,"attn.q_norm",128);block.norm(norm+2*D+128,"attn.k_norm",128);
            if(time)push(mods,time->mods(l,step),ROWS);
            // Queue compressed transfers in compute order. Each weight is consumed exactly once.
            Event h2d[4];int slot=0;unsigned type=ref?30:14;
            if(!ref)for(string k:{"attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2"}){
                auto key=block.p+k+".weight";U off=block.offset.at(key);auto bytes=w.size(w.at(key));
                cu(cudaMemcpyAsync(shared+off,block.pinned+off,bytes,cudaMemcpyHostToDevice,copy));h2d[slot++].record(copy);
            }
            slot=0;auto project=[&](string key,int m,int k){
                const B* src=block.at(key,m*k,type);auto& item=w.at(block.p+key+".weight");check(item.dims==vector<U>{U(m),U(k)},key);
                U size=w.size(item);check(size<=U(ref?2*MAXW:128000000),key);B* ptr=block.raw;
                if(ref)cu(cudaMemcpyAsync(ptr,src,size,cudaMemcpyHostToDevice));
                else{cu(cudaStreamWaitEvent(0,h2d[slot++].e,0));ptr+=src-block.pinned;}
                unpack(ptr,matrix,type,m*k);
            };
            project("attn.qkv_proj",INNER*3,D);events[1].record();
            tiles(n,[&](int b,int r){
                normalize<<<r,256>>>(x+b*D,norm,modulation,work,nullptr,text,b,0,1.f/128);
                proj.dense(matrix,work,out,3*INNER,r,D,fast&&!ref);
                split42<<<(r*NH+7)/8,256>>>(out,a.q,a.k,a.v,ref?nullptr:pe,norm+2*D,norm+2*D+128,b,r,n);
            });
            events[2].record();a.run();events[3].record();project("attn.out_proj",D,INNER);events[4].record();
            tiles(n,[&](int b,int r){
                castH<<<(r*INNER+255)/256,256>>>(a.out+b*INNER,work,r*INNER);
                proj.dense(matrix,work,out,D,r,INNER,fast&&!ref);
                residual<<<(r*D+255)/256,256>>>(x+b*D,out,modulation,text,b,2,r*D,128);
            });
            events[5].record();project("mlp.fc1",F*2,D);events[6].record();
            tiles(n,[&](int b,int r){
                normalize<<<r,256>>>(x+b*D,norm+D,modulation,work,nullptr,text,b,3,1.f/128);
                proj.dense(matrix,work,out,2*F,r,D,fast&&!ref);
                swiglu42<<<(r*F+255)/256,256>>>(out,up+b*F,r*F);
            });
            events[7].record();project("mlp.fc2",D,F);events[8].record();
            if(ref && l+1<depth){cu(cudaStreamSynchronize(0));swap(block.pinned,next.pinned);swap(block.cap,next.cap);next.load(name(l+1));}
            tiles(n,[&](int b,int r){proj.dense(matrix,up+b*F,out,D,r,F,fast&&!ref);
                residual<<<(r*D+255)/256,256>>>(x+b*D,out,modulation,text,b,5,r*D,128);});
            events[9].record();events[9].wait();if(!ref && l==20){cout<<"layer="<<l<<" stall_s="<<wait<<" stages_ms=";for(int j=1;j<=9;j++)cout<<events[j].ms(events[j-1])<<",";cout<<endl;}
            cu(cudaGetLastError());if(!ref&&(l==0||l==9||l==49)){cu(cudaDeviceSynchronize());size_t freeB,allB;cu(cudaMemGetInfo(&freeB,&allB));
                cout<<"step="<<step+1<<" layer="<<l+1<<" seconds="<<seconds(t)<<" free_gpu_MiB="<<freeB/1048576<<endl;}
        }
        cu(cudaStreamDestroy(copy));cu(cudaFree(shared));
    }
    void refine(const Vec& raw){
        auto t=Clock::now();auto& a=w.at("condition_proj.weight");check(a.type==8&&a.dims==vector<U>{D,5120},"condition weight");
        vector<B> h(w.size(a));w.read(a,h.data(),h.size());B* p=upload(h);unpack(p,matrix,8,D*5120);
        auto r=upload(raw);castH<<<(text*5120+255)/256,256>>>(r,work,text*5120);mm(matrix,work,x,D,text,5120);
        auto b=upload(small(w,"condition_proj.bias",D));bias42<<<(text*D+255)/256,256>>>(x,b,D,text*D,false);cu(cudaFree(r));cu(cudaFree(p));cu(cudaFree(b));
        layers(0,nullptr);push(norm,small(w,"token_refiner.final_norm.weight",D).data(),D);
        normalize<<<text,256>>>(x,norm,nullptr,nullptr,ctx,text,0,0,1);cu(cudaDeviceSynchronize());cout<<"refine_s="<<seconds(t)<<endl;
    }
    void step(int i,Vec& z,Schedule& time){
        auto t=Clock::now();U before=w.readBytes;float sigma=time.sig[i],sv=sigma*1000/1000,sa=sigmaA(sv),dt=time.sig[i+1]-sigma;
        cu(cudaMemcpy(x,ctx,text*D*4,cudaMemcpyDeviceToDevice));
        for(int mode=0;mode<2;mode++){
            bool v=mode==0;int n=v?VT:AT,offset=v?text+AT:text,dim=v?96:32;Vec host(n*dim);
            for(int j=0;j<n;j++)for(int c=0;c<dim;c++)host[j*dim+c]=v?z[patchIndex(j,c)]:z[VS+c*AT+j]*(sa/sv);
            auto data=upload(host);linear32(w,v?"video_patch_proj":"audio_patch_proj",D,dim,n,data,x+offset*D);cu(cudaFree(data));
        }
        layers(i,&time);push(norm,small(w,"final_layer.norm.weight",D).data(),D);
        for(int mode=0;mode<2;mode++){
            bool v=mode==0;int n=v?VT:AT,offset=v?text+AT:text,dim=v?96:32;Vec host(n*dim);
            push(mods,time.finalMod.data()+((i-time.first)*2+mode)*2*D,2*D);
            auto input=x+offset*D;normalize<<<n,256>>>(input,norm,mods,nullptr,input,text,0,-1,1);
            float* pred=(float*)out;linear32(w,v?"final_layer.video_out":"final_layer.audio_out",dim,D,n,input,pred);pull(host.data(),pred,host.size());
            for(int j=0;j<n;j++)for(int c=0;c<dim;c++){
                int k=v?patchIndex(j,c):VS+c*AT+j;float d=-host[j*dim+c];if(!v)d=-3.f*z[k]*(sa/sv)+(1.f+3.f*sa)*d;
                float clean=z[k]-sigma*d;z[k]+=dt*((z[k]-clean)/sigma);check(isfinite(z[k]),"nonfinite at step "+to_string(i+1));
            }
        }
        cout<<"euler_step="<<i+1<<" elapsed_s="<<seconds(t)<<" logical_weights_MiB="<<(w.readBytes-before)/1048576<<endl;
    }
};
