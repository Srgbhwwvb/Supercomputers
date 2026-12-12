#define USE_MPI
#include "domain.hpp"
#include "geometry.hpp"
#include <cuda_runtime.h>
#include <cstring>

static Domain* current_domain=0;
static void check_cuda(cudaError_t e,const char* call,int line) {
    if(e!=cudaSuccess) current_domain->fail(std::string(call)+" line "+std::to_string(line)+": "+cudaGetErrorString(e));
}
#define CUDA(call) check_cuda((call),#call,__LINE__)
struct Grid {int nx,ny,ly,sx,sy,M,N;double hx,hy,ax,ay,qmax;};
struct DeviceData {double *w,*r,*z,*p,*ap,*B,*D,*Q;};
__device__ size_t idx(size_t k,Grid g) {return (k/g.ny+1)*g.ly+k%g.ny+1;}
__global__ void coefficients(DeviceData v,Grid g) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){
        int i=g.sx+k/g.ny,j=g.sy+k%g.ny;size_t c=idx(k,g);
        double x=-4+i*g.hx,y=-1+j*g.hy,F=cell_fraction(x,y,g.hx,g.hy);
        v.Q[c]=(1-F)*g.qmax;v.D[c]=2*g.ax+2*g.ay+v.Q[c];
        double b=F+v.Q[c]*sin(x+y);
        if(i==1)b+=sin(-4+y)*g.ax;if(i==g.M-1)b+=sin(4+y)*g.ax;
        if(j==1)b+=sin(x-1)*g.ay;if(j==g.N-1)b+=sin(x+4)*g.ay;
        v.B[c]=b;
    }
}
__global__ void initialize(DeviceData v,Grid g) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){
        size_t c=idx(k,g);v.r[c]=v.B[c];v.z[c]=v.r[c]/v.D[c];v.p[c]=v.z[c];v.w[c]=0;
    }
}
__global__ void stencil(const double* v,double* out,const double* D,Grid g) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){
        size_t c=idx(k,g);out[c]=D[c]*v[c]-g.ax*v[c-g.ly]-g.ax*v[c+g.ly]-g.ay*v[c-1]-g.ay*v[c+1];
    }
}
__global__ void update(DeviceData v,Grid g,double alpha) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){
        size_t c=idx(k,g);v.w[c]+=alpha*v.p[c];v.r[c]-=alpha*v.ap[c];
    }
}
__global__ void precondition(DeviceData v,Grid g) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){size_t c=idx(k,g);v.z[c]=v.r[c]/v.D[c];}
}
__global__ void direction(DeviceData v,Grid g,double beta) {
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){size_t c=idx(k,g);v.p[c]=v.z[c]+beta*v.p[c];}
}
// Every launched warp is complete. Values for out-of-range elements stay zero.
// No shared-memory reduction, no atomicAdd(double), no post-cc3.5 features.
__device__ double warp_sum(double x) {
    for(int offset=16;offset;offset/=2){
        int lo=__shfl_down(__double2loint(x),offset);
        int hi=__shfl_down(__double2hiint(x),offset);
        x+=__hiloint2double(hi,lo);
    }
    return x;
}
__global__ void dot_partial(const double* a,const double* b,double* partial,Grid g,int mode) {
    double s=0;
    for(size_t k=size_t(blockIdx.x)*blockDim.x+threadIdx.x;k<size_t(g.nx)*g.ny;k+=size_t(blockDim.x)*gridDim.x){
        size_t c=idx(k,g);
        if(mode==0)s+=a[c]*b[c];
        else if(mode==1){double e=a[c]-b[c];s+=e*e;}
        else s+=a[c];
    }
    s=warp_sum(s);
    if((threadIdx.x&31)==0)partial[size_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32]=s;
}
__global__ void dot_finish(const double* partial,int n,double* result) {
    double s=0;for(int k=threadIdx.x;k<n;k+=32)s+=partial[k];
    s=warp_sum(s);if(threadIdx.x==0)*result=s;
}
__global__ void halo_pack(const double* p,double* h,Grid g) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<2*(g.nx+g.ny);k+=blockDim.x*gridDim.x){
        if(k<g.ny)h[k]=p[g.ly+k+1];
        else if(k<2*g.ny)h[k]=p[size_t(g.nx)*g.ly+k-g.ny+1];
        else if(k<2*g.ny+g.nx)h[k]=p[size_t(k-2*g.ny+1)*g.ly+1];
        else h[k]=p[size_t(k-2*g.ny-g.nx+1)*g.ly+g.ny];
    }
}
__global__ void halo_unpack(double* p,const double* h,Grid g) {
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<2*(g.nx+g.ny);k+=blockDim.x*gridDim.x){
        if(k<g.ny)p[k+1]=h[k];
        else if(k<2*g.ny)p[size_t(g.nx+1)*g.ly+k-g.ny+1]=h[k];
        else if(k<2*g.ny+g.nx)p[size_t(k-2*g.ny+1)*g.ly]=h[k];
        else p[size_t(k-2*g.ny-g.nx+1)*g.ly+g.ny+1]=h[k];
    }
}
struct GpuTimer {
    cudaEvent_t a,b;
    GpuTimer(){CUDA(cudaEventCreate(&a));CUDA(cudaEventCreate(&b));}
    void start(){CUDA(cudaEventRecord(a,0));}
    double stop(){CUDA(cudaGetLastError());CUDA(cudaEventRecord(b,0));CUDA(cudaEventSynchronize(b));float ms;CUDA(cudaEventElapsedTime(&ms,a,b));return ms*.001;}
    void close(){CUDA(cudaEventDestroy(a));CUDA(cudaEventDestroy(b));}
};
#define KERNEL(phase,expression) do{timer.start();expression;m.t[phase]+=timer.stop();}while(0)
static void select_device(Domain& d) {
    MPI_Comm local;MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&local);
    int rank,size,count=0;MPI_Comm_rank(local,&rank);MPI_Comm_size(local,&size);
    CUDA(cudaGetDeviceCount(&count));
    if(count==0)d.fail("No visible CUDA devices in allocated job");
    int device=count==1?0:rank;
    if(device>=count)d.fail("Need one visible GPU per local MPI rank");
    CUDA(cudaSetDevice(device));CUDA(cudaFree(0));
    cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,device));
    if(prop.major<3||(prop.major==3&&prop.minor<5))d.fail("GPU requires compute capability >=3.5");
    char bus[32]={0};CUDA(cudaDeviceGetPCIBusId(bus,32,device));
    std::vector<char> buses(size*32);MPI_Allgather(bus,32,MPI_CHAR,buses.data(),32,MPI_CHAR,local);
    for(int k=0;k<size;++k)if(k!=rank&&!std::strcmp(bus,&buses[k*32]))d.fail("Two MPI ranks selected the same GPU; inspect scheduler mapping");
    char host[MPI_MAX_PROCESSOR_NAME];int length;MPI_Get_processor_name(host,&length);
    std::cout<<"DEVICE rank="<<d.rank<<" host="<<host<<" local_rank="<<rank<<" gpu="<<device<<" pci="<<bus<<" name="<<prop.name<<" cc="<<prop.major<<'.'<<prop.minor<<std::endl;
    MPI_Comm_free(&local);
}
int main(int argc,char** argv) {
    double begin=wall_now();Measures m;Domain d;current_domain=&d;d.start(argc,argv);
    int M=argc>1?std::atoi(argv[1]):80,N=argc>2?std::atoi(argv[2]):80;d.setup(M,N);select_device(d);
    Grid g;g.nx=d.nx;g.ny=d.ny;g.ly=d.ly;g.sx=d.sx;g.sy=d.sy;g.M=M;g.N=N;
    g.hx=8.0/M;g.hy=5.0/N;g.ax=1/(g.hx*g.hx);g.ay=1/(g.hy*g.hy);
    double h=std::max(g.hx,g.hy),eps=h*h;g.qmax=1/(eps*eps);
    double tol=env_double("SOLVER_TOL",1e-8);int limit=env_int("SOLVER_MAXITER",10000);
    const int blocks=std::min(1024,int((size_t(d.nx)*d.ny+255)/256)),threads=256;
    size_t bytes=d.cells*sizeof(double),free_bytes,total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    if(8.0*bytes+2*d.halo_size*sizeof(double)+blocks*8*sizeof(double)>.9*free_bytes)d.fail("Grid exceeds 90% of available GPU memory; reduce M,N");
    DeviceData v;double** arrays[]={&v.w,&v.r,&v.z,&v.p,&v.ap,&v.B,&v.D,&v.Q};
    for(int k=0;k<8;++k){CUDA(cudaMalloc((void**)arrays[k],bytes));CUDA(cudaMemset(*arrays[k],0,bytes));}
    double *partial,*scalar,*dh,*hs,*hr;
    CUDA(cudaMalloc((void**)&partial,blocks*8*sizeof(double)));CUDA(cudaMalloc((void**)&scalar,sizeof(double)));
    CUDA(cudaMalloc((void**)&dh,d.halo_size*sizeof(double)));
    CUDA(cudaMallocHost((void**)&hs,d.halo_size*sizeof(double)));CUDA(cudaMallocHost((void**)&hr,d.halo_size*sizeof(double)));
    CUDA(cudaDeviceSynchronize());GpuTimer timer;m.t[INIT]=wall_now()-begin;
    std::cout<<"MEMORY rank="<<d.rank<<" allocated_vectors_bytes="<<8*bytes<<" available_bytes="<<free_bytes<<" total_bytes="<<total_bytes<<std::endl;
    KERNEL(COEFF,(coefficients<<<blocks,threads>>>(v,g)));
    auto apply=[&](double* in,double* out){
        if(d.size>1){
            KERNEL(PACK,(halo_pack<<<32,threads>>>(in,dh,g)));
            {ScopeTime t(m.t[D2H]);CUDA(cudaMemcpy(hs,dh,d.halo_size*sizeof(double),cudaMemcpyDeviceToHost));}
            d.exchange(hs,hr,m);
            {ScopeTime t(m.t[H2D]);CUDA(cudaMemcpy(dh,hr,d.halo_size*sizeof(double),cudaMemcpyHostToDevice));}
            KERNEL(UNPACK,(halo_unpack<<<32,threads>>>(in,dh,g)));
        }
        KERNEL(STENCIL,(stencil<<<blocks,threads>>>(in,out,v.D,g)));
    };
    auto dot=[&](const double* a,const double* b,int mode){
        KERNEL(DOT,(dot_partial<<<blocks,threads>>>(a,b,partial,g,mode)));
        KERNEL(DOT,(dot_finish<<<1,32>>>(partial,blocks*8,scalar)));
        double s;{ScopeTime t(m.t[D2H]);CUDA(cudaMemcpy(&s,scalar,sizeof(double),cudaMemcpyDeviceToHost));}
        return d.sum(s,m);
    };
    double normB=std::sqrt(dot(v.B,v.B,0));
    KERNEL(CG_INIT,(initialize<<<blocks,threads>>>(v,g)));
    double rz=dot(v.r,v.z,0);int it=0;bool converged=false;
    d.barrier();double solve_start=wall_now();
    while(it<limit){
        apply(v.p,v.ap);double pap=dot(v.p,v.ap,0);
        if(!(pap>0)||!std::isfinite(pap)||!std::isfinite(rz))break;
        KERNEL(UPDATE,(update<<<blocks,threads>>>(v,g,rz/pap)));
        ++it;double nr=dot(v.r,v.r,0);
        if(std::sqrt(nr)/normB<tol){converged=true;break;}
        KERNEL(PRECOND,(precondition<<<blocks,threads>>>(v,g)));
        double rzn=dot(v.r,v.z,0);
        KERNEL(DIRECTION,(direction<<<blocks,threads>>>(v,g,rzn/rz)));rz=rzn;
    }
    CUDA(cudaDeviceSynchronize());d.barrier();m.t[SOLVE]=wall_now()-solve_start;
    Measures saved=m;double verify_start=wall_now();
    apply(v.w,v.ap);double residual=std::sqrt(dot(v.B,v.ap,1))/normB;
    double sum=dot(v.w,v.w,2),normw=std::sqrt(dot(v.w,v.w,0));
    m=saved;m.t[VERIFY]=wall_now()-verify_start;
    if(std::getenv("DUMP_SOLUTION")){
        std::vector<double> host(d.cells);
        {ScopeTime t(m.t[D2H]);CUDA(cudaMemcpy(host.data(),v.w,bytes,cudaMemcpyDeviceToHost));}
        {ScopeTime t(m.t[OUTPUT]);dump_solution(d,host.data());}
    }
    {ScopeTime t(m.t[CLEANUP]);
    timer.close();for(int k=0;k<8;++k)CUDA(cudaFree(*arrays[k]));
    CUDA(cudaFree(partial));CUDA(cudaFree(scalar));CUDA(cudaFree(dh));CUDA(cudaFreeHost(hs));CUDA(cudaFreeHost(hr));CUDA(cudaDeviceReset());}
    d.finish(m);m.t[TOTAL]=wall_now()-begin;
    bool ok=converged&&std::isfinite(residual)&&residual<=1.05*tol+1e-14;
    write_result("gpu",d.rank,d.size,1,M,N,it,tol,residual,m,ok,sum,normw);
    return ok?0:2;
}
