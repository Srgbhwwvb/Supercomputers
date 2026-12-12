#pragma once
#include "measure.hpp"
#include <vector>
#include <algorithm>
#ifdef USE_MPI
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#endif
struct Domain {
    int rank=0,size=1,px=1,py=1,nx=0,ny=0,sx=1,sy=1,ly=0,M=80,N=80;
    int left=-1,right=-1,bottom=-1,top=-1;
    size_t cells=0,halo_size=0;
#ifdef USE_MPI
    MPI_Comm cart=MPI_COMM_NULL;
#endif
    void start(int& argc,char**& argv) {
#ifdef USE_MPI
        int provided;
        MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
        if(provided<MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,1);
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
        MPI_Comm_size(MPI_COMM_WORLD,&size);
        const char* expected=std::getenv("EXPECTED_PROCS");
        if(expected&&std::atoi(expected)!=size) fail("MPI launcher created a different process count than requested");
#endif
    }
    void fail(const std::string& msg) const {
        std::cerr << "ERROR rank=" << rank << " " << msg << std::endl;
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD,1);
#endif
        std::exit(1);
    }
    void setup(int m,int n) {
        M=m;N=n;
        if(M<3||N<3||static_cast<long long>(M)*N>2000000000LL) fail("Invalid grid");
        double best=1e99;
        for(int x=1;x<=size;++x) if(size%x==0) {
            int y=size/x;
            if(x>M-1||y>N-1) continue;
            double score=std::fabs(std::log((double(M-1)/x)/(double(N-1)/y)));
            if(score<best) { best=score;px=x;py=y; }
        }
        if(best==1e99) fail("Too many processes for grid");
        int ix=0,iy=0;
#ifdef USE_MPI
        int dims[2]={py,px},periods[2]={0,0},coords[2];
        MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&cart);
        MPI_Cart_coords(cart,rank,2,coords);iy=coords[0];ix=coords[1];
        MPI_Cart_shift(cart,1,1,&left,&right);
        MPI_Cart_shift(cart,0,1,&bottom,&top);
#endif
        sx=1+ix*(M-1)/px; sy=1+iy*(N-1)/py;
        nx=(ix+1)*(M-1)/px-ix*(M-1)/px;
        ny=(iy+1)*(N-1)/py-iy*(N-1)/py;
        ly=ny+2;cells=size_t(nx+2)*ly;halo_size=2*size_t(nx+ny);
    }
    void barrier() const {
#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
    }
    double sum(double value,Measures& m) const {
#ifdef USE_MPI
        ScopeTime timer(m.t[ALLREDUCE]);
        double result;
        MPI_Allreduce(&value,&result,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        return result;
#else
        (void)m;return value;
#endif
    }
    void exchange(double* send,double* recv,Measures& m) const {
#ifdef USE_MPI
        ScopeTime timer(m.t[HALO]);
        std::fill(recv,recv+halo_size,0.0);
        MPI_Sendrecv(send,ny,MPI_DOUBLE,left,100,recv+ny,ny,MPI_DOUBLE,right,100,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+ny,ny,MPI_DOUBLE,right,101,recv,ny,MPI_DOUBLE,left,101,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+2*ny,nx,MPI_DOUBLE,bottom,102,recv+2*ny+nx,nx,MPI_DOUBLE,top,102,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send+2*ny+nx,nx,MPI_DOUBLE,top,103,recv+2*ny,nx,MPI_DOUBLE,bottom,103,cart,MPI_STATUS_IGNORE);
#else
        (void)send;(void)recv;(void)m;
#endif
    }
    void finish(Measures& m) {
#ifdef USE_MPI
        if(cart!=MPI_COMM_NULL) MPI_Comm_free(&cart);
        double t=wall_now();MPI_Finalize();m.t[FINALIZE]=wall_now()-t;
#else
        (void)m;
#endif
    }
};
inline void dump_solution(const Domain& d,const double* w) {
    if(!std::getenv("DUMP_SOLUTION")) return;
    std::ofstream out((result_prefix()+".rank"+std::to_string(d.rank)+".solution").c_str());
    if(!out) d.fail("Cannot write solution");
    out << std::setprecision(17);
    for(int i=1;i<=d.nx;++i) for(int j=1;j<=d.ny;++j)
        out << d.sx+i-1 << ' ' << d.sy+j-1 << ' ' << w[size_t(i)*d.ly+j] << '\n';
}
