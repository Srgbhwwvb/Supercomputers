#include "domain.hpp"
#include "geometry.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
int main(int argc,char** argv) {
    double begin=wall_now();Measures m;Domain d;d.start(argc,argv);
    int M=argc>1?std::atoi(argv[1]):80,N=argc>2?std::atoi(argv[2]):80;
    int threads=argc>3?std::atoi(argv[3]):1;
    if(threads<1) d.fail("threads must be positive");
#ifdef _OPENMP
    omp_set_dynamic(0);omp_set_num_threads(threads);
    int actual=0;
    #pragma omp parallel
    {
        #pragma omp single
        actual=omp_get_num_threads();
    }
    if(actual!=threads) d.fail("Requested OpenMP team was not created");
#else
    threads=1;
#endif
    d.setup(M,N);
    const int nx=d.nx,ny=d.ny,ly=d.ly;
    double hx=8.0/M,hy=5.0/N,ax=1/(hx*hx),ay=1/(hy*hy),h=std::max(hx,hy),eps=h*h,qmax=1/(eps*eps);
    double tol=env_double("SOLVER_TOL",1e-8);int limit=env_int("SOLVER_MAXITER",10000);
    std::vector<double> w(d.cells,0),r(d.cells,0),z(d.cells,0),p(d.cells,0),Ap(d.cells,0),B(d.cells,0),D(d.cells,0),Q(d.cells,0);
    std::vector<double> hs(d.halo_size,0),hr(d.halo_size,0);
    m.t[INIT]=wall_now()-begin;
    {
        ScopeTime timer(m.t[COEFF]);
        #pragma omp parallel for collapse(2) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {
            int gi=d.sx+i-1,gj=d.sy+j-1;size_t c=size_t(i)*ly+j;
            double x=-4+gi*hx,y=-1+gj*hy,F=cell_fraction(x,y,hx,hy);
            Q[c]=(1-F)*qmax;D[c]=2*ax+2*ay+Q[c];B[c]=F+Q[c]*std::sin(x+y);
            if(gi==1) B[c]+=std::sin(-4+y)*ax;
            if(gi==M-1) B[c]+=std::sin(4+y)*ax;
            if(gj==1) B[c]+=std::sin(x-1)*ay;
            if(gj==N-1) B[c]+=std::sin(x+4)*ay;
        }
    }
    auto apply=[&](std::vector<double>& v,std::vector<double>& out) {
        if(d.size>1) {
            {
                ScopeTime timer(m.t[PACK]);
                for(int j=0;j<ny;++j) {hs[j]=v[ly+j+1];hs[ny+j]=v[size_t(nx)*ly+j+1];}
                for(int i=0;i<nx;++i) {hs[2*ny+i]=v[size_t(i+1)*ly+1];hs[2*ny+nx+i]=v[size_t(i+1)*ly+ny];}
            }
            d.exchange(hs.data(),hr.data(),m);
            {
                ScopeTime timer(m.t[UNPACK]);
                for(int j=0;j<ny;++j) {v[j+1]=hr[j];v[size_t(nx+1)*ly+j+1]=hr[ny+j];}
                for(int i=0;i<nx;++i) {v[size_t(i+1)*ly]=hr[2*ny+i];v[size_t(i+1)*ly+ny+1]=hr[2*ny+nx+i];}
            }
        }
        ScopeTime timer(m.t[STENCIL]);
        #pragma omp parallel for collapse(2) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {
            size_t c=size_t(i)*ly+j;
            out[c]=D[c]*v[c]-ax*v[c-ly]-ax*v[c+ly]-ay*v[c-1]-ay*v[c+1];
        }
    };
    auto dot=[&](const std::vector<double>& a,const std::vector<double>& b) {
        double s=0;
        {ScopeTime timer(m.t[DOT]);
        #pragma omp parallel for collapse(2) reduction(+:s) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;s+=a[c]*b[c];}}
        return d.sum(s,m);
    };
    double normB=std::sqrt(dot(B,B));
    {ScopeTime timer(m.t[CG_INIT]);
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;r[c]=B[c];z[c]=r[c]/D[c];p[c]=z[c];}}
    double rz=dot(r,z);int it=0;bool converged=false;
    d.barrier();double solve_start=wall_now();
    while(it<limit) {
        apply(p,Ap);double pap=dot(p,Ap);
        if(!(pap>0)||!std::isfinite(pap)||!std::isfinite(rz)) break;
        double alpha=rz/pap,nr=0;
        {ScopeTime timer(m.t[UPDATE]);
        #pragma omp parallel for collapse(2) reduction(+:nr) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;w[c]+=alpha*p[c];r[c]-=alpha*Ap[c];nr+=r[c]*r[c];}}
        ++it;nr=d.sum(nr,m);
        if(std::sqrt(nr)/normB<tol) {converged=true;break;}
        double rzn=0;
        {ScopeTime timer(m.t[PRECOND]);
        #pragma omp parallel for collapse(2) reduction(+:rzn) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;z[c]=r[c]/D[c];rzn+=r[c]*z[c];}}
        rzn=d.sum(rzn,m);double beta=rzn/rz;
        {ScopeTime timer(m.t[DIRECTION]);
        #pragma omp parallel for collapse(2) schedule(static)
        for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;p[c]=z[c]+beta*p[c];}}
        rz=rzn;
    }
    d.barrier();m.t[SOLVE]=wall_now()-solve_start;
    Measures saved=m;double verify_start=wall_now();
    apply(w,Ap);double nr=0,sum=0,nw=0;
    for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) {size_t c=size_t(i)*ly+j;double e=B[c]-Ap[c];nr+=e*e;sum+=w[c];nw+=w[c]*w[c];}
    nr=d.sum(nr,m);sum=d.sum(sum,m);nw=d.sum(nw,m);
    double residual=std::sqrt(nr)/normB;m=saved;m.t[VERIFY]=wall_now()-verify_start;
    {ScopeTime timer(m.t[OUTPUT]);dump_solution(d,w.data());}
    {ScopeTime timer(m.t[CLEANUP]);
    std::vector<double>().swap(w);std::vector<double>().swap(r);std::vector<double>().swap(z);std::vector<double>().swap(p);
    std::vector<double>().swap(Ap);std::vector<double>().swap(B);std::vector<double>().swap(D);std::vector<double>().swap(Q);
    std::vector<double>().swap(hs);std::vector<double>().swap(hr);}
    d.finish(m);m.t[TOTAL]=wall_now()-begin;
    bool ok=converged&&std::isfinite(residual)&&residual<=1.05*tol+1e-14;
#ifdef USE_MPI
#ifdef _OPENMP
    const char* name="hybrid";
#else
    const char* name="mpi";
#endif
#else
#ifdef _OPENMP
    const char* name="omp";
#else
    const char* name="seq_reference";
#endif
#endif
    write_result(name,d.rank,d.size,threads,M,N,it,tol,residual,m,ok,sum,std::sqrt(nw));
    return ok?0:2;
}
