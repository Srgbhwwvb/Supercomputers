// Instrumented original/main_seq.cpp: same flat arrays, PCG loops and w(0)=0.
// Added stable cell geometry, configurable tolerance, true residual, timings,
// solution output. One solve per process; repetitions are separate jobs.
#include "measure.hpp"
#include "geometry.hpp"
#include <vector>
#include <algorithm>
int main(int argc,char** argv) {
    double begin=wall_now();Measures m;
    int M=argc>1?std::atoi(argv[1]):80,N=argc>2?std::atoi(argv[2]):80;
    if(M<3||N<3||static_cast<long long>(M)*N>2000000000LL) return 1;
    const double h1=8.0/M,h2=5.0/N,h=std::max(h1,h2),eps=h*h,iq=1/(eps*eps);
    const int n=(M-1)*(N-1);
    std::vector<double> w(n,0),r(n),z(n),p(n),Ap(n),B(n),D(n),Q(n),F(n);
    double tol=env_double("SOLVER_TOL",1e-8);int limit=env_int("SOLVER_MAXITER",10000);
    m.t[INIT]=wall_now()-begin;
    {ScopeTime timer(m.t[COEFF]);
    for(int i=1;i<M;++i) for(int j=1;j<N;++j) {
        int c=(i-1)*(N-1)+j-1;double x=-4+i*h1,y=-1+j*h2;
        F[c]=cell_fraction(x,y,h1,h2);Q[c]=(1-F[c])*iq;
        double v0=std::sin(x+y),Bi=F[c]+Q[c]*v0;
        if(i==1) Bi+=std::sin(-4+y)/(h1*h1);
        if(i==M-1) Bi+=std::sin(4+y)/(h1*h1);
        if(j==1) Bi+=std::sin(x-1)/(h2*h2);
        if(j==N-1) Bi+=std::sin(x+4)/(h2*h2);
        B[c]=Bi;D[c]=2/(h1*h1)+2/(h2*h2)+Q[c];
    }}
    double nB2=0;
    {ScopeTime timer(m.t[DOT]);for(int k=0;k<n;++k)nB2+=B[k]*B[k];}
    double nB=std::sqrt(nB2),rz=0;
    {ScopeTime timer(m.t[CG_INIT]);
    for(int k=0;k<n;++k){w[k]=0;r[k]=B[k];z[k]=r[k]/D[k];p[k]=z[k];}}
    {ScopeTime timer(m.t[DOT]);for(int k=0;k<n;++k)rz+=r[k]*z[k];}
    auto apply=[&](const std::vector<double>& v){
        for(int i=1;i<M;++i)for(int j=1;j<N;++j){
            int c=(i-1)*(N-1)+j-1;
            double a=(2/(h1*h1)+2/(h2*h2)+Q[c])*v[c];
            if(i>1)a-=v[(i-2)*(N-1)+j-1]/(h1*h1);
            if(i<M-1)a-=v[i*(N-1)+j-1]/(h1*h1);
            if(j>1)a-=v[(i-1)*(N-1)+j-2]/(h2*h2);
            if(j<N-1)a-=v[(i-1)*(N-1)+j]/(h2*h2);
            Ap[c]=a;
        }
    };
    int it=0;bool converged=false;double solve=wall_now();
    while(it<limit){
        {ScopeTime timer(m.t[STENCIL]);apply(p);}
        double pAp=0;
        {ScopeTime timer(m.t[DOT]);for(int k=0;k<n;++k)pAp+=p[k]*Ap[k];}
        if(!(pAp>0)||!std::isfinite(pAp)||!std::isfinite(rz))break;
        double al=rz/pAp,nr2=0;
        {ScopeTime timer(m.t[UPDATE]);for(int k=0;k<n;++k){w[k]+=al*p[k];r[k]-=al*Ap[k];nr2+=r[k]*r[k];}}
        ++it;if(std::sqrt(nr2)/nB<tol){converged=true;break;}
        double rzn=0;
        {ScopeTime timer(m.t[PRECOND]);for(int k=0;k<n;++k){z[k]=r[k]/D[k];rzn+=r[k]*z[k];}}
        double be=rzn/rz;
        {ScopeTime timer(m.t[DIRECTION]);for(int k=0;k<n;++k)p[k]=z[k]+be*p[k];}
        rz=rzn;
    }
    m.t[SOLVE]=wall_now()-solve;
    double residual=0,sum=0,nw=0;
    {ScopeTime timer(m.t[VERIFY]);apply(w);for(int k=0;k<n;++k){double e=B[k]-Ap[k];residual+=e*e;sum+=w[k];nw+=w[k]*w[k];}residual=std::sqrt(residual)/nB;}
    {ScopeTime timer(m.t[OUTPUT]);
    if(std::getenv("DUMP_SOLUTION")){
        std::ofstream out((result_prefix()+".rank0.solution").c_str());if(!out)return 1;
        out<<std::setprecision(17);for(int i=1;i<M;++i)for(int j=1;j<N;++j)out<<i<<' '<<j<<' '<<w[(i-1)*(N-1)+j-1]<<'\n';
    }}
    {ScopeTime timer(m.t[CLEANUP]);
    std::vector<double>().swap(w);std::vector<double>().swap(r);std::vector<double>().swap(z);std::vector<double>().swap(p);
    std::vector<double>().swap(Ap);std::vector<double>().swap(B);std::vector<double>().swap(D);std::vector<double>().swap(Q);std::vector<double>().swap(F);}
    m.t[TOTAL]=wall_now()-begin;
    bool ok=converged&&std::isfinite(residual)&&residual<=1.05*tol+1e-14;
    write_result("seq",0,1,1,M,N,it,tol,residual,m,ok,sum,std::sqrt(nw));
    return ok?0:2;
}
