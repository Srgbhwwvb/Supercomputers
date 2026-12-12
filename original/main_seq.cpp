#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
using namespace std;
struct Point { double x, y; };
static double polygonArea(const vector<Point>& poly) {
    double a = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        size_t j = (i + 1) % poly.size();
        a += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return 0.5 * fabs(a);
}
static vector<Point> clipPolygon(const vector<Point>& poly, int edge, double val) {
    vector<Point> out;
    if (poly.empty()) return out;
    auto inside = [&](const Point& p) {
        if (edge == 0) return p.x >= val;
        if (edge == 1) return p.x <= val;
        if (edge == 2) return p.y >= val;
        return p.y <= val;
    };
    auto intersect = [&](const Point& a, const Point& b) {
        Point p;
        if (edge == 0 || edge == 1) { double t = (val-a.x)/(b.x-a.x); p.x=val; p.y=a.y+t*(b.y-a.y); }
        else { double t = (val-a.y)/(b.y-a.y); p.y=val; p.x=a.x+t*(b.x-a.x); }
        return p;
    };
    for (size_t i = 0; i < poly.size(); ++i) {
        Point cur = poly[i], prev = poly[(i+poly.size()-1)%poly.size()];
        bool ci = inside(cur), pi = inside(prev);
        if (ci) { if (!pi) out.push_back(intersect(prev,cur)); out.push_back(cur); }
        else if (pi) out.push_back(intersect(prev,cur));
    }
    return out;
}
static double areaIntersection(double x0,double x1,double y0,double y1){
    vector<Point> poly = {{-3,0},{3,0},{2,3},{-2,3}};
    poly = clipPolygon(poly,0,x0); poly = clipPolygon(poly,1,x1);
    poly = clipPolygon(poly,2,y0); poly = clipPolygon(poly,3,y1);
    return polygonArea(poly);
}
int main(int argc, char** argv) {
    int M = 80, N = 80;
    if (argc >= 3) { M = atoi(argv[1]); N = atoi(argv[2]); }
    const double A1=-4.0,B1=4.0,A2=-1.0,B2=4.0;
    const double h1=(B1-A1)/M, h2=(B2-A2)/N;
    const double hmax = max(h1,h2), eps = hmax*hmax, inv_eps2 = 1.0/(eps*eps);
    const int nunk = (M-1)*(N-1);
    vector<double> w(nunk,0.0),r(nunk),z(nunk),p(nunk),Ap(nunk);
    vector<double> B(nunk),D(nunk),Q(nunk),F(nunk);
    auto t0 = chrono::high_resolution_clock::now();
    for (int i=1;i<M;++i) for (int j=1;j<N;++j) {
        int idx=(i-1)*(N-1)+(j-1);
        double xi=A1+i*h1, yj=A2+j*h2;
        double x0=xi-0.5*h1, x1=xi+0.5*h1, y0=yj-0.5*h2, y1=yj+0.5*h2;
        double S=areaIntersection(x0,x1,y0,y1), ca=h1*h2;
        Q[idx]=(ca-S)/ca*inv_eps2; F[idx]=S/ca;
        double v0=sin(xi+yj), Bi=F[idx]+Q[idx]*v0;
        if (i==1) Bi += sin(A1+yj)/(h1*h1);
        if (i==M-1) Bi += sin(B1+yj)/(h1*h1);
        if (j==1) Bi += sin(xi+A2)/(h2*h2);
        if (j==N-1) Bi += sin(xi+B2)/(h2*h2);
        B[idx]=Bi; D[idx]=2.0/(h1*h1)+2.0/(h2*h2)+Q[idx];
    }
    auto t1=chrono::high_resolution_clock::now();
    double t_pre=chrono::duration<double>(t1-t0).count();
    double nB2=0; for(int k=0;k<nunk;++k) nB2+=B[k]*B[k];
    const double nB=sqrt(nB2), tol=1e-8; const int mx=10000;
    int repeats=(M<=100 && N<=100)?100:10;
    double tst=0; int iter=0;
    for (int rep=0;rep<repeats;++rep){
        for(int k=0;k<nunk;++k){w[k]=0.0;r[k]=B[k];z[k]=r[k]/D[k];p[k]=z[k];}
        double rz=0; for(int k=0;k<nunk;++k) rz+=r[k]*z[k];
        iter=0; auto ts=chrono::high_resolution_clock::now();
        while(iter<mx){
            for(int i=1;i<M;++i) for(int j=1;j<N;++j){
                int idx=(i-1)*(N-1)+(j-1);
                double v=(2.0/(h1*h1)+2.0/(h2*h2)+Q[idx])*p[idx];
                if(i>1) v-=p[(i-2)*(N-1)+(j-1)]/(h1*h1);
                if(i<M-1) v-=p[i*(N-1)+(j-1)]/(h1*h1);
                if(j>1) v-=p[(i-1)*(N-1)+(j-2)]/(h2*h2);
                if(j<N-1) v-=p[(i-1)*(N-1)+j]/(h2*h2);
                Ap[idx]=v;
            }
            double pAp=0; for(int k=0;k<nunk;++k) pAp+=p[k]*Ap[k];
            if(pAp<=0) break;
            double al=rz/pAp, nr2=0;
            for(int k=0;k<nunk;++k){w[k]+=al*p[k]; r[k]-=al*Ap[k]; nr2+=r[k]*r[k];}
            ++iter; if(sqrt(nr2)/nB<tol) break;
            double rzn=0; for(int k=0;k<nunk;++k){z[k]=r[k]/D[k]; rzn+=r[k]*z[k];}
            double be=rzn/rz; for(int k=0;k<nunk;++k) p[k]=z[k]+be*p[k];
            rz=rzn;
        }
        auto te=chrono::high_resolution_clock::now();
        tst += chrono::duration<double>(te-ts).count();
    }
    double t_solve=tst/repeats;
    cout << "SEQUENTIAL  M=" << M << " N=" << N
         << "  iter=" << iter
         << "  t_pre=" << fixed << setprecision(4) << t_pre << " s"
         << "  t_solve=" << t_solve << " s"
         << "  t_total=" << (t_pre+t_solve) << " s" << endl;
    return 0;
}
