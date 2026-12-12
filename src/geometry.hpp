#pragma once
#include <cmath>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
// Clip in cell coordinates. Fully interior cells get exactly fraction=1,
// avoiding cancellation in global-coordinate shoelace areas on fine grids.
struct Vertex { double x,y; };
HD inline double cell_fraction(double x,double y,double hx,double hy) {
    Vertex p[12],q[12];
    p[0]={-.5,-.5}; p[1]={.5,-.5}; p[2]={.5,.5}; p[3]={-.5,.5};
    const double a[4]={0,0,hx,-hx};
    const double b[4]={hy,-hy,-hy/3,-hy/3};
    const double c[4]={y,3-y,x-y/3+3,3-x-y/3};
    int n=4;
    for(int e=0;e<4;++e) {
        int m=0;
        for(int k=0;k<n;++k) {
            Vertex u=p[(k+n-1)%n],v=p[k];
            double fu=a[e]*u.x+b[e]*u.y+c[e],fv=a[e]*v.x+b[e]*v.y+c[e];
            bool iu=fu>=0,iv=fv>=0;
            if(iu!=iv) {
                double t=fu/(fu-fv);
                q[m++]={u.x+t*(v.x-u.x),u.y+t*(v.y-u.y)};
            }
            if(iv) q[m++]=v;
        }
        n=m;
        if(!n) return 0;
        for(int k=0;k<n;++k) p[k]=q[k];
    }
    double area=0;
    for(int k=0;k<n;++k) area+=p[k].x*p[(k+1)%n].y-p[(k+1)%n].x*p[k].y;
    area=.5*fabs(area);
    return area>1?1:area;
}
