// Free knots for per-edge least-squares interpolation on 129 guard points.
// g++ -O3 -std=c++17 -fPIC -shared grids.cpp -o _grids.so
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace {
constexpr int N=128, M=24, STEPS=8;
constexpr double GAP=2.0; // units of 1/64 on [-1,1], leaving room after UINT8 rounding
struct Grid {
    double x[M]{}, step[M]{};
    double loss=0;
};

// For a fixed grid, eliminate the heights by a tridiagonal least-squares solve.
// A sample exactly on a knot is assigned to the interval on the left.
void evaluate(Grid& g, const double* f, int m) {
    double diag[M]{}, off[M]{}, height[M]{}, u[N+1]{};
    const double* x=g.x;
    int a=0;
    for(int j=0;j<m-1;++j) {
        double inv=1.0/(x[j+1]-x[j]), lr=0, ll=0, rr=0, fl=0, fr=0;
        int b=static_cast<int>(x[j+1]);
        for(;a<=b;++a) {
            double t=(a-x[j])*inv, s=1-t;
            u[a]=t;
            ll+=s*s; rr+=t*t; lr+=s*t;
            fl+=s*f[a]; fr+=t*f[a];
        }
        diag[j]+=ll; diag[j+1]=rr; off[j]=lr;
        height[j]+=fl; height[j+1]=fr;
    }
    for(int j=1;j<m;++j) {
        double z=off[j-1]/diag[j-1];
        diag[j]-=z*off[j-1]; height[j]-=z*height[j-1];
    }
    height[m-1]/=diag[m-1];
    for(int j=m-2;j>=0;--j) height[j]=(height[j]-off[j]*height[j+1])/diag[j];

    // Orthogonality to each hat gives half-gradient
    // (right slope - left slope) * sum_left(residual * hat).
    // At sample/knot coincidences use the mean one-sided derivative.
    double err=0.0, left[M]{}, slope[M]{};
    a=0;
    for(int j=0;j<m-1;++j) {
        int b=static_cast<int>(x[j+1]);
        double dy=height[j+1]-height[j], acc=0;
        slope[j]=dy/(x[j+1]-x[j]);
        for(;a<=b;++a) {
            double e=(height[j]+u[a]*dy)-f[a];
            err+=e*e;
            acc+=u[a]*e;
        }
        if(x[j+1]==b) acc-=0.5*(height[j+1]-f[b]);
        left[j+1]=acc;
    }
    g.loss=err;
    // Use a local diagonal curvature estimate after projecting the derivative
    // off its own hat. Clamp moves to keep every interval at least GAP wide.
    for(int j=1;j<m-1;++j) {
        double l=x[j]-x[j-1], r=x[j+1]-x[j], jump=slope[j]-slope[j-1];
        double denom=jump*jump*l*r/(3*(l+r))+1e-4*err/N+1e-32;
        double motion=-jump*left[j]/denom;
        g.step[j]=std::clamp(motion, -0.48*(l-GAP), 0.48*(r-GAP));
    }
}

void refine(Grid& g, const double* f, int m) {
    for(int step=0;step<STEPS;++step) {
        double old=g.loss;
        for(double scale=1;scale>=0.125;scale*=0.5) {
            Grid trial=g;
            for(int j=1;j<m-1;++j) trial.x[j]+=scale*g.step[j];
            evaluate(trial,f,m);
            if(trial.loss<old) {g=trial; break;}
        }
        if(g.loss>=old*(1-1e-6)) break;
    }
}

void edge(const double* values, int m, double* output) {
    Grid unif, curved;
    for(int j=0;j<m;++j) unif.x[j]=j*double(N)/(m-1);
    // Affine functions belong to every spline space. Subtract the endpoint
    // chord before solving to avoid cancellation in nearly affine edges.
    double f[N+1], top=0, mag=0;
    for(int k=0;k<=N;++k) {
        f[k]=values[k]-(values[0]*(N-k)+values[N]*k)/N;
        mag=std::max(mag,std::abs(values[k]));
        top=std::max(top,std::abs(f[k]));
    }
    if(top<=1e-12*mag) {
        for(int j=0;j<m;++j) output[j]=unif.x[j]/64-1;
        return;
    }
    for(double& v : f) v/=top;
    // Alternative initialization: equidistribute a smoothed |f''|^(2/5)
    // density, corresponding to the local squared interpolation error.
    double d[N+1]{}, cumulative[N+1]{};
    for(int k=1;k<N;++k) d[k]=std::abs(f[k+1]-2*f[k]+f[k-1]);
    d[0]=d[1]; d[N]=d[N-1];
    for(int k=1;k<=N;++k)
        cumulative[k]=cumulative[k-1]+std::pow(d[k-1]+d[k]+1e-14,0.4);
    int k=1;
    for(int j=1;j<m-1;++j) {
        double target=cumulative[N]*j/(m-1);
        while(k<N && cumulative[k]<target) ++k;
        double pos=(k-1)+(target-cumulative[k-1])/(cumulative[k]-cumulative[k-1]);
        curved.x[j]=std::clamp(pos,curved.x[j-1]+GAP,N-(m-1-j)*GAP);
    }
    curved.x[m-1]=N;
    evaluate(unif,f,m); evaluate(curved,f,m);
    refine(unif,f,m); refine(curved,f,m);
    const auto& g=curved.loss<unif.loss ? curved : unif;
    for(int j=0;j<m;++j) output[j]=g.x[j]/64-1;
}
}
extern "C" void snulut_optimize(const double* F, int count, int m, double* X) {
    for(int e=0;e<count;++e) edge(F+(N+1)*std::size_t(e),m,X+m*std::size_t(e));
}
