// Fast inner loops for projection, candidate scoring and mixed-grid layer fitting.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>
namespace {
constexpr int lengths[]={3,4,5,6,8,10,12,16,20,24};
constexpr int L=24, G=129;
struct Hat {int i;double r;};
Hat hat(double u,const double *x,int m){
    u=std::clamp(u,-1.,1.);
    int l=0;
    while(l<m-2 && x[l+1]<u)++l;
    return {l,(u-x[l])/(x[l+1]-x[l])};
}
inline double interp(Hat p,const double* t){
    return t[p.i]+p.r*(t[p.i+1]-t[p.i]);
}
struct Gram {
    double diag[L]{},off[L]{},l[L]{}, piv[L]{};
    Gram(int m,const double *x, const double* f=nullptr,double *rhs=nullptr){
        for(int k=0;k<G;k++){
            auto [i,r]=hat(k/64.-1.,x,m);
            double a=1-r;
            diag[i]+=a*a/G;diag[i+1]+=r*r/G;off[i]+=a*r/G;
            if(f){rhs[i]+=a*f[k]/G;rhs[i+1]+=r*f[k]/G;}
        }
        piv[0]=1/diag[0];
        for(int i=1;i<m;i++){
            l[i]=off[i-1]*piv[i-1];
            piv[i]=1/(diag[i]-l[i]*off[i-1]);
        }
    }
    void solve(double* w,int m) const{
        for(int i=1;i<m;i++) w[i]-=l[i]*w[i-1];
        w[m-1]*=piv[m-1];
        for(int i=m-2;i>=0;i--) w[i]=w[i]*piv[i]-l[i+1]*w[i+1];
    }
};
// Phase objective uses within-edge variance; the mean is absorbed by the bias.
float quant(int m,int b,const double* t,const Hat* a,int n,int8_t* codes,double* decoded,int tune=1){
    const int peak=(1<<(b-1))-1;
    double lo=*std::min_element(t,t+m),hi=*std::max_element(t,t+m);
    double c=(hi+lo)/2;
    float s=hi>lo?(hi-lo)/(2*peak-1):1.0;
    if(s==0)s=1.f;
    double best=std::numeric_limits<double>::infinity(),phase[]={0.,-.25,.25,.5};
    for(int z=0;z<(tune?4:1);z++){
        double delta[L],sum=0,sq=0,avg=0,m2=0; int8_t qt[L];
        for(int i=0;i<m;i++){
            double w=(t[i]-c)/s;
            qt[i]=std::clamp(std::nearbyint(w+phase[z]),-double(peak),double(peak));
            delta[i]=s*(qt[i]-w);
            sum+=delta[i];sq+=delta[i]*delta[i];
        }
        for(int k=0;k<n;k++){double d=interp(a[k],delta);avg+=d;m2+=d*d;}
        double obj=m2/n-avg/n*(avg/n)+.1*(sq/m-sum/m*(sum/m));
        if(obj<best){
            best=obj;
            for(int i=0;i<m;i++){codes[i]=qt[i];decoded[i]=c+double(s)*qt[i];}
        }
    }
    return s;
}
}
// Arrays: xcal[d,n], truth[d,h,n], S[h,n], X and T[d*h,40,24], scores[3,d*h,201].
extern "C" void catalogue(int d,int h,int n,const double* F,const double* X,
 const double* xcal,const double* truth,const double* S,const double* rank1,double* T,double* scores){
    std::vector<Hat> a(n);
    const int stride=d*h*201;
    for(int e=0;e<d*h;e++){
        const double* u=xcal+(e/h)*n;
        const double* y=truth+e*n;
        auto s=S+(e%h)*n, r1=rank1+(e%h)*n;
        for(int g=0;g<40;g++){
            int m=lengths[g%10];
            auto x=X+(e*40+g)*L;
            auto t=T+(e*40+g)*L;
            Gram gram(m,x,F+e*G,t);
            gram.solve(t,m);
            for(int k=0;k<n;k++)a[k]=hat(u[k],x,m);
            for(int b=4;b<=8;b++){
                int8_t q[L];double dec[L];
                quant(m,b,t,a.data(),n,q,dec);
                double l0=0,l1=0,l2=0;
                for(int k=0;k<n;k++){
                    double diff=interp(a[k],dec)-y[k];
                    double err=diff*diff;
                    l0+=s[k]*err;l1+=err;l2+=r1[k]*err;
                }
                int tag=1+(g/10*5+b-4)*10+g%10;
                int off=e*201+tag;
                scores[off]=l0/n;scores[off+stride]=l1/n;scores[off+2*stride]=l2/n;
            }
        }
    }
}
// Uncentred design plus either A R^-1 or R, one block per edge entering output j.
extern "C" void design(int d,int n,int size,const double* u,const int* ms,const double* X,
                       double* A,double* B,int dual){
    int start=0;
    for(int i=0;i<d;i++){
        int m=ms[i];if(!m)continue;
        const double* x=X+i*L;
        Gram gram(m,x);
        for(int k=0;k<n;k++){
            auto [p,r]=hat(u[i*n+k],x,m);
            double *a=A+k*size+start;
            a[p]=1-r;a[p+1]=r;
            if(dual){
                auto row=B+k*size+start;
                row[p]=1-r;row[p+1]=r;
                gram.solve(row,m);
            }
        }
        if(!dual){
            for(int k=0;k<m;k++){
                auto row=B+(start+k)*size+start+k;
                *row=gram.diag[k];
                if(k<m-1)row[1]=row[size]=gram.off[k];
            }
        }
        start+=m;
    }
}
// Selected table quantization after reconstruction. Zero tag = retain FP32 edge.
extern "C" void rounded(int d,int h,int n,const double* u,const uint8_t* tags,const double* t,
        const double* x,int tune,float* scales,int8_t* codes){
    std::vector<Hat> a(n);
    for(int e=0;e<d*h;e++)if(tags[e]){
        int id=tags[e]-1,m=lengths[id%10],b=(id/10)%5+4;
        for(int k=0;k<n;k++)a[k]=hat(u[(e/h)*n+k],x+e*L,m);
        double dec[L];
        scales[e]=quant(m,b,t+e*L,a.data(),n,codes+e*L,dec,tune);
    }
}
