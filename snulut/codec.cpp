// Reference wire format for SNU-LUT vsq, little-endian, no record alignment.
// The decoder reads exclusively from the serialized model, including FP32 edges.
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
#include <new>
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using usize = std::size_t;
static_assert(sizeof(float)==4 && sizeof(_Float16)==2);
static constexpr int lengths[10]={3,4,5,6,8,10,12,16,20,24};
struct Spec {
    int t,k,m;
    Spec(int tag):t((tag-1)/50),k(4+((tag-1)/10)%5),m(lengths[(tag-1)%10]) {}
    int coordbytes() const { return (m-2)*std::min(t,2); }
    int codebytes() const { return (m*k+7)/8; }
};
static inline float coord(int q,int type) {
    if (type==3) {
        const u16 word=q;
        _Float16 f;
        std::memcpy(&f,&word,2);
        return (float)f;
    }
    return float(2.0*q/(type==1?255.:65535.)-1.);
}
static inline u16 coord_code(float x,int type) {
    if (type==3) {
        const _Float16 f=(_Float16)x;
        u16 word;
        std::memcpy(&word,&f,2);
        return word;
    }
    return u16(std::nearbyint((double(x)+1.)*(type==1?127.5:32767.5)));
}
struct Writer {
    u8 *p;
    void put16(u16 t) { *p++=t; *p++=t>>8; }
    void putfloat(float f) {
        u32 word; std::memcpy(&word,&f,4);
        for(int i=0;i<4;i++) *p++=word>>(8*i);
    }
};
extern "C" long long snulut_encode(int d,int h,const u8* tags,const float* scales,
        const i8* codes,const float* coords,const float* bias,const float* w,
        const float* base,u8* buf,usize size) {
    // At most 1 + 4 + 22*2 + 24 bytes per edge.
    if(d<1 || d>65535 || h<1 || h>65535 || size < 6+4*h+usize(d)*h*73)
        return -1;
    Writer out{buf};
    out.put16(d); out.put16(h); out.put16(6);
    for(int j=0;j<h;++j) {
        if(!std::isfinite(bias[j])) return -2;
        out.putfloat(bias[j]);
    }
    for(usize e=0;e<usize(d)*h;++e) {
        const int tag=tags[e];
        *out.p++=tag;
        if(!tag) {
            for(int j=0;j<10;j++) {
                float v=j==9 ? base[e] : w[e*9+j];
                if(!std::isfinite(v)) return -2;
                out.putfloat(v);
            }
            continue;
        }
        if(tag>200) return -3;
        const Spec s(tag);
        if(!std::isfinite(scales[e]) || scales[e]<0) return -4;
        out.putfloat(scales[e]);
        if(s.t) {
            const float* x=coords+e*24;
            if(x[0]!=-1.f || x[s.m-1]!=1.f) return -5;
            float last=-1.f;
            for(int j=1;j<s.m-1;++j) {
                if(!(x[j]>last && x[j]<1.f)) return -5;
                const u16 code=coord_code(x[j],s.t);
                const float v=coord(code,s.t);
                if(!(v>last && v<1.f)) return -5;
                if(std::abs(v-x[j])>1.3e-7f) return -6;
                if(s.t==1) *out.p++=code;
                else out.put16(code);
                last=v;
            }
        }
        u32 word=0;
        int n=0,lim=1<<(s.k-1);
        for(int j=0;j<s.m;++j) {
            int v=codes[e*24+j];
            if(v < -lim || v>=lim) return -7;
            word |= (u32(v)&(2*lim-1))<<n;
            n+=s.k;
            if(n>=8){ *out.p++=word; word>>=8; n-=8; }
        }
        if(n) *out.p++=word;
    }
    return out.p-buf;
}
struct Reader {
    const u8 *p,*end;
    bool ok(usize n) const {return usize(end-p)>=n;}
    u16 read16(){u16 v=p[0] | p[1]<<8; p+=2; return v;}
    float readfloat(){
        u32 word=p[0] | p[1]<<8 | p[2]<<16 | u32(p[3])<<24;
        float v; std::memcpy(&v,&word,4); p+=4; return v;
    }
};
struct Edge {
    int t,m;
    float scale;
    float x[24];
    i8 q[24];
    float value(float u) const {
        if(t<0) {
            const float p=(u+1.f)*3.f;
            const int k=std::min(int(p),5);
            const float v=p-k,a=1.f-v,vsq=v*v,v3=vsq*v;
            const float b0=a*a*a*(1.f/6.f),b1=(3.f*v3-6.f*vsq+4.f)*(1.f/6.f),
                        b2=(-3.f*v3+3.f*vsq+3.f*v+1.f)*(1.f/6.f),b3=v3*(1.f/6.f);
            return b0*x[k]+b1*x[k+1]+b2*x[k+2]+b3*x[k+3]+u*x[9];
        }
        int k;
        float v;
        if(!t) {
            float p=(u+1.f)*(.5f*(m-1)); k=std::min(int(p),m-2); v=p-k;
        } else {
            k=int(std::upper_bound(x+1,x+m-1,u)-(x+1));
            v=(u-x[k])/(x[k+1]-x[k]);
        }
        return (q[k]+v*(q[k+1]-q[k]))*scale;
    }
};
// If n==0 this validates the layout and returns the final width.
// Otherwise it also evaluates a batch. All reads are checked before access.
extern "C" int snulut_eval(const u8* buf,usize size,int din,usize n,const float* in,
                        int dout,float* out) try {
    Reader src{buf,buf+size};
    if(!src.ok(8) || std::memcmp(buf,"AJL2",4)) return -10;
    src.p+=4;
    if(src.read16()!=2) return -10;
    const int depth=src.read16();
    if(!depth) return -10;
    std::vector<float> tmp[2];
    std::vector<Edge> records;
    std::vector<float> bias;
    for(int l=0;l<depth;++l) {
        if(!src.ok(6)) return -11;
        const int d=src.read16(),h=src.read16(),g=src.read16();
        if(!d || !h || d!=din || g!=6) return -12;
        if(!src.ok(4*h+usize(d)*h*7)) return -11;
        bias.resize(h);
        for(int j=0;j<h;++j) {
            bias[j]=src.readfloat();
            if(!std::isfinite(bias[j])) return -2;
        }
        Edge stub;
        const usize count=usize(d)*h;
        if(n) records.resize(count);
        for(usize e=0;e<count;++e) {
            Edge& a=n?records[e]:stub;
            if(!src.ok(1)) return -11;
            const int tag=*src.p++;
            if(!tag) {
                if(!src.ok(40)) return -11;
                a.t=-1;
                for(int k=0;k<10;++k) {
                    a.x[k]=src.readfloat();
                    if(!std::isfinite(a.x[k])) return -2;
                }
                continue;
            }
            if(tag>200) return -3;
            const Spec s(tag);
            if(!src.ok(4+s.coordbytes()+s.codebytes())) return -11;
            a.scale=src.readfloat();
            if(!std::isfinite(a.scale) || a.scale<0) return -4;
            a.t=s.t; a.m=s.m;
            if(s.t) {
                a.x[0]=-1.f; a.x[s.m-1]=1.f;
                for(int k=1;k<s.m-1;++k) {
                    const u16 code=s.t==1? *src.p++ : src.read16();
                    a.x[k]=coord(code,s.t);
                    if(!(a.x[k]>a.x[k-1] && a.x[k]<1.f)) return -5;
                }
            }
            int avail=0,lim=1<<(s.k-1);
            u32 word=0;
            for(int k=0;k<s.m;++k) {
                if(avail<s.k) { word|=u32(*src.p++)<<avail; avail+=8; }
                int v=word&(2*lim-1);
                a.q[k]=v>=lim?v-2*lim:v;
                word>>=s.k; avail-=s.k;
            }
            if(word) return -13;
        }
        if(n) {
            if(n>std::numeric_limits<usize>::max()/h) return -14;
            float* dst;
            if(l==depth-1) {
                if(h!=dout) return -12;
                dst=out;
            } else {
                tmp[l%2].resize(n*h);
                dst=tmp[l%2].data();
            }
            for(usize r=0;r<n;++r) {
                float* y=dst+r*h;
                std::fill_n(y,h,0.f);
                for(int i=0;i<d;i++) {
                    const float u=std::clamp(in[r*d+i],-1.f,1.f);
                    if(!std::isfinite(u)) return -2;
                    const Edge* row=records.data()+usize(i)*h;
                    for(int j=0;j<h;++j) y[j]+=row[j].value(u);
                }
                for(int j=0;j<h;++j) {
                    y[j]+=bias[j];
                    if(!std::isfinite(y[j])) return -2;
                }
            }
            in=dst;
        }
        din=h;
    }
    return src.p==src.end ? din : -15;
} catch (...) { return -14; }
