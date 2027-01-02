#include <algorithm>
#include <cmath>
using namespace std;

// CPU STOMP: one sliding dot product per diagonal. Both directions share each
// pair. Fast path when the strip and row contain only normal windows.
template<bool detector>
void scan(int n,int m,const double *x,const double *mean,const double *inv,
          const double *sq,const int *bad,double *z,double *raw,double *mp){
    constexpr int B=128;
    for(int first=1;first<n;){
        bool far=first>m;
        int w=min(B,(far?n:min(n,m+1))-first);
        double dot[B]={};
        for(int k=0;k<m;k++)
            for(int t=0;t<w;t++) dot[t]+=x[k]*x[first+t+k];
        for(int i=0,j=first;j<n;i++,j++){
            int len=min(w,n-j);
            bool a=bad[i+1]==bad[i];
            double hi=z[i],lo=raw[i],best=mp[i];
            const int *flat=bad+n+1;
            if(far && a && bad[j+len]==bad[j] && inv[i] && flat[j+len]==flat[j]){
                #pragma omp simd reduction(max:hi) reduction(min:lo)
                for(int t=0;t<len;t++){
                    int b=j+t;
                    double d=dot[t];
                    double r=(d-m*mean[i]*mean[b])*inv[i]*inv[b];
                    double e=sq[i]+sq[b]-2*d;
                    hi=max(hi,r); lo=min(lo,e);
                    z[b]=max(z[b],r); raw[b]=min(raw[b],e);
                    dot[t]=d-x[i]*x[b]+x[i+m]*x[b+m];
                }
            }else{
                for(int t=0;t<len;t++){
                    int b=j+t;
                    double d=dot[t];
                    dot[t]=d-x[i]*x[b]+x[i+m]*x[b+m];
                    bool normal=bad[b+1]==bad[b];
                    double r=(inv[i]==0 || inv[b]==0)?
                        (inv[i]==inv[b]?1.:.5):(d-m*mean[i]*mean[b])*inv[i]*inv[b];
                    double e=sq[i]+sq[b]-2*d;
                    if(normal && (far || !a)){hi=max(hi,r);lo=min(lo,e);}
                    if(a && (far || !normal)){z[b]=max(z[b],r);raw[b]=min(raw[b],e);}
                    if(detector && far){best=max(best,r);mp[b]=max(mp[b],r);}
                }
            }
            z[i]=hi;raw[i]=lo;mp[i]=best;
        }
        first+=w;
    }
}
extern "C" void join(int n,int m,int detector,const double *x,const double *mean,
    const double *inv,const double *sq,const int *bad,double *z,double *raw,double *mp){
    (detector?scan<true>:scan<false>)(n,m,x,mean,inv,sq,bad,z,raw,mp);
}
