
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#define MAXD 14
/* Family scores for every node v and parent mask S with |S|<=K. sc[v*2^d + S]. score: 0=BIC, 1=BDeu, 2=AIC */
static void scores(const unsigned char*X,int n,int d,const int*lev,const double*w,int K,int type,double ess,double*sc){
  int M=1<<d; for(long i=0;i<(long)d*M;i++) sc[i]=-DBL_MAX;
  double N=0; for(int i=0;i<n;i++) N+=w[i];
  int*code=malloc(sizeof(int)*n);
  for(int S=0;S<M;S++){
    int k=__builtin_popcount(S); if(k>K) continue;
    long q=1; memset(code,0,sizeof(int)*n);
    for(int j=0;j<d;j++) if(S>>j&1){ for(int i=0;i<n;i++) code[i]+=q*X[(long)j*n+i]; q*=lev[j]; }
    for(int v=0;v<d;v++) if(!(S>>v&1)){
      int r=lev[v]; double*c=calloc(q*r,sizeof(double)); const unsigned char*xv=X+(long)v*n;
      for(int i=0;i<n;i++) c[(long)code[i]*r+xv[i]]+=w[i];
      double s=0;
      if(type!=1){
        for(long a=0;a<q;a++){ double t=0; for(int b=0;b<r;b++) t+=c[a*r+b]; if(t>0) for(int b=0;b<r;b++){double x=c[a*r+b]; if(x>0) s+=x*log(x/t);} }
        double pen=(type==0)?0.5*log(N):1.0; s-=pen*(r-1)*(double)q;
      } else {
        double aj=ess/q, ajk=aj/r, l1=lgamma(aj), l2=lgamma(ajk);
        for(long a=0;a<q;a++){ double t=0; for(int b=0;b<r;b++) t+=c[a*r+b]; if(t>0){ s+=l1-lgamma(aj+t); for(int b=0;b<r;b++){double x=c[a*r+b]; if(x>0) s+=lgamma(ajk+x)-l2;} } }
      }
      free(c); sc[(long)v*M+S]=s;
    }
  }
  free(code);
}
/* exact optimum by dynamic programming (Silander & Myllymaki). black[v]=mask of forbidden parents */
static double exact(const double*sc,int d,const int*black,int*pa){
  int M=1<<d; double*bs=malloc(sizeof(double)*d*M); int*bp=malloc(sizeof(int)*d*M);
  for(int v=0;v<d;v++) for(int S=0;S<M;S++){ if(S>>v&1) continue;
    double b=(S&black[v])?-DBL_MAX:sc[(long)v*M+S]; int p=S;
    for(int j=0;j<d;j++) if(S>>j&1){ int T=S&~(1<<j); if(bs[(long)v*M+T]>=b-1e-9){ if(bs[(long)v*M+T]>b+1e-9 || __builtin_popcount(bp[(long)v*M+T])<__builtin_popcount(p)){b=bs[(long)v*M+T];p=bp[(long)v*M+T];} } }
    bs[(long)v*M+S]=b; bp[(long)v*M+S]=p; }
  double*f=malloc(sizeof(double)*M); int*sink=malloc(sizeof(int)*M); f[0]=0;
  for(int S=1;S<M;S++){ f[S]=-DBL_MAX; sink[S]=-1; for(int v=0;v<d;v++) if(S>>v&1){ int T=S&~(1<<v); double x=f[T]+bs[(long)v*M+T]; if(sink[S]<0||x>f[S]+1e-9){f[S]=x;sink[S]=v;} } }
  int S=M-1; while(S){int v=sink[S]; S&=~(1<<v); pa[v]=bp[(long)v*M+S];}
  double r=f[M-1]; free(bs);free(bp);free(f);free(sink); return r;
}
static int reach(const int*pa,int d,int from,int to){ /* is there a directed path from->to */
  int seen=1<<to, st=1<<to; while(st){ int v=__builtin_ctz(st); st&=st-1; int p=pa[v]&~seen; if(p>>from&1) return 1; seen|=p; st|=p; } return 0; }
/* tabu search as in standard practice: start empty, best add/delete/reverse, tabu list of visited graphs, ties by variable order */
static double tabu(const double*sc,int d,int K,const int*ord,int tl,int maxt,int*best){
  int M=1<<d; int pa[MAXD]={0}; double cur=0,bst; for(int v=0;v<d;v++) cur+=sc[(long)v*M]; bst=cur; memcpy(best,pa,sizeof(int)*d);
  int (*list)[MAXD]=calloc(tl,sizeof(*list)); int nl=1,pos=1%tl; int stall=0;
  for(int it=0;it<2000&&stall<maxt;it++){
    double bd=-DBL_MAX; int bpa[MAXD]; int found=0;
    for(int a=0;a<d;a++) for(int b=0;b<d;b++) if(a!=b){ int i=ord[a], j=ord[b]; /* consider i->j */
      for(int op=0;op<2;op++){ int np[MAXD]; memcpy(np,pa,sizeof(int)*d); double dl;
        if(pa[j]>>i&1){ if(op==0){ np[j]&=~(1<<i); dl=sc[(long)j*M+np[j]]-sc[(long)j*M+pa[j]]; }
          else { np[j]&=~(1<<i); np[i]|=1<<j; if(__builtin_popcount(np[i])>K) continue; if(reach(np,d,i,j)) continue; dl=sc[(long)j*M+np[j]]-sc[(long)j*M+pa[j]]+sc[(long)i*M+np[i]]-sc[(long)i*M+pa[i]]; } }
        else { if(op==1||(pa[i]>>j&1)) continue; np[j]|=1<<i; if(__builtin_popcount(np[j])>K) continue; if(reach(np,d,j,i)) continue; dl=sc[(long)j*M+np[j]]-sc[(long)j*M+pa[j]]; }
        if(dl<=bd+1e-9) continue; int t=0; for(int q=0;q<nl&&!t;q++) t=!memcmp(list[q],np,sizeof(int)*d); if(t) continue;
        bd=dl; memcpy(bpa,np,sizeof(int)*d); found=1; } }
    if(!found) break; memcpy(pa,bpa,sizeof(int)*d); cur+=bd; memset(list[pos],0,sizeof(list[0])); memcpy(list[pos],pa,sizeof(int)*d); pos=(pos+1)%tl; if(nl<tl) nl++;
    if(cur>bst+1e-9){bst=cur;memcpy(best,pa,sizeof(int)*d);stall=0;} else stall++; }
  free(list); return bst;
}
/* CPDAG: g[i*d+j]=1 if i->j compelled; both 1 if reversible */
static void cpdag(const int*pa,int d,unsigned char*g){
  int adj[MAXD]={0}; for(int j=0;j<d;j++) for(int i=0;i<d;i++) if(pa[j]>>i&1){adj[i]|=1<<j;adj[j]|=1<<i;}
  int dir[MAXD]={0}; /* dir[j] mask of i with compelled i->j */
  for(int j=0;j<d;j++) for(int a=0;a<d;a++) if(pa[j]>>a&1) for(int b=a+1;b<d;b++) if((pa[j]>>b&1)&&!(adj[a]>>b&1)) dir[j]|=(1<<a)|(1<<b);
  int ch=1; while(ch){ ch=0; for(int a=0;a<d;a++) for(int b=0;b<d;b++) if(a!=b&&(adj[a]>>b&1)&&!(dir[b]>>a&1)&&!(dir[a]>>b&1)){ int o=0;
      for(int c=0;c<d&&!o;c++){ if((dir[a]>>c&1)&&c!=b&&!(adj[c]>>b&1)) o=1; if((dir[c]>>a&1)&&(dir[b]>>c&1)) o=1; }
      if(!o) for(int c=0;c<d&&!o;c++) for(int e=c+1;e<d&&!o;e++) if((dir[b]>>c&1)&&(dir[b]>>e&1)&&!(adj[c]>>e&1)&&(adj[a]>>c&1)&&(adj[a]>>e&1)&&!(dir[a]>>c&1)&&!(dir[c]>>a&1)&&!(dir[a]>>e&1)&&!(dir[e]>>a&1)) o=1;
      if(o){dir[b]|=1<<a;ch=1;} } }
  memset(g,0,d*d); for(int i=0;i<d;i++) for(int j=0;j<d;j++) if(i!=j&&(adj[i]>>j&1)){ if(dir[j]>>i&1) g[i*d+j]=1; else if(!(dir[i]>>j&1)) g[i*d+j]=1; }
}
/* algo 0 exact, 1 tabu. Returns score; pa out (parent masks), g out CPDAG */
double learn(const unsigned char*X,int n,int d,const int*lev,const double*w,int K,int type,double ess,int algo,const int*ord,const int*black,int*pa,unsigned char*g){
  double*sc=malloc(sizeof(double)*d*(1<<d)); scores(X,n,d,lev,w,K,type,ess,sc); memset(pa,0,sizeof(int)*d);
  double r= algo==0? exact(sc,d,black,pa): tabu(sc,d,K,ord,10,10,pa); cpdag(pa,d,g); free(sc); return r; }

#include <omp.h>
typedef unsigned long long u64;
static u64 rnd(u64*s){ u64 z=(*s+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
typedef struct{double v;int i;} vi; static int cmp(const void*a,const void*b){double x=((vi*)a)->v,y=((vi*)b)->v; return (x>y)-(x<y);}
/* quantile classes, ties share the class of their mean rank. R,X column-major n x d */
static void disc(const double*R,int n,int d,int k,unsigned char*X){ vi*b=malloc(sizeof(vi)*n);
  for(int j=0;j<d;j++){ for(int i=0;i<n;i++){b[i].v=R[(long)j*n+i];b[i].i=i;} qsort(b,n,sizeof(vi),cmp);
    int i=0; while(i<n){int e=i; while(e+1<n&&b[e+1].v==b[i].v) e++; int c=(int)(((i+e)/2.0+1)/(n+1)*k); if(c>k-1)c=k-1; for(int q=i;q<=e;q++) X[(long)j*n+b[q].i]=c; i=e+1;} } free(b);}
static double llfam(const unsigned char*X,int n,int v,int S,int d,int k){ int*code=calloc(n,sizeof(int)); int q=1; for(int j=0;j<d;j++) if(S>>j&1){for(int i=0;i<n;i++) code[i]+=q*X[(long)j*n+i]; q*=k;}
  double*c=calloc((long)q*k,sizeof(double)); for(int i=0;i<n;i++) c[code[i]*k+X[(long)v*n+i]]+=1; double s=0; for(int a=0;a<q;a++){double t=0; for(int b=0;b<k;b++) t+=c[a*k+b]; if(t>0) for(int b=0;b<k;b++){double x=c[a*k+b]; if(x>0) s+=x*log(x/t);}} free(c);free(code);return s;}
static void stats(const unsigned char*X1,const unsigned char*X2,int n,int d,int k,int K,int type,double ess,const int*pa0,double*out,unsigned char*g1,unsigned char*g2){
  int lev[MAXD]; for(int j=0;j<d;j++) lev[j]=k; int pa[MAXD],bl[MAXD]={0}; double*w=malloc(sizeof(double)*n); for(int i=0;i<n;i++) w[i]=1;
  learn(X1,n,d,lev,w,K,type,ess,0,0,bl,pa,g1); learn(X2,n,d,lev,w,K,type,ess,0,0,bl,pa,g2); free(w);
  int h=0,s=0; for(int i=0;i<d;i++) for(int j=i+1;j<d;j++){ int a=g1[i*d+j]|g1[j*d+i],b=g2[i*d+j]|g2[j*d+i]; h+=a!=b; s+=(g1[i*d+j]!=g2[i*d+j])||(g1[j*d+i]!=g2[j*d+i]); }
  unsigned char*P=malloc((long)2*n*d); for(int j=0;j<d;j++){memcpy(P+(long)j*2*n,X1+(long)j*n,n);memcpy(P+(long)j*2*n+n,X2+(long)j*n,n);}
  double lr=0; for(int v=0;v<d;v++) lr+=2*(llfam(X1,n,v,pa0[v],d,k)+llfam(X2,n,v,pa0[v],d,k)-llfam(P,2*n,v,pa0[v],d,k)); free(P); out[0]=h;out[1]=s;out[2]=lr; }
/* paired label-swap permutation. R1,R2 within-period ranks (column-major), cl cluster id 0..nc-1. out[(np+1)*3], row 0 observed */
void permtest(const double*R1,const double*R2,int n,int d,const int*cl,int nc,int k,int K,int type,double ess,int np,u64 seed,double*out,unsigned char*go1,unsigned char*go2,double*cnt){
  memset(cnt,0,sizeof(double)*d*d); int lev[MAXD]; for(int j=0;j<d;j++) lev[j]=k; int pa0[MAXD],bl[MAXD]={0}; unsigned char g[MAXD*MAXD];
  unsigned char*X1=malloc((long)n*d),*X2=malloc((long)n*d),*P=malloc((long)2*n*d); disc(R1,n,d,k,X1);disc(R2,n,d,k,X2);
  for(int j=0;j<d;j++){memcpy(P+(long)j*2*n,X1+(long)j*n,n);memcpy(P+(long)j*2*n+n,X2+(long)j*n,n);} double*w=malloc(sizeof(double)*2*n); for(int i=0;i<2*n;i++)w[i]=0.5; learn(P,2*n,d,lev,w,K,type,ess,0,0,bl,pa0,g);
  stats(X1,X2,n,d,k,K,type,ess,pa0,out,go1,go2); free(X1);free(X2);free(P);free(w);
  #pragma omp parallel for schedule(dynamic,4)
  for(int r=1;r<=np;r++){ u64 s=seed*1000003ULL+r*7919ULL; rnd(&s); unsigned char*sw=malloc(nc); for(int c=0;c<nc;c++) sw[c]=rnd(&s)>>63;
    double*A=malloc(sizeof(double)*n*d),*Bm=malloc(sizeof(double)*n*d); for(int j=0;j<d;j++) for(int i=0;i<n;i++){long q=(long)j*n+i; int t=sw[cl[i]]; A[q]=t?R2[q]:R1[q]; Bm[q]=t?R1[q]:R2[q];}
    unsigned char*Y1=malloc((long)n*d),*Y2=malloc((long)n*d),h1[MAXD*MAXD],h2[MAXD*MAXD]; disc(A,n,d,k,Y1);disc(Bm,n,d,k,Y2); stats(Y1,Y2,n,d,k,K,type,ess,pa0,out+3*r,h1,h2); for(int i=0;i<d;i++) for(int j=i+1;j<d;j++) if((h1[i*d+j]|h1[j*d+i])!=(h2[i*d+j]|h2[j*d+i])){
#pragma omp atomic
 cnt[i*d+j]+=1;} free(A);free(Bm);free(Y1);free(Y2);free(sw); } }
/* cluster bootstrap with the same draw in all T periods. R: T blocks of column-major n x d. start/len: rows of each cluster (rows sorted by cluster). out: B x T x d x d CPDAGs */
void boot(const double*R,int n,int T,int d,const int*start,const int*len,int nc,int k,int K,int type,double ess,int nb,u64 seed,unsigned char*out){
  int lev[MAXD]; for(int j=0;j<d;j++) lev[j]=k; int bl[MAXD]={0};
  #pragma omp parallel for schedule(dynamic,1)
  for(int b=0;b<nb;b++){ u64 s=seed*1000003ULL+b*7919ULL; rnd(&s); int cap=0,mx=0; for(int c=0;c<nc;c++) if(len[c]>mx) mx=len[c]; int*id=malloc(sizeof(int)*(long)nc*mx); for(int c=0;c<nc;c++){int q=rnd(&s)%nc; for(int e=0;e<len[q];e++) id[cap++]=start[q]+e;}
    double*A=malloc(sizeof(double)*cap*d),*w=malloc(sizeof(double)*cap); unsigned char*X=malloc((long)cap*d); for(int i=0;i<cap;i++) w[i]=1; int pa[MAXD];
    for(int t=0;t<T;t++){ const double*Rt=R+(long)t*n*d; for(int j=0;j<d;j++) for(int i=0;i<cap;i++) A[(long)j*cap+i]=Rt[(long)j*n+id[i]]; disc(A,cap,d,k,X); learn(X,cap,d,lev,w,K,type,ess,0,0,bl,pa,out+((long)b*T+t)*d*d); }
    free(A);free(w);free(X);free(id);} }
