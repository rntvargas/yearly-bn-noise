/* Paired label-swap test on all pairwise tables: sum over pairs of the G statistic of homogeneity between the two periods. */
#include "bnexact.c"
static double pairstat(const unsigned char*X1,const unsigned char*X2,int n,int d,int k){ double S=0; double c1[64],c2[64];
  for(int a=0;a<d;a++) for(int b=a+1;b<d;b++){ memset(c1,0,sizeof c1);memset(c2,0,sizeof c2); for(int i=0;i<n;i++){c1[X1[(long)a*n+i]*k+X1[(long)b*n+i]]++;c2[X2[(long)a*n+i]*k+X2[(long)b*n+i]]++;}
    for(int q=0;q<k*k;q++){double m=(c1[q]+c2[q])/2; if(c1[q]>0)S+=2*c1[q]*log(c1[q]/m); if(c2[q]>0)S+=2*c2[q]*log(c2[q]/m);} } return S; }
void pairtest(const double*R1,const double*R2,int n,int d,const int*cl,int nc,int k,int np,u64 seed,double*out){
  unsigned char*X1=malloc((long)n*d),*X2=malloc((long)n*d); disc(R1,n,d,k,X1);disc(R2,n,d,k,X2); out[0]=pairstat(X1,X2,n,d,k); free(X1);free(X2);
  #pragma omp parallel for schedule(dynamic,4)
  for(int r=1;r<=np;r++){ u64 s=seed*1000003ULL+r*7919ULL; rnd(&s); unsigned char*sw=malloc(nc); for(int c=0;c<nc;c++) sw[c]=rnd(&s)>>63;
    double*A=malloc(sizeof(double)*n*d),*Bm=malloc(sizeof(double)*n*d); for(int j=0;j<d;j++) for(int i=0;i<n;i++){long q=(long)j*n+i; int t=sw[cl[i]]; A[q]=t?R2[q]:R1[q]; Bm[q]=t?R1[q]:R2[q];}
    unsigned char*Y1=malloc((long)n*d),*Y2=malloc((long)n*d); disc(A,n,d,k,Y1);disc(Bm,n,d,k,Y2); out[r]=pairstat(Y1,Y2,n,d,k); free(A);free(Bm);free(Y1);free(Y2);free(sw);} }
