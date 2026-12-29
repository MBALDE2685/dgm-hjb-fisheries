// Monotone explicit finite-difference scheme for the HJB equation, L = 2 (d = 3).
// Each transition of the model (birth, capture, migration) is discretized along its own direction by centred
// differences: the scheme is second-order consistent, and monotone for h <= 1 unit. Closed-form maximization over the
// efforts, explicit in time (order 1, steps limited by the CFL condition). U = 0 outside Omega.
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
typedef double R;
// par: Ks,K1,K2, rs,r1,r2, ms1,ms2, m1s,m2s, m12,m21, q1,q2, Emax, gamma
// zeta*(p q x - c) is given on the grid through zt (cut-off) and pq, c
int fd_solve(int nx,int ny,int nz,R h,const R*ax,const R*ay,const R*az,const unsigned char*in,const float*zt,const R*par,
             const R*pq,const R*c,R T,long nsteps,int nsave,const long*save,float*out,R*work,volatile long*prog){
  const R Ks=par[0],K1=par[1],K2=par[2],rs=par[3],r1=par[4],r2=par[5],ms1=par[6],ms2=par[7],m1s=par[8],m2s=par[9],
          m12=par[10],m21=par[11],q1=par[12],q2=par[13],Em=par[14],ga=par[15];
  const long sx=(long)ny*nz,sy=nz,sz=1,N=(long)nx*ny*nz; R*u=work,*v=work+N; memset(u,0,2*N*sizeof(R));
  const R dt=T/nsteps,ih=1/h,ih2=1/(h*h);
  // z-range of the interior nodes for each (i,j)
  int*lo=malloc(sizeof(int)*nx*ny),*hi=malloc(sizeof(int)*nx*ny);
  for(int i=0;i<nx;i++)for(int j=0;j<ny;j++){int a=nz,b=-1;for(int k=0;k<nz;k++)if(in[(long)i*sx+j*sy+k]){if(k<a)a=k;b=k;}lo[i*ny+j]=a;hi[i*ny+j]=b;}
  int is=0; 
  for(long n=0;n<=nsteps;n++){
    while(is<nsave&&save[is]==n){float*o=out+(long)is*N;
      #pragma omp parallel for
      for(long a=0;a<N;a++)o[a]=(float)u[a]; is++;}
    if(n==nsteps)break; if(prog)*prog=n;
    #pragma omp parallel for collapse(2) schedule(static)
    for(int i=1;i<nx-1;i++)for(int j=1;j<ny-1;j++){
      const int a=lo[i*ny+j],b=hi[i*ny+j]; const R x=ax[i],y=ay[j]; const long o=(long)i*sx+j*sy;
      const R*restrict U=u+o; R*restrict W=v+o; const float*restrict Z=zt+o;
      const R bs=rs*x*(1-x/Ks),b1=r1*y*(1-y/K1),A1=ms1*x,B1=m1s*y;
      const R w01=A1+B1,c1=pq[0]*y-c[0],g1=q1*y;
      #pragma GCC ivdep
      for(int k=a;k<=b;k++){
        const R z=az[k],b2=r2*z*(1-z/K2),A2=ms2*x,B2=m2s*z,A3=m12*y,B3=m21*z,w02=A2+B2,w12=A3+B3;
        const R u0=U[k],xp=U[k+sx],xm=U[k-sx],yp=U[k+sy],ym=U[k-sy],zp=U[k+sz],zm=U[k-sz];
        // each transition of rate w along the direction d contributes w*(d.grad U + 1/2 d^T Hess U d), discretized by
        // centred differences along d: second order, and monotone for h <= 1 (weights w/(2h^2) +- w/(2h) >= 0)
        const R d1p=yp-ym,d2p=zp-zm,c1p=0.5*ih,c2p=0.5*ih2,dy=(yp-2*u0+ym)*ih2,dz=(zp-2*u0+zm)*ih2;
        R Lu=bs*(c1p*(xp-xm)+c2p*(xp-2*u0+xm))+b1*(c1p*d1p+0.5*dy)+b2*(c1p*d2p+0.5*dz);
        const R sya=U[k+sy-sx],syb=U[k-sy+sx],sza=U[k+sz-sx],szb=U[k-sz+sx],yza=U[k+sz-sy],yzb=U[k-sz+sy];
        Lu+=c1p*((A1-B1)*(sya-syb)+(A2-B2)*(sza-szb)+(A3-B3)*(yza-yzb));
        Lu+=c2p*(w01*(sya-2*u0+syb)+w02*(sza-2*u0+szb)+w12*(yza-2*u0+yzb));
        const R g2=q2*z; R k1=Z[k]*c1+g1*(-c1p*d1p+0.5*dy),k2=Z[k]*(pq[1]*z-c[1])+g2*(-c1p*d2p+0.5*dz),H;
        if(ga==0){H=(k1>0?k1*Em:0)+(k2>0?k2*Em:0);}
        else{R e1=k1/(2*ga),e2=k2/(2*ga);e1=e1<0?0:e1;e1=e1>Em?Em:e1;e2=e2<0?0:e2;e2=e2>Em?Em:e2;H=k1*e1-ga*e1*e1+k2*e2-ga*e2*e2;}
        W[k]=in[o+k]?u0+dt*(Lu+H):0;
      }}
    R*t=u;u=v;v=t;
  }
  free(lo);free(hi);return 0;}
