#include "project.hpp"
#include <algorithm>
/* One independent reduction per scalar output. Read each operation in the
   reference order. No allocation of a full 31-channel volume per operation. */
extern "C" int project(int n,int channels,int ops,int ny,int nz,
    const int64_t *index,const Transform* transforms,double *result,int threads)
{
    if(n<=0||channels<1||ops<1||threads<1||ny<1||nz<1)return -1;
    constexpr int blocksize=384;
    const int blocks=(n+blocksize-1)/blocksize;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int b=0;b<blocks;b++) {
        const int start=b*blocksize, count=std::min(n-start,blocksize);
        alignas(64) int ix[blocksize],iy[blocksize],iz[blocksize];
        for(int i=0;i<count;i++){
            int t=index[start+i];
            iz[i]=t%nz; t/=nz; iy[i]=t%ny; ix[i]=t/ny;
        }
        for(int c=0;c<channels;c++){
            alignas(64) double values[blocksize]={};
            for(int g=0;g<ops;g++){
                const auto& tr=transforms[c*ops+g];
                const float* p=tr.ptr;
                const int dx=tr.dx,dy=tr.dy,dz=tr.dz;
                const double factor=tr.sign;
                #pragma omp simd
                for(int i=0;i<count;i++)
                    values[i]+=factor*(double)p[ix[i]*dx+iy[i]*dy+iz[i]*dz];
            }
            double* y=result+static_cast<size_t>(c)*n+start;
            #pragma omp simd
            for(int i=0;i<count;i++)
                y[i]=values[i];
        }
    }
    return 0;
}
