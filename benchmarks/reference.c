#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { workers = 4 };
typedef struct {
    size_t rows, width;
    double *d, *b, *m, *v;
    double k;
} Tile;

static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static inline void sweep(const double *restrict d, const double *restrict b,
                         double *restrict m, double *restrict v,
                         size_t rows, size_t w, double k) {
    for (size_t i=0; i<w; i++) {
        v[i]=1/d[i];
        m[i]=b[i]*v[i];
    }
    double k2=k*k;
    for (size_t t=1; t<rows; t++) {
        for (size_t i=0; i<w; i++) {
            size_t j=t*w+i;
            v[j]=1/(d[j]-k2*v[j-w]);
            m[j]=(b[j]+k*m[j-w])*v[j];
        }
    }
    for (size_t t=rows-1; t-- > 0;) {
        for (size_t i=0; i<w; i++) {
            size_t j=t*w+i;
            double a=k*v[j];
            m[j]+=a*m[j+w];
            v[j]+=a*a*v[j+w];
        }
    }
}
static void *run(void *arg) {
    Tile *p=arg;
    switch (p->width) {
    case 12: sweep(p->d,p->b,p->m,p->v,p->rows,12,p->k); break;
    case 13: sweep(p->d,p->b,p->m,p->v,p->rows,13,p->k); break;
    default: sweep(p->d,p->b,p->m,p->v,p->rows,p->width,p->k);
    }
    return NULL;
}
int main(void) {
    FILE *file=fopen("target/inputs.bin","rb");
    uint64_t dims[2];
    double k;
    if (!file || fread(dims,8,2,file)!=2 || fread(&k,8,1,file)!=1) return 1;
    size_t rows=dims[0], cols=dims[1];
    if (!rows || cols<workers || rows>1000000 || cols>1000) return 1;
    size_t n=rows*cols;
    double *input=malloc(2*n*sizeof(double)), *data=malloc(4*n*sizeof(double));
    if (!input || !data || fread(input,8,2*n,file)!=2*n) return 1;
    fclose(file);
    Tile tiles[workers];
    for (size_t i=0; i<workers; i++) {
        size_t first=i*cols/workers, w=(i+1)*cols/workers-first;
        double *d=data+first*rows;
        tiles[i]=(Tile){rows,w,d,d+n,d+2*n,d+3*n,k};
        for (size_t j=0; j<w*rows; j++) {
            size_t src=(first+j%w)*rows+j/w;
            d[j]=input[src];
            d[n+j]=input[n+src];
        }
    }
    for (int r=0; r<12; ++r) {
        pthread_t threads[workers-1];
        uint64_t start=now();
        for (int i=0; i<workers-1; i++)
            if (pthread_create(&threads[i],NULL,run,tiles+i)) return 1;
        run(tiles+workers-1);
        for (int i=0; i<workers-1; i++)
            if (pthread_join(threads[i],NULL)) return 1;
        uint64_t elapsed=now()-start;
        if (r>=3) printf("%llu\n",(unsigned long long)elapsed);
    }
    for (size_t i=0; i<workers; i++) {
        Tile p=tiles[i];
        for (size_t j=0; j<p.width*rows; j++) {
            size_t dest=(i*cols/workers+j%p.width)*rows+j/p.width;
            input[dest]=p.m[j];
            input[n+dest]=p.v[j];
        }
    }
    file=fopen("target/clang.bin","wb");
    if (!file || fwrite(input,8,2*n,file)!=2*n) return 1;
    free(input);
    free(data);
    return fclose(file)!=0;
}
