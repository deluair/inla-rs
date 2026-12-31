#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <stdint.h>
#define N 100000
static double d[N], e[N-1];
static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static int kernel(double *restrict x, double *restrict y) {
    double pivot = x[0];
    for (int i=0; i<N-1; ++i) {
        if (pivot <= 0 || !isfinite(pivot)) return 1;
        double a = y[i] / pivot;
        pivot = x[i+1] - a*y[i];
        x[i+1] = pivot;
        y[i] = a;
    }
    if (pivot <= 0 || !isfinite(pivot)) return 1;
    double v = x[N-1] = 1/pivot;
    for (int i=N-2; i>=0; --i)
        x[i] = v = 1/x[i] + y[i]*y[i]*v;
    return 0;
}
int main(void) {
    for (int r=0; r<12; ++r) {
        for (int i=0; i<N; ++i) d[i]=2.125+(i%17)/64.;
        for (int i=0; i<N-1; ++i) e[i]=-1.;
        uint64_t start=now();
        if (kernel(d,e)) return 1;
        uint64_t elapsed=now()-start;
        double sum=0;
        for (int i=0; i<N; ++i) sum+=d[i];
        if (r>=3) printf("%llu %.17e\n",(unsigned long long)elapsed,sum);
    }
    return 0;
}
