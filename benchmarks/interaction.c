// Same grouped, shifted reduction and weighted interaction as Rust.
#include <assert.h>
#include <math.h>
#include <string.h>
typedef double Pair __attribute__((ext_vector_type(2)));
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct { double f, mse; size_t df, error_df; } Result;
static double moments(const double *y, size_t n, double *mean) {
    double origin=y[0], total=0, squares=0;
    for (size_t start=0; start<n; start+=4096) {
        size_t len=n-start < 4096 ? n-start : 4096;
        const double *x=y+start;
        Pair sums[8]={0}, ss[8]={0};
        size_t i=0;
        for (; i+16<=len; i+=16) {
            for (size_t j=0; j<8; ++j) {
                Pair v;
                memcpy(&v,x+i+2*j,sizeof v);
                v-=origin;
                sums[j]+=v;
                ss[j]=__builtin_elementwise_fma(v,v,ss[j]);
            }
        }
        double part=0, part_ss=0;
        for (int j=0; j<16; ++j) {
            part+=sums[j/2][j%2];
            part_ss+=ss[j/2][j%2];
        }
        total+=part;
        squares+=part_ss;
        for (; i<len; ++i) {
            double v=x[i]-origin;
            total+=v;
            squares=fma(v,v,squares);
        }
    }
    double delta=total/n;
    *mean=origin+delta;
    double sse=squares-total*delta;
    if (sse<1e-4*squares) {
        sse=0;
        for (size_t i=0; i<n; ++i) {
            double v=(y[i]-origin)-delta;
            sse+=v*v;
        }
    }
    return sse;
}
static Result fit(const double *y, const size_t *offsets, size_t cells) {
    double weight=0, diff=0, ss=0, sse=0;
    for (size_t i=0; i<cells; i+=2) {
        double means[2], inv=0;
        for (int j=0; j<2; ++j) {
            const double *x = y + offsets[i+j];
            size_t n = offsets[i+j+1] - offsets[i+j];
            sse += moments(x,n,&means[j]);
            inv += 1.0/n;
        }
        double w=1/inv, d=means[1]-means[0], delta=d-diff;
        weight += w;
        diff += delta*(w/weight);
        ss += w*delta*(d-diff);
    }
    size_t df=cells/2-1, de=offsets[cells]-cells;
    double mse=sse/de;
    return (Result){ss/df/mse,mse,df,de};
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+1e-9*t.tv_nsec;
}
int main(int argc, char **argv) {
    assert(argc==4);
    FILE *file=fopen(argv[1],"r");
    char line[256];
    assert(file && fgets(line,sizeof line,file));
    size_t n=0, cells=0, cap=16384;
    double *y=malloc(cap*sizeof *y);
    size_t *offsets=malloc((cap+1)*sizeof *offsets);
    while (fgets(line,sizeof line,file)) {
        if (n==cap) {
            cap*=2;
            y=realloc(y,cap*sizeof *y);
            offsets=realloc(offsets,(cap+1)*sizeof *offsets);
        }
        char *p;
        size_t a=strtoul(line,&p,10), b=strtoul(p+1,&p,10);
        size_t cell=2*a+b;
        if (cell==cells) offsets[cells++]=n;
        assert(cell+1==cells);
        y[n++]=strtod(p+1,NULL);
    }
    fclose(file);
    assert(cells>=4 && cells%2==0);
    offsets[cells]=n;
    Result r=fit(y,offsets,cells);
    printf("%.17g %.17g %zu %zu\n",r.f,r.mse,r.df,r.error_df);
    int batches=atoi(argv[2]), reps=atoi(argv[3]);
    for (int i=0; i<batches; ++i) {
        double start=now();
        for (int j=0; j<reps; ++j) {
            __asm__ volatile("" ::: "memory");
            Result out=fit(y,offsets,cells);
            __asm__ volatile("" : : "m"(out) : "memory");
        }
        printf("%.17g\n",(now()-start)*1000/reps);
    }
    free(y);
    free(offsets);
}
