// Glimmer 1.5 | Metal microbenchmark for eight-position verification.
// macOS on Apple silicon, with Xcode command line tools:
//   xcrun clang++ -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal glimmer_m2.mm -o glimmer_m2
//   ./glimmer_m2             # run next to verify.metal
//   ./glimmer_m2 quick       # only the FFN gate or up shape
//   ./glimmer_m2 cpu         # just test the arithmetic and layout
// Linux CPU test: g++ -O3 -std=c++17 -x c++ glimmer_m2.mm -o check && ./check
//
// Synthetic packed INT4 weights and already rounded per-token INT8 codes.
// No checkpoint or additional dependencies. Measures only Y = X W^T.
// The group size, scale and fractional offset follow Meta's INT4 format.
// The file layout and fragment packing below are specific to this experiment.
// See https://dev.meta.ai/docs/muse-glimmer/quantization
// Fragment register coordinates are Apple's observed SIMD32 layout. All
// variants must pass the CPU reference before their speed can be reported.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

using U = uint32_t;
using H = _Float16;
struct Meta { H scale, offset; };
static_assert(sizeof(H)==2 && sizeof(Meta)==4 && sizeof(int)==4);
static U mix(U x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    x *= 0x846ca68bu; return x ^ (x >> 16);
}
static int row(int lane) { return ((lane >> 2) & 4) | ((lane >> 1) & 3); }
static int col(int lane) { return ((lane >> 1) & 4) | ((lane & 1) << 1); }
static U code(int n, int k) { return mix(U(n)*0x9e3779b9u + U(k)) >> 28; }
static void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
static float fromBits(uint16_t bits) {
    H x; std::memcpy(&x, &bits, 2); return float(x);
}
static U unpack(U p, int i) {
    return 0x54005400u | (((p >> (4*i)) & 0x000f000fu) << 4);
}
static void testPairs() {
    for (int i=0; i<4; i++) for (U a=0;a<16;a++) for (U b=0;b<16;b++) {
        U p=~(0x000f000fu << (4*i)) | ((a | (b<<16)) << (4*i));
        U bits=unpack(p,i);
        require(fromBits(uint16_t(bits))==64+a &&
                fromBits(uint16_t(bits>>16))==64+b,"half2 packing error");
    }
    for (U r=0; r<10000; r++) {
        int s=0, direct=0; float lifted=0;
        for (U k=0; k<256; k++) {
            int x = r==0 ? 127 : r==1 ? -127 : int(mix(r*256+k)%255)-127;
            int q = r<2 ? 15 : int(code(r,k));
            s+=x; direct+=x*q;
            lifted+=x*fromBits(uint16_t(unpack(q,0)));
        }
        require(lifted-64*s==float(direct),"shift correction error");
    }
}

struct Problem {
    int K,N,G;
    // A single logical INT8 value per half. This avoids re-casting X in
    // every output tile. Sums are signed and computed before widening.
    std::vector<H> x;
    std::vector<U> w;
    std::vector<Meta> meta;
    std::vector<int> sums;
    std::array<float,8> xs{};
    // [N/32][K/32][32 SIMD lanes][4 strips of 8 output channels]
    size_t wordIndex(int n,int k,int lane) const {
        return ((size_t(n/32)*(K/32)+k/32)*32+lane)*4+(n/8)%4;
    }
    Problem(int k,int n):K(k),N(n),G(k/256),x(8*k),w(size_t(n)*k/8),
                         meta(size_t(n)*G),sums(8*G,0) {
        require(K%256==0 && N%64==0,"unsupported shape");
        for(int m=0;m<8;m++){
            xs[m]=(m+1)/512.0f;
            for(int i=0;i<K;i++){
                int a=int(mix(U(m*K+i)+923)%255)-127;
                x[m*K+i]=H(a); sums[m*G+i/256]+=a;
            }
        }
        for(int g=0;g<G;g++) for(int j=0;j<N;j++) {
            U h=mix(U(g*N+j)+147);
            meta[g*N+j]={H((1+(h&63))/8192.0f),H(-4.0f-float((h>>8)&255)/32)};
        }
        // 32 output channels x 32 consecutive K values = 512 bytes.
        // A lane holds four pairs of 4-bit codes. Each pair belongs to
        // the same two output channels but a different K-fragment.
        for(int j=0;j<N;j+=8) for(int k0=0;k0<K;k0+=32)
        for(int l=0;l<32;l++){
            U word=0;
            for(int i=0;i<4;i++) {
                int kk=k0+8*i+row(l), nn=j+col(l);
                word |= (code(nn,kk) | (code(nn+1,kk)<<16)) << (4*i);
            }
            w[wordIndex(j,k0,l)]=word;
        }
    }
    // Independently regenerate the uncompressed codes. Evaluate s*(q+o)
    // in double precision without the rearranged sum or fragment layout.
    double reference(int m,int n) const {
        double y=0;
        for(int k=0;k<K;k++){
            Meta a=meta[(k/256)*N+n];
            y+=double(x[m*K+k])*double(a.scale)*(double(code(n,k))+double(a.offset));
        }
        return y*xs[m];
    }
    void check(const float *out,bool all) const {
        int count=all?N:std::min(N,256);
        for(int m=0;m<8;m++) for(int j=0;j<count;j++){
            int n=all?j:(j<64?j:j<128?N-1-(j-64):int(mix(U(m*count+j))%N));
            double r=reference(m,n), v=out[m*N+n];
            if(!std::isfinite(v) || std::abs(v-r)>0.00025+0.00003*std::abs(r)){
                std::fprintf(stderr,"m=%d n=%d  CPU=%.9g  result=%.9g\n",m,n,r,v);
                throw std::runtime_error("reference mismatch, do not use this kernel");
            }
        }
    }
    // Portable simulation of the actual packed words, separate from
    // the CPU reference. Includes the transposed 8x8 weight fragments.
    void cpuCheck() const {
        std::vector<float> y(size_t(8)*N,0);
        for(int m=0;m<8;m++) for(int j=0;j<N;j+=8) for(int g=0;g<G;g++){
            float dot[8]={};
            for(int c=0;c<8;c++) for(int l=0;l<32;l++) {
                U p=w[wordIndex(j,g*256+c*32,l)];
                for(int i=0;i<4;i++){
                    U bits=unpack(p,i);
                    float a=float(x[m*K+256*g+32*c+8*i+row(l)]);
                    dot[col(l)]+=a*fromBits(uint16_t(bits));
                    dot[col(l)+1]+=a*fromBits(uint16_t(bits>>16));
                }
            }
            for(int c=0;c<8;c++) {
                Meta a=meta[g*N+j+c]; float s=float(sums[m*G+g]);
                float centered=std::fma(float(a.offset),s,dot[c]-64.0f*s);
                float &v=y[m*N+j+c]; v=std::fma(float(a.scale),centered,v);
                if(g==G-1)v*=xs[m];
            }
        }
        check(y.data(),true);
    }
};

#ifdef __APPLE__
static const char *metalWrapper=R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
#define ROWS 1
#define TILED 1
// STRIPS = number of 8-column matrices per SIMD group.
// LIFT = 1 constructs q+64 directly as binary16; 0 converts q normally.
// No communication across SIMD groups and no threadgroup scratch space.
kernel void verify8(
    device const half *x [[buffer(0)]],
    device const uint *w [[buffer(1)]],
    device const half2 *meta [[buffer(2)]],
    device const int *sums [[buffer(3)]],
    device const float *xs [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
)MSL";

struct Candidate {
    int strips,lift,sg;
    id<MTLComputePipelineState> pipeline;
    std::vector<double> ms;
};
static void metalError(NSError *err) {
    if(err) throw std::runtime_error([[err localizedDescription] UTF8String]);
    throw std::runtime_error("Metal operation failed");
}
static void bench(id<MTLDevice> dev,id<MTLCommandQueue> queue,
                  NSString *body,int k,int n) {
    @autoreleasepool {
        std::vector<Candidate> tests;
        NSError *err=nil;
        for(int strips:{1,2,4}) for(int lift:{0,1}) {
            NSString *src=[NSString stringWithFormat:@"#define STRIPS %d\n#define LIFT %d\n%sconst uint K=%d, N=%d, G=K/256;\n%@\n}",
                           strips,lift,metalWrapper,k,n,body];
            MTLCompileOptions *opts=[[MTLCompileOptions alloc] init];
            // Keep offset correction and accumulation order explicit.
            opts.mathMode=MTLMathModeSafe;
            id<MTLLibrary> lib=[dev newLibraryWithSource:src options:opts error:&err];
            if(!lib) metalError(err);
            id<MTLFunction> fn=[lib newFunctionWithName:@"verify8"];
            require(fn!=nil,"missing verify8 kernel");
            id<MTLComputePipelineState> ps=[dev newComputePipelineStateWithFunction:fn error:&err];
            if(!ps) metalError(err);
            require([ps threadExecutionWidth]==32,"requires SIMD32");
            for(int sg:{2,4}) if([ps maxTotalThreadsPerThreadgroup]>=NSUInteger(32*sg))
                tests.push_back({strips,lift,sg,ps,{}});
        }
        require(!tests.empty(),"no viable kernels");
        Problem p(k,n);
        auto upload=[&](const auto &v) -> id<MTLBuffer> {
            id<MTLBuffer> b=[dev newBufferWithBytes:v.data() length:v.size()*sizeof(v[0])
                                         options:MTLResourceStorageModeShared];
            require(b!=nil,"buffer allocation failed"); return b;
        };
        // Match the target quantizer's 8x8 activation layout, keeping the
        // independent CPU reference in ordinary row-major order.
        std::vector<H> tiled(p.x.size());
        for(int m=0;m<8;m++) for(int i=0;i<k;i++)
            tiled[(i/8*8+m)*8+i%8]=p.x[m*k+i];
        auto X=upload(tiled), W=upload(p.w), M=upload(p.meta);
        auto S=upload(p.sums), A=upload(p.xs);
        id<MTLBuffer> Y=[dev newBufferWithLength:8u*n*sizeof(float)
                                        options:MTLResourceStorageModeShared];
        require(Y!=nil,"output allocation failed");
        auto run=[&](const Candidate &c,int count) -> double {
            @autoreleasepool {
                std::fill_n(static_cast<float *>([Y contents]),8*n,
                            std::numeric_limits<float>::quiet_NaN());
                id<MTLCommandBuffer> cb=[queue commandBuffer];
                id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
                require(enc!=nil,"cannot create encoder");
                [enc setComputePipelineState:c.pipeline];
                [enc setBuffer:X offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:M offset:0 atIndex:2];
                [enc setBuffer:S offset:0 atIndex:3];
                [enc setBuffer:A offset:0 atIndex:4];
                [enc setBuffer:Y offset:0 atIndex:5];
                int channels=8*c.strips*c.sg;
                MTLSize groups=MTLSizeMake((n+channels-1)/channels,1,1);
                MTLSize threads=MTLSizeMake(32*c.sg,1,1);
                for(int i=0;i<count;i++)
                    [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if([cb status]!=MTLCommandBufferStatusCompleted) metalError([cb error]);
                double elapsed=([cb GPUEndTime]-[cb GPUStartTime])*1000.0;
                require(elapsed>0,"GPU timestamps unavailable");
                return elapsed/count;
            }
        };
        const double gb=(p.w.size()*sizeof(U)+p.meta.size()*sizeof(Meta))*1e-9;
        const double tf=16.0*k*n*1e-12;
        const int batch=std::clamp(int(0.45/gb),1,32);
        std::printf("\nK=%d  N=%d  %.2f MB of packed weights + group metadata\n",k,n,gb*1000);
        for(auto &c:tests){
            c.ms.clear(); run(c,1);
            p.check(static_cast<const float *>([Y contents]),n<=256);
        }
        if(n<=256){std::puts("All GPU variants agree on the small shape.");return;}
        // Interleave candidates to reduce clock/thermal bias. Each sample
        // is the average GPU command time across a batch of dispatches.
        for(int r=0;r<11;r++) for(size_t j=0;j<tests.size();j++){
            auto &c=tests[(r+j)%tests.size()];
            c.ms.push_back(run(c,batch));
        }
        std::puts("unpack  cols/SG  SG/TG   median_ms   p90_ms   weight_GB/s   useful_TF/s");
        for(auto &c:tests){
            std::sort(c.ms.begin(),c.ms.end()); double ms=c.ms[5];
            std::printf("%-7s %7d  %5d  %10.4f %8.4f %13.2f %13.3f\n",
                        c.lift?"lift64":"cast",8*c.strips,c.sg,ms,c.ms[9],
                        gb*1000/ms,tf*1000/ms);
        }
        std::fflush(stdout);
    }
}
static void gpu(bool quick) {
    @autoreleasepool {
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        require(dev!=nil,"no Metal device");
        id<MTLCommandQueue> queue=[dev newCommandQueue];
        require(queue!=nil,"no Metal queue");
        std::printf("GPU: %s\n",[[dev name] UTF8String]);
        NSError *err=nil;
        NSString *body=[NSString stringWithContentsOfFile:@"verify.metal"
                                                 encoding:NSUTF8StringEncoding error:&err];
        if(!body) metalError(err);
        bench(dev,queue,body,512,256);
        bench(dev,queue,body,6656,19968);
        if(!quick) {
            bench(dev,queue,body,19968,6656);
            bench(dev,queue,body,6656,8704);
            bench(dev,queue,body,4096,6656);
            bench(dev,queue,body,6656,202048);
        }
    }
}
#endif

int main(int argc,char **argv) {
    try {
        const std::string mode=argc>1?argv[1]:"full";
        require(argc<=2 && (mode=="cpu"||mode=="full"||mode=="quick"),
                "usage: glimmer_m2 [cpu|quick|full]");
        testPairs();
        for(int k:{256,512,4096,6656,19968}) Problem(k,256).cpuCheck();
        std::puts("CPU: PASS (1024 packed pairs, 10000 dot products, 5 packed matrix tests)");
#ifdef __APPLE__
        if(mode!="cpu") gpu(mode=="quick");
#else
        std::puts("Metal needs macOS. Only CPU checks ran.");
#endif
        return 0;
    } catch(const std::exception &e) {
        std::fprintf(stderr,"Error: %s\n",e.what());return 1;
    }
}
