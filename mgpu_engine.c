/* mgpu engine: persistent device buffers and per-expression compiled kernels.
   Written in C because Mirai 0.5.4 can neither keep arrays between exported
   calls nor compile kernels at run time. Talks to OpenCL directly (loaded at
   run time) and interprets on the CPU when there is no device. Not thread-safe. */
#define _CRT_SECURE_NO_WARNINGS /* getenv and strcpy are used safely here */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN /* windows.h otherwise defines names such as "small" */
#include <windows.h>
#define API __declspec(dllexport)
#define CL __stdcall
#else
#include <dlfcn.h>
#define API __attribute__((visibility("default")))
#define CL
#endif

enum { MG_E_ARGS = -1, MG_E_PROGRAM = -4, MG_E_HANDLE = -5, MG_E_DEVICE = -6, MG_E_MEMORY = -7 };
#define MAXVARS 16
#define MAXBUF 4096
#define MAXOPS 4096
#define ND 8 /* most array dimensions; a neighbour entry is 1 + ND ints */

typedef void *obj;
#define FN(r, n, a) static r(CL *n) a;
FN(int, clGetPlatformIDs, (unsigned, obj *, unsigned *))
FN(int, clGetDeviceIDs, (obj, uint64_t, unsigned, obj *, unsigned *))
FN(obj, clCreateContext, (void *, unsigned, const obj *, void *, void *, int *))
FN(obj, clCreateCommandQueue, (obj, obj, uint64_t, int *))
FN(obj, clCreateProgramWithSource, (obj, unsigned, const char **, const size_t *, int *))
FN(int, clBuildProgram, (obj, unsigned, const obj *, const char *, void *, void *))
FN(obj, clCreateKernel, (obj, const char *, int *))
FN(obj, clCreateBuffer, (obj, uint64_t, size_t, void *, int *))
FN(int, clSetKernelArg, (obj, unsigned, size_t, const void *))
FN(int, clEnqueueNDRangeKernel, (obj, obj, unsigned, const size_t *, const size_t *, const size_t *, unsigned, void *, void *))
FN(int, clEnqueueReadBuffer, (obj, obj, unsigned, size_t, size_t, void *, unsigned, void *, void *))
FN(int, clEnqueueWriteBuffer, (obj, obj, unsigned, size_t, size_t, const void *, unsigned, void *, void *))
FN(int, clFinish, (obj))
FN(int, clReleaseMemObject, (obj))
FN(int, clReleaseKernel, (obj))
FN(int, clReleaseProgram, (obj))
FN(int, clGetDeviceInfo, (obj, unsigned, size_t, void *, size_t *))

static int state; /* 0 untried, 1 device, -1 CPU */
static obj ctx, queue, device;
static char devname[128];

static int load(void) {
#ifdef _WIN32
    HMODULE l = LoadLibraryA("OpenCL.dll");
#define SYM(n) if (!l || !(*(void **)&n = (void *)GetProcAddress(l, #n))) return 0;
#else
    void *l = dlopen("libOpenCL.so.1", RTLD_NOW);
    if (!l) l = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW);
#define SYM(n) if (!l || !(*(void **)&n = dlsym(l, #n))) return 0;
#endif
    SYM(clGetPlatformIDs) SYM(clGetDeviceIDs) SYM(clCreateContext) SYM(clCreateCommandQueue)
    SYM(clCreateProgramWithSource) SYM(clBuildProgram) SYM(clCreateKernel) SYM(clCreateBuffer)
    SYM(clSetKernelArg) SYM(clEnqueueNDRangeKernel) SYM(clEnqueueReadBuffer) SYM(clEnqueueWriteBuffer)
    SYM(clFinish) SYM(clReleaseMemObject) SYM(clReleaseKernel) SYM(clReleaseProgram) SYM(clGetDeviceInfo)
    return 1;
}

/* Same device rules as Mirai: MIRAI_GPU=0 off, any/force also allow CPU devices. */
static void init(void) {
    if (state) return;
    state = -1;
    const char *mode = getenv("MIRAI_GPU");
    if ((mode && !strcmp(mode, "0")) || !load()) return;
    obj plats[8];
    unsigned np = 0, best = 0;
    if (clGetPlatformIDs(8, plats, &np)) return;
    int any = mode && (!strcmp(mode, "any") || !strcmp(mode, "force"));
    for (int pass = 0; pass < (any ? 2 : 1) && !device; pass++)
        for (unsigned p = 0; p < np && p < 8; p++) {
            obj d[8];
            unsigned nd = 0;
            if (clGetDeviceIDs(plats[p], pass ? 0xFFFFFFFFu : 4, 8, d, &nd)) continue;
            for (unsigned k = 0; k < nd && k < 8; k++) {
                unsigned cu = 0;
                clGetDeviceInfo(d[k], 0x1002, sizeof cu, &cu, NULL);
                if (!device || cu > best) device = d[k], best = cu;
            }
        }
    if (!device) return;
    int err = 0;
    ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (!ctx || err) return;
    queue = clCreateCommandQueue(ctx, device, 0, &err);
    if (!queue || err) return;
    clGetDeviceInfo(device, 0x102B, sizeof devname - 1, devname, NULL);
    state = 1;
}

/* ── buffers ── */
typedef struct { int used, es; int64_t n; obj mem; void *host; } buffer;
static buffer bufs[MAXBUF];

static buffer *get(int64_t h) {
    return h > 0 && h <= MAXBUF && bufs[h - 1].used ? &bufs[h - 1] : NULL;
}
/* Freed device buffers are kept for reuse: allocating is slow on many drivers,
   and temporaries come in the same few sizes. */
#define POOL 32
#define POOL_BYTES ((size_t)256 << 20)
static struct { obj mem; size_t bytes; } pool[POOL];
static size_t pooled;

API void mi_MgpuReleaseCache(void) {
    for (int i = 0; i < POOL; i++)
        if (pool[i].mem) clReleaseMemObject(pool[i].mem), pool[i].mem = NULL;
    pooled = 0;
}

static int make(buffer *b) { /* storage for b->n elements */
    int err = 0;
    if (state == 1) {
        size_t bytes = (size_t)b->n * b->es;
        for (int i = 0; i < POOL; i++)
            if (pool[i].mem && pool[i].bytes == bytes) {
                b->mem = pool[i].mem, pool[i].mem = NULL, pooled -= bytes;
                return 1;
            }
        b->mem = clCreateBuffer(ctx, 1, bytes, NULL, &err);
        if (!b->mem || err) { /* out of memory: give the cache back and retry once */
            mi_MgpuReleaseCache();
            b->mem = clCreateBuffer(ctx, 1, bytes, NULL, &err);
        }
        return b->mem && !err;
    }
    return (b->host = calloc((size_t)b->n, b->es)) != NULL;
}
static void drop(buffer *b) {
    size_t bytes = (size_t)b->n * b->es;
    for (int i = 0; b->mem && i < POOL && pooled + bytes <= POOL_BYTES; i++)
        if (!pool[i].mem) pool[i].mem = b->mem, pool[i].bytes = bytes, pooled += bytes, b->mem = NULL;
    if (b->mem) clReleaseMemObject(b->mem);
    free(b->host);
    b->mem = NULL;
    b->host = NULL;
}

API int64_t mi_MgpuAlloc(int64_t n, int32_t elemSize) {
    init();
    if (n <= 0 || n > ((int64_t)1 << 40) || (elemSize != 4 && elemSize != 8)) return MG_E_ARGS;
    for (int i = 0; i < MAXBUF; i++)
        if (!bufs[i].used) {
            buffer b = {1, elemSize, n, NULL, NULL};
            if (!make(&b)) return MG_E_MEMORY;
            bufs[i] = b;
            return i + 1;
        }
    return MG_E_MEMORY;
}
API int32_t mi_MgpuFree(int64_t h) {
    buffer *b = get(h);
    if (!b) return MG_E_HANDLE;
    drop(b);
    b->used = 0;
    return 0;
}
API int32_t mi_MgpuWrite(int64_t h, const void *src) {
    buffer *b = get(h);
    if (!b || !src) return MG_E_HANDLE;
    if (state == 1) return clEnqueueWriteBuffer(queue, b->mem, 1, 0, (size_t)b->n * b->es, src, 0, NULL, NULL) ? MG_E_DEVICE : 0;
    memcpy(b->host, src, (size_t)b->n * b->es);
    return 0;
}
API int32_t mi_MgpuRead(int64_t h, void *dst) {
    buffer *b = get(h);
    if (!b || !dst) return MG_E_HANDLE;
    if (state == 1) return clEnqueueReadBuffer(queue, b->mem, 1, 0, (size_t)b->n * b->es, dst, 0, NULL, NULL) ? MG_E_DEVICE : 0;
    memcpy(dst, b->host, (size_t)b->n * b->es);
    return 0;
}
API const char *mi_MgpuDeviceName(void) {
    init();
    return state == 1 ? devname : "CPU";
}

/* ── programs ── */
static int arity(int op) {
    if (op == 1 || op == 2 || op == 13 || op == 22 || op == 23 || op == 31) return 0;
    if ((op >= 7 && op <= 11) || op == 14 || op == 15 || (op >= 18 && op <= 21)) return 1;
    if ((op >= 3 && op <= 6) || op == 12 || op == 16 || op == 17 || (op >= 24 && op <= 29)) return 2;
    return op == 30 ? 3 : -1;
}
static int valid(const int32_t *ops, const int32_t *args, int len, int nvars, int nconsts, int noffs, const int32_t *offs) {
    int sp = 0;
    for (int pc = 0; pc < len; pc++) {
        int op = ops[pc], a = args[pc], k = arity(op);
        if (k < 0 || sp < k) return 0;
        if ((op == 2 && (a < 0 || a >= nconsts)) || (op == 13 && nvars < 2) || (op == 23 && (a < 0 || a >= ND)) ||
            (op == 31 && (a < 0 || a >= nvars)) || (op == 22 && (a < 0 || a >= noffs || offs[a * (ND + 1)] < 0 || offs[a * (ND + 1)] >= nvars)))
            return 0;
        sp += 1 - k;
    }
    return len == 0 || sp == 1;
}

typedef struct { char *p; size_t n, cap; int bad; } str;
static void add(str *s, const char *fmt, ...);
#include <stdarg.h>
static void add(str *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (s->n + need + 1 > s->cap) {
        size_t cap = (s->n + need + 1) * 2;
        char *p = realloc(s->p, cap);
        if (!p) { s->bad = 1; return; }
        s->p = p, s->cap = cap;
    }
    va_start(ap, fmt);
    vsnprintf(s->p + s->n, need + 1, fmt, ap);
    va_end(ap);
    s->n += need;
}

static const char *unary(int op) {
    switch (op) {
    case 7: return "sin"; case 8: return "cos"; case 9: return "tanh"; case 10: return "sqrt";
    case 11: return "fabs"; case 14: return "exp"; case 15: return "log"; case 18: return "-";
    case 19: return "floor"; case 20: return "ceil"; default: return "atan";
    }
}
static const char *infix(int op) {
    switch (op) {
    case 3: return "+"; case 4: return "-"; case 5: return "*"; case 6: return "/"; case 24: return "<";
    case 25: return "<="; case 26: return ">"; case 27: return ">="; case 28: return "=="; default: return "!=";
    }
}

/* One kernel per stage: every state's new value is computed from the old values. */
static char *generate(int dbl, int nstate, int nvars, const int32_t *ops, const int32_t *args, const int32_t *lens,
                      const double *consts, const int32_t *offs, int mode) {
    const char *T = dbl ? "double" : "float";
    str s = {0};
    if (dbl) add(&s, "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n");
    add(&s, "long sh(long c,long o,long n){long j=c+o;if(j>=0&&j<n)return j;%s}\n",
        mode == 0 ? "return j<0?0:n-1;" : mode == 1 ? "return ((j%n)+n)%n;" : "return -1;");
    add(&s, "__kernel void k(");
    for (int v = 0; v < nvars; v++) add(&s, "__global const %s*v%d,", T, v);
    for (int v = 0; v < nstate; v++) add(&s, "__global %s*o%d,", T, v);
    add(&s, "__constant long*d,__constant %s*K,int check,%s tol,__global int*changed){\n"
            "long i=get_global_id(0);\n", T, T);
    add(&s, "long r=i;\n");
    for (int x = ND - 1; x >= 0; x--) add(&s, "long c%d=r%%d[%d];r/=d[%d];\n", x, x, x);
    int pc = 0, t = 0;
    for (int v = 0; v < nstate; v++) {
        int stack[MAXOPS], sp = 0;
        for (int end = pc + lens[v]; pc < end; pc++) {
            int op = ops[pc], a = args[pc], k = arity(op);
            int x = k > 0 ? stack[sp - k] : 0, y = k > 1 ? stack[sp - k + 1] : 0, z = k > 2 ? stack[sp - 1] : 0;
            if (op == 22) {
                const int32_t *o = offs + a * (ND + 1);
                add(&s, "long j%d=0;int in%d=1;\n", t, t);
                for (int x = 0; x < ND; x++) {
                    if (o[x + 1])
                        add(&s, "{long n=sh(c%d,%d,d[%d]);if(n<0)in%d=0;else j%d=j%d*d[%d]+n;}\n", x, o[x + 1], x, t, t, t, x);
                    else
                        add(&s, "j%d=j%d*d[%d]+c%d;\n", t, t, x, x);
                }
                add(&s, "%s t%d=in%d?v%d[j%d]:(%s)0;\n", T, t, t, o[0], t, T);
            } else {
                add(&s, "%s t%d=", T, t);
                if (op == 1) add(&s, "v0[i]");
                else if (op == 13) add(&s, "v1[i]");
                else if (op == 31) add(&s, "v%d[i]", a);
                else if (op == 23) add(&s, "(%s)c%d", T, a);
                else if (op == 2) add(&s, "K[%d]", a);
                else if (k == 1) add(&s, "%s(t%d)", unary(op), x);
                else if (op == 12) add(&s, "pow(t%d,t%d)", x, y);
                else if (op == 16) add(&s, "t%d<t%d?t%d:t%d", x, y, x, y);
                else if (op == 17) add(&s, "t%d>t%d?t%d:t%d", x, y, x, y);
                else if (op == 30) add(&s, "t%d!=0?t%d:t%d", x, y, z);
                else if (op >= 24) add(&s, "(t%d%st%d)?(%s)1:(%s)0", x, infix(op), y, T, T);
                else add(&s, "t%d%st%d", x, infix(op), y);
                add(&s, ";\n");
            }
            sp -= k;
            stack[sp++] = t++;
        }
        if (lens[v]) add(&s, "o%d[i]=t%d;if(check&&!(fabs(t%d-v%d[i])<=tol))changed[0]=1;\n", v, stack[0], stack[0], v);
        else add(&s, "o%d[i]=v%d[i];\n", v, v);
    }
    add(&s, "}\n");
    if (s.bad) { free(s.p); return NULL; }
    return s.p;
}

typedef struct { char *src; obj prog, kernel; } cached;
#define CACHE 256
static cached cache[CACHE];
static int cacheNext;

static obj compile(const char *src) { /* takes a copy; cache is round-robin */
    for (int i = 0; i < CACHE; i++)
        if (cache[i].src && !strcmp(cache[i].src, src)) return cache[i].kernel;
    int err = 0;
    obj p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err), k = NULL;
    if (!p || err) return NULL;
    if (clBuildProgram(p, 1, &device, "", NULL, NULL) || !(k = clCreateKernel(p, "k", &err)) || err) {
        clReleaseProgram(p);
        return NULL;
    }
    cached *c = &cache[cacheNext++ % CACHE];
    if (c->src) free(c->src), clReleaseKernel(c->kernel), clReleaseProgram(c->prog);
    c->src = malloc(strlen(src) + 1);
    if (c->src) strcpy(c->src, src);
    c->prog = p, c->kernel = k;
    return k;
}

/* ── CPU fallback ── */
static int64_t shift(int64_t c, int64_t o, int64_t n, int mode) {
    int64_t j = c + o;
    if (j >= 0 && j < n) return j;
    return mode == 0 ? (j < 0 ? 0 : n - 1) : mode == 1 ? ((j % n) + n) % n : -1;
}
static double load1(const buffer *b, int64_t i) { return b->es == 4 ? ((float *)b->host)[i] : ((double *)b->host)[i]; }

static double eval(buffer **v, const int32_t *ops, const int32_t *args, int len, const double *consts,
                   const int32_t *offs, const int64_t *d, int64_t i, int mode, int f32) {
    static double s[MAXOPS];
    int64_t c[ND], rest = i;
    for (int x = ND - 1; x >= 0; x--) c[x] = rest % d[x], rest /= d[x];
    int sp = 0;
    for (int pc = 0; pc < len; pc++) {
        int op = ops[pc], a = args[pc], k = arity(op);
        sp -= k;
        double x = k > 0 ? s[sp] : 0, y = k > 1 ? s[sp + 1] : 0, r = 0;
        switch (op) {
        case 1: r = load1(v[0], i); break;
        case 13: r = load1(v[1], i); break;
        case 31: r = load1(v[a], i); break;
        case 2: r = consts[a]; break;
        case 23: r = (double)c[a]; break;
        case 22: {
            const int32_t *o = offs + a * (ND + 1);
            int64_t j = 0;
            for (int ax = 0; ax < ND && j >= 0; ax++) {
                int64_t n = shift(c[ax], o[ax + 1], d[ax], mode);
                j = n < 0 ? -1 : j * d[ax] + n;
            }
            r = j < 0 ? 0 : load1(v[o[0]], j);
            break;
        }
        case 3: r = x + y; break; case 4: r = x - y; break; case 5: r = x * y; break; case 6: r = x / y; break;
        case 7: r = sin(x); break; case 8: r = cos(x); break; case 9: r = tanh(x); break; case 10: r = sqrt(x); break;
        case 11: r = fabs(x); break; case 12: r = pow(x, y); break; case 14: r = exp(x); break; case 15: r = log(x); break;
        case 16: r = x < y ? x : y; break; case 17: r = x > y ? x : y; break; case 18: r = -x; break;
        case 19: r = floor(x); break; case 20: r = ceil(x); break; case 21: r = atan(x); break;
        case 24: r = x < y; break; case 25: r = x <= y; break; case 26: r = x > y; break;
        case 27: r = x >= y; break; case 28: r = x == y; break; case 29: r = x != y; break;
        case 30: r = x != 0 ? y : s[sp + 2]; break;
        }
        s[sp++] = f32 ? (double)(float)r : r;
    }
    return s[0];
}

/* Runs `nstages` stages `steps` times over nstate buffers (updated) and naux
   read-only buffers. lens has nstages*nstate entries (0 = leave that state).
   offs holds 5 int32 per neighbour: variable, then 4 axis offsets.
   tol >= 0: every `every` steps, stop once no value changed by more than tol
   during that step. Returns the number of steps run, or a negative status. */
API int32_t mi_MgpuIterateND(const int64_t *states, int32_t nstate, const int64_t *aux, int32_t naux,
                           const int32_t *ops, const int32_t *args, const int32_t *lens, int32_t nstages,
                           const double *consts, int32_t nconsts, const int32_t *offs, int32_t noffs,
                           const int64_t *dims, int32_t mode, int32_t steps, double tol, int32_t every) {
    int nvars = nstate + naux;
    if (!states || !ops || !args || !lens || !dims || nstate < 1 || naux < 0 || nvars > MAXVARS || nstages < 1 ||
        nstages > 32 || steps < 0 || mode < 0 || mode > 2 || (tol >= 0 && every < 1) || (naux && !aux))
        return MG_E_ARGS;
    buffer *v[MAXVARS];
    for (int i = 0; i < nvars; i++) {
        v[i] = get(i < nstate ? states[i] : aux[i - nstate]);
        if (!v[i]) return MG_E_HANDLE;
        if (v[i]->n != v[0]->n || v[i]->es != v[0]->es) return MG_E_ARGS;
        for (int j = 0; j < i && j < nstate; j++)
            if (v[i] == v[j]) return MG_E_ARGS;
    }
    int64_t n = v[0]->n, prod = 1;
    for (int d = 0; d < ND; d++) {
        if (dims[d] < 1 || dims[d] > n / prod) return MG_E_ARGS;
        prod *= dims[d];
    }
    if (prod != n) return MG_E_ARGS;
    int total = 0;
    for (int i = 0; i < nstages * nstate; i++) {
        if (lens[i] < 0 || lens[i] > MAXOPS - total) return MG_E_PROGRAM;
        if (!valid(ops + total, args + total, lens[i], nvars, nconsts, noffs, offs)) return MG_E_PROGRAM;
        total += lens[i];
    }

    int dbl = v[0]->es == 8, start[32], status = 0, done = 0;
    char *src[32] = {0};
    buffer next[MAXVARS];
    memset(next, 0, sizeof next);
    obj changed = NULL, dimbuf = NULL, constbuf = NULL;
    for (int i = 0; i < nstate; i++) {
        next[i] = *v[i], next[i].mem = NULL, next[i].host = NULL;
        if (!make(&next[i])) { status = MG_E_MEMORY; goto out; }
    }
    for (int s = 0, pc = 0; s < nstages; s++) {
        start[s] = pc;
        if (state == 1) {
            src[s] = generate(dbl, nstate, nvars, ops + pc, args + pc, lens + s * nstate, consts, offs, mode);
            if (!src[s]) { status = MG_E_MEMORY; goto out; }
            if (!compile(src[s])) { status = MG_E_DEVICE; goto out; }
        }
        for (int i = 0; i < nstate; i++) pc += lens[s * nstate + i];
    }
    if (state == 1) {
        int err = 0;
        changed = clCreateBuffer(ctx, 1, 4, NULL, &err);
        if (!changed || err) { status = MG_E_MEMORY; goto out; }
        dimbuf = clCreateBuffer(ctx, 4, ND * 8, NULL, &err);
        if (!dimbuf || err || clEnqueueWriteBuffer(queue, dimbuf, 1, 0, ND * 8, dims, 0, NULL, NULL)) { status = MG_E_MEMORY; goto out; }
    }
    if (state == 1) {
        int err = 0;
        size_t bytes = (size_t)(nconsts > 0 ? nconsts : 1) * v[0]->es;
        void *k = calloc(1, bytes);
        for (int i = 0; k && i < nconsts; i++) {
            if (dbl) ((double *)k)[i] = consts[i];
            else ((float *)k)[i] = (float)consts[i];
        }
        constbuf = clCreateBuffer(ctx, 4, bytes, NULL, &err);
        if (!k || !constbuf || err || clEnqueueWriteBuffer(queue, constbuf, 1, 0, bytes, k, 0, NULL, NULL)) status = MG_E_MEMORY;
        free(k);
        if (status) goto out;
    }
    for (int step = 0; step < steps; step++) {
        int check = tol >= 0 && (step + 1) % every == 0, moved = 0;
        if (check && state == 1 && clEnqueueWriteBuffer(queue, changed, 1, 0, 4, &moved, 0, NULL, NULL)) { status = MG_E_DEVICE; break; }
        for (int s = 0; s < nstages; s++) {
            const int32_t *len = lens + s * nstate;
            if (state == 1) {
                obj k = compile(src[s]);
                unsigned a = 0;
                int bad = !k;
                float tf = (float)tol;
                for (int i = 0; i < nvars && !bad; i++) bad |= clSetKernelArg(k, a++, sizeof(obj), &v[i]->mem);
                for (int i = 0; i < nstate && !bad; i++) bad |= clSetKernelArg(k, a++, sizeof(obj), &next[i].mem);
                if (!bad) bad |= clSetKernelArg(k, a++, sizeof(obj), &dimbuf);
                if (!bad) bad |= clSetKernelArg(k, a++, sizeof(obj), &constbuf);
                if (!bad) bad |= clSetKernelArg(k, a++, 4, &check);
                if (!bad) bad |= clSetKernelArg(k, a++, dbl ? 8 : 4, dbl ? (void *)&tol : (void *)&tf);
                if (!bad) bad |= clSetKernelArg(k, a++, sizeof(obj), &changed);
                size_t global = (size_t)n;
                if (bad || clEnqueueNDRangeKernel(queue, k, 1, NULL, &global, NULL, 0, NULL, NULL)) { status = MG_E_DEVICE; goto out; }
            } else {
                for (int64_t i = 0; i < n; i++) {
                    int pc = start[s];
                    for (int j = 0; j < nstate; pc += len[j], j++) {
                        double old = load1(v[j], i);
                        double r = len[j] ? eval(v, ops + pc, args + pc, len[j], consts, offs, dims, i, mode, !dbl) : old;
                        if (dbl) ((double *)next[j].host)[i] = r;
                        else ((float *)next[j].host)[i] = (float)r;
                        if (check && len[j] && !(fabs(r - old) <= tol)) moved = 1;
                    }
                }
            }
            for (int i = 0; i < nstate; i++) { /* swap storage: no copies */
                obj m = v[i]->mem; v[i]->mem = next[i].mem; next[i].mem = m;
                void *h = v[i]->host; v[i]->host = next[i].host; next[i].host = h;
            }
        }
        done++;
        if (state == 1) {
            /* bound the queue so very long runs do not pile up */
            if (!check && done % 64 == 0 && clFinish(queue)) { status = MG_E_DEVICE; break; }
            if (check && clEnqueueReadBuffer(queue, changed, 1, 0, 4, &moved, 0, NULL, NULL)) { status = MG_E_DEVICE; break; }
        }
        if (check && !moved) break;
    }
    if (state == 1 && clFinish(queue)) status = MG_E_DEVICE;
    if (state == 1 && getenv("MIRAI_GPU_VERBOSE") && *getenv("MIRAI_GPU_VERBOSE") && *getenv("MIRAI_GPU_VERBOSE") != '0')
        fprintf(stderr, "gpu: compiled kernel ran %d steps on %s (%lld items)\n", done, devname, (long long)n);
out:
    for (int i = 0; i < nstate; i++) drop(&next[i]);
    for (int s = 0; s < 32; s++) free(src[s]);
    if (changed) clReleaseMemObject(changed);
    if (dimbuf) clReleaseMemObject(dimbuf);
    if (constbuf) clReleaseMemObject(constbuf);
    return status ? status : done;
}

/* ── reductions in the buffer's own precision. mode: 1 sum, 2 min, 3 max, 4 dot ── */
static const char *RED =
    "__kernel void k(__global const T*x,__global const T*y,__global T*r,long n,long g,int m){\n"
    "long i=get_global_id(0);T a=(m==2||m==3)?x[i]:(T)0,c=0;\n"
    "for(long j=i;j<n;j+=g){T v=x[j];\n"
    " if(m==2)a=fmin(a,v);else if(m==3)a=fmax(a,v);else{if(m==4)v*=y[j];T u=v-c,t=a+u;c=(t-a)-u;a=t;}}\n"
    "r[i]=a;}\n";

API int32_t mi_MgpuBufReduce(int64_t h, int64_t h2, int32_t mode, double *out) {
    buffer *x = get(h), *y = mode == 4 ? get(h2) : x;
    if (!x || !y) return MG_E_HANDLE;
    if (!out || mode < 1 || mode > 4 || x->n != y->n || x->es != y->es) return MG_E_ARGS;
    int64_t n = x->n, g = n < 4096 ? n : 4096;
    void *part = NULL;
    if (state == 1) {
        str s = {0};
        add(&s, "%s#define T %s\n%s", x->es == 8 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "",
            x->es == 8 ? "double" : "float", RED);
        obj k = s.bad ? NULL : compile(s.p), r = NULL;
        free(s.p);
        int err = 0, m = mode;
        size_t global = (size_t)g;
        part = malloc((size_t)g * x->es);
        if (k) r = clCreateBuffer(ctx, 1, (size_t)g * x->es, NULL, &err);
        int bad = !k || !r || err || !part || clSetKernelArg(k, 0, sizeof(obj), &x->mem) ||
                  clSetKernelArg(k, 1, sizeof(obj), &y->mem) || clSetKernelArg(k, 2, sizeof(obj), &r) ||
                  clSetKernelArg(k, 3, 8, &n) || clSetKernelArg(k, 4, 8, &g) || clSetKernelArg(k, 5, 4, &m) ||
                  clEnqueueNDRangeKernel(queue, k, 1, NULL, &global, NULL, 0, NULL, NULL) ||
                  clEnqueueReadBuffer(queue, r, 1, 0, (size_t)g * x->es, part, 0, NULL, NULL);
        if (r) clReleaseMemObject(r);
        if (bad) { free(part); return MG_E_DEVICE; }
    }
    buffer p = {1, x->es, state == 1 ? g : n, NULL, state == 1 ? part : x->host};
    double a = mode == 2 || mode == 3 ? load1(&p, 0) : 0;
    for (int64_t i = 0; i < p.n; i++) {
        double v = load1(&p, i);
        if (state != 1 && mode == 4) v *= load1(y, i);
        a = mode == 2 ? fmin(a, v) : mode == 3 ? fmax(a, v) : a + v;
    }
    free(part);
    *out = a;
    return 0;
}

/* ── array operations ── */
typedef struct { size_t size; const void *ptr; } karg;

static int launch(int es, const char *body, const karg *a, int na, size_t global) {
    str s = {0};
    add(&s, "%s#define T %s\n%s", es == 8 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "",
        es == 8 ? "double" : "float", body);
    obj k = s.bad ? NULL : compile(s.p);
    free(s.p);
    if (!k) return MG_E_DEVICE;
    for (int i = 0; i < na; i++)
        if (clSetKernelArg(k, i, a[i].size, a[i].ptr)) return MG_E_DEVICE;
    return clEnqueueNDRangeKernel(queue, k, 1, NULL, &global, NULL, 0, NULL, NULL) ? MG_E_DEVICE : 0;
}
#define ARG(x) {sizeof(x), &(x)}
static void store1(buffer *b, int64_t i, double v) {
    if (b->es == 4) ((float *)b->host)[i] = (float)v;
    else ((double *)b->host)[i] = v;
}

static const char *AXIS =
    "__kernel void k(__global const T*x,__global T*r,long len,long inner,int m){\n"
    "long i=get_global_id(0),base=(i/inner)*len*inner+i%inner,at=0;\n"
    "T a=m==1?(T)0:x[base],c=0;\n"
    "for(long j=0;j<len;j++){T v=x[base+j*inner];\n"
    " if(m==1){T u=v-c,t=a+u;c=(t-a)-u;a=t;}\n"
    " else if((m==2||m==5)?v<a:v>a){a=v;at=j;}}\n"
    "r[i]=m>4?(T)at:a;}\n";

/* The array is viewed as [outer][len][inner]; dst holds outer*inner values.
   mode: 1 sum, 2 min, 3 max, 5 argmin, 6 argmax */
API int32_t mi_MgpuAxisReduce(int64_t src, int64_t dst, int64_t len, int64_t inner, int32_t mode) {
    buffer *x = get(src), *r = get(dst);
    if (!x || !r) return MG_E_HANDLE;
    if (x == r || x->es != r->es || len < 1 || inner < 1 || (mode != 1 && mode != 2 && mode != 3 && mode != 5 && mode != 6) ||
        x->n % len || r->n != x->n / len || r->n % inner || (mode > 4 && x->es == 4 && len > (1 << 24)))
        return MG_E_ARGS;
    if (state == 1) {
        karg a[] = {ARG(x->mem), ARG(r->mem), ARG(len), ARG(inner), ARG(mode)};
        int rc = launch(x->es, AXIS, a, 5, (size_t)r->n);
        return rc ? rc : clFinish(queue) ? MG_E_DEVICE : 0;
    }
    for (int64_t i = 0; i < r->n; i++) {
        int64_t base = i / inner * len * inner + i % inner, at = 0;
        double acc = mode == 1 ? 0 : load1(x, base);
        for (int64_t j = 0; j < len; j++) {
            double v = load1(x, base + j * inner);
            if (mode == 1) acc += v;
            else if (mode == 2 || mode == 5 ? v < acc : v > acc) acc = v, at = j;
        }
        store1(r, i, mode > 4 ? (double)at : acc);
    }
    return 0;
}

static const char *SCAN =
    "__kernel void k(__global const T*x,__global T*r,__global T*tot,long len,long inner,long blocks){\n"
    "long i=get_global_id(0),line=i/blocks,b=i%blocks,size=(len+blocks-1)/blocks;\n"
    "long base=(line/inner)*len*inner+line%inner; T a=0;\n"
    "for(long j=b*size;j<len&&j<(b+1)*size;j++){a+=x[base+j*inner];r[base+j*inner]=a;}\n"
    "tot[i]=a;}\n";
static const char *SHIFT =
    "__kernel void k(__global T*r,__global const T*off,long len,long inner,long blocks){\n"
    "long i=get_global_id(0),line=i/blocks,b=i%blocks,size=(len+blocks-1)/blocks;\n"
    "long base=(line/inner)*len*inner+line%inner;\n"
    "for(long j=b*size;j<len&&j<(b+1)*size;j++)r[base+j*inner]+=off[i];}\n";

/* Running sum along the middle axis of [outer][len][inner]. */
API int32_t mi_MgpuCumsum(int64_t src, int64_t dst, int64_t len, int64_t inner) {
    buffer *x = get(src), *r = get(dst);
    if (!x || !r) return MG_E_HANDLE;
    if (x == r || x->es != r->es || x->n != r->n || len < 1 || inner < 1 || x->n % len || (x->n / len) % inner) return MG_E_ARGS;
    int64_t lines = x->n / len;
    if (state != 1) {
        for (int64_t l = 0; l < lines; l++) {
            int64_t base = l / inner * len * inner + l % inner;
            double a = 0;
            for (int64_t j = 0; j < len; j++) a += load1(x, base + j * inner), store1(r, base + j * inner, a);
        }
        return 0;
    }
    /* split long lines into blocks: scan each, then add the totals of earlier blocks */
    int64_t blocks = 4096 / lines > 1 ? 4096 / lines : 1;
    if (blocks > len) blocks = len;
    size_t items = (size_t)(lines * blocks), bytes = items * x->es;
    void *part = malloc(bytes);
    int err = 0, rc = MG_E_MEMORY;
    obj tot = clCreateBuffer(ctx, 1, bytes, NULL, &err);
    if (part && tot && !err) {
        karg a[] = {ARG(x->mem), ARG(r->mem), ARG(tot), ARG(len), ARG(inner), ARG(blocks)};
        rc = launch(x->es, SCAN, a, 6, items);
        if (!rc && clEnqueueReadBuffer(queue, tot, 1, 0, bytes, part, 0, NULL, NULL)) rc = MG_E_DEVICE;
        if (!rc) {
            buffer p = {1, x->es, (int64_t)items, NULL, part};
            for (int64_t l = 0; l < lines; l++) {
                double before = 0;
                for (int64_t b = 0; b < blocks; b++) {
                    double t = load1(&p, l * blocks + b);
                    store1(&p, l * blocks + b, before);
                    before += t;
                }
            }
            if (clEnqueueWriteBuffer(queue, tot, 1, 0, bytes, part, 0, NULL, NULL)) rc = MG_E_DEVICE;
        }
        if (!rc) {
            karg b[] = {ARG(r->mem), ARG(tot), ARG(len), ARG(inner), ARG(blocks)};
            rc = launch(x->es, SHIFT, b, 5, items);
        }
        if (!rc && clFinish(queue)) rc = MG_E_DEVICE;
    }
    if (tot) clReleaseMemObject(tot);
    free(part);
    return rc;
}

static const char *BITONIC =
    "__kernel void k(__global T*x,long j,long b){\n"
    "long i=get_global_id(0),o=i^j; if(o<=i)return;\n"
    "int up=(i&b)==0; T p=x[i],q=x[o];\n"
    "if(up?p>q:p<q){x[i]=q;x[o]=p;}}\n";
static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x > y) - (x < y); }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static const char *PAD =
    "__kernel void k(__global const T*x,__global T*r,long n){long i=get_global_id(0);r[i]=i<n?x[i]:(T)INFINITY;}\n";
static const char *COPY = "__kernel void k(__global const T*x,__global T*r){long i=get_global_id(0);r[i]=x[i];}\n";

/* Ascending sort of the whole buffer, in place. NaNs are not supported. */
API int32_t mi_MgpuSort(int64_t h) {
    buffer *x = get(h);
    if (!x) return MG_E_HANDLE;
    if (state != 1) {
        qsort(x->host, (size_t)x->n, x->es, x->es == 4 ? cmpf : cmpd);
        return 0;
    }
    int64_t n = x->n, m = 1;
    while (m < n) m <<= 1;
    int err = 0;
    obj tmp = clCreateBuffer(ctx, 1, (size_t)m * x->es, NULL, &err);
    if (!tmp || err) return MG_E_MEMORY;
    karg p[] = {ARG(x->mem), ARG(tmp), ARG(n)};
    int rc = launch(x->es, PAD, p, 3, (size_t)m);
    for (int64_t b = 2; b <= m && !rc; b <<= 1)
        for (int64_t j = b >> 1; j > 0 && !rc; j >>= 1) {
            karg a[] = {ARG(tmp), ARG(j), ARG(b)};
            rc = launch(x->es, BITONIC, a, 3, (size_t)m);
        }
    if (!rc) {
        karg c[] = {ARG(tmp), ARG(x->mem)};
        rc = launch(x->es, COPY, c, 2, (size_t)n);
    }
    if (!rc && clFinish(queue)) rc = MG_E_DEVICE;
    clReleaseMemObject(tmp);
    return rc;
}

static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static const char *RAND =
    "__kernel void k(__global T*r,ulong seed){long i=get_global_id(0);\n"
    "ulong z=mix64(seed)+(ulong)(i+1)*0x9E3779B97F4A7C15UL;\n"
    "r[i]=sizeof(T)==4?(T)(mix64(z)>>40)*(T)0x1p-24f:(T)(mix64(z)>>11)*(T)0x1p-53f;}\n";

/* Uniform values in [0,1). The same seed gives the same values on any device. */
API int32_t mi_MgpuRandom(int64_t h, uint64_t seed) {
    buffer *x = get(h);
    if (!x) return MG_E_HANDLE;
    if (state == 1) {
        str s = {0};
        add(&s, "ulong mix64(ulong z){z=(z^(z>>30))*0xBF58476D1CE4E5B9UL;z=(z^(z>>27))*0x94D049BB133111EBUL;return z^(z>>31);}\n%s", RAND);
        karg a[] = {ARG(x->mem), ARG(seed)};
        int rc = s.bad ? MG_E_MEMORY : launch(x->es, s.p, a, 2, (size_t)x->n);
        free(s.p);
        return rc ? rc : clFinish(queue) ? MG_E_DEVICE : 0;
    }
    for (int64_t i = 0; i < x->n; i++) {
        uint64_t v = mix(mix(seed) + (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL);
        store1(x, i, x->es == 4 ? (double)(v >> 40) * 0x1p-24 : (double)(v >> 11) * 0x1p-53);
    }
    return 0;
}

static const char *TAKE =
    "__kernel void k(__global const T*d,__global const T*ix,__global T*r,long n){\n"
    "long i=get_global_id(0); T v=ix[i];\n"
    "long j=v>0?(v<(T)(n-1)?(long)v:n-1):0; r[i]=d[j];}\n";

/* dst[i] = data[index[i]], index truncated and clamped to the table. */
API int32_t mi_MgpuTake(int64_t data, int64_t index, int64_t dst) {
    buffer *d = get(data), *ix = get(index), *r = get(dst);
    if (!d || !ix || !r) return MG_E_HANDLE;
    if (r == d || r == ix || d->es != ix->es || d->es != r->es || ix->n != r->n) return MG_E_ARGS;
    if (state == 1) {
        int64_t n = d->n;
        karg a[] = {ARG(d->mem), ARG(ix->mem), ARG(r->mem), ARG(n)};
        int rc = launch(d->es, TAKE, a, 4, (size_t)r->n);
        return rc ? rc : clFinish(queue) ? MG_E_DEVICE : 0;
    }
    for (int64_t i = 0; i < r->n; i++) {
        double v = load1(ix, i);
        store1(r, i, load1(d, v > 0 ? (v < (double)(d->n - 1) ? (int64_t)v : d->n - 1) : 0));
    }
    return 0;
}

static const char *HIST =
    "__kernel void k(__global const T*x,__global int*c,T lo,T hi,int bins){\n"
    "T v=x[get_global_id(0)]; if(!(v>=lo&&v<=hi))return;\n"
    "int b=(int)((v-lo)*((T)bins/(hi-lo))); atomic_inc(&c[b<bins?b:bins-1]);}\n";

/* counts[bins] over [lo,hi]; values outside (and NaNs) are ignored. */
API int32_t mi_MgpuHistogram(int64_t h, int32_t bins, double lo, double hi, int32_t *counts) {
    buffer *x = get(h);
    if (!x) return MG_E_HANDLE;
    if (!counts || bins < 1 || bins > (1 << 24) || !(hi > lo) || x->n > 2147483647) return MG_E_ARGS;
    memset(counts, 0, (size_t)bins * 4);
    float flo = (float)lo, fhi = (float)hi;
    if (state != 1) {
        for (int64_t i = 0; i < x->n; i++) {
            double v = load1(x, i);
            double a = x->es == 4 ? flo : lo, z = x->es == 4 ? fhi : hi;
            if (!(v >= a && v <= z)) continue;
            int b = x->es == 4 ? (int)(((float)v - flo) * ((float)bins / (fhi - flo))) : (int)((v - lo) * (bins / (hi - lo)));
            counts[b < bins ? b : bins - 1]++;
        }
        return 0;
    }
    int err = 0;
    obj c = clCreateBuffer(ctx, 1, (size_t)bins * 4, NULL, &err);
    if (!c || err) return MG_E_MEMORY;
    int rc = clEnqueueWriteBuffer(queue, c, 1, 0, (size_t)bins * 4, counts, 0, NULL, NULL) ? MG_E_DEVICE : 0;
    karg a[] = {ARG(x->mem), ARG(c), {x->es, x->es == 4 ? (void *)&flo : (void *)&lo},
                {x->es, x->es == 4 ? (void *)&fhi : (void *)&hi}, ARG(bins)};
    if (!rc) rc = launch(x->es, HIST, a, 5, (size_t)x->n);
    if (!rc && clEnqueueReadBuffer(queue, c, 1, 0, (size_t)bins * 4, counts, 0, NULL, NULL)) rc = MG_E_DEVICE;
    clReleaseMemObject(c);
    return rc;
}

/* The 0.2 to 0.4 entry point: 4 axes and 5 ints per neighbour. */
API int32_t mi_MgpuIterate(const int64_t *states, int32_t nstate, const int64_t *aux, int32_t naux,
                           const int32_t *ops, const int32_t *args, const int32_t *lens, int32_t nstages,
                           const double *consts, int32_t nconsts, const int32_t *offs, int32_t noffs,
                           const int64_t *dims, int32_t mode, int32_t steps, double tol, int32_t every) {
    if (!dims || !ops || !args || !lens || noffs < 0 || (noffs && !offs) || nstate < 1 || nstate > MAXVARS ||
        nstages < 1 || nstages > 32)
        return MG_E_ARGS;
    int64_t d[ND] = {1, 1, 1, 1, dims[0], dims[1], dims[2], dims[3]};
    int32_t *o = calloc(noffs ? noffs : 1, (ND + 1) * 4), *a = NULL;
    int total = 0;
    for (int i = 0; i < nstages * nstate; i++) {
        if (lens[i] < 0 || lens[i] > MAXOPS - total) { free(o); return MG_E_PROGRAM; }
        total += lens[i];
    }
    a = malloc((total ? total : 1) * 4);
    if (!o || !a) { free(o); free(a); return MG_E_MEMORY; }
    for (int i = 0; i < noffs; i++) {
        o[i * (ND + 1)] = offs[i * 5];
        memcpy(o + i * (ND + 1) + 1 + ND - 4, offs + i * 5 + 1, 16);
    }
    for (int i = 0; i < total; i++) a[i] = ops[i] == 23 ? (args[i] >= 0 && args[i] < 4 ? args[i] + ND - 4 : -1) : args[i];
    int32_t rc = mi_MgpuIterateND(states, nstate, aux, naux, ops, a, lens, nstages, consts, nconsts, o, noffs, d, mode, steps, tol, every);
    free(o);
    free(a);
    return rc;
}

/* ── N-D matrices ── */
static const char *GEMM =
    "#define B 16\n"
    "__kernel __attribute__((reqd_work_group_size(B,B,1)))\n"
    "void k(__global const T*a,__global const T*b,__global T*c,long n,long m,long p,__local T*ta,__local T*tb){\n"
    "long row=get_global_id(0),col=get_global_id(1),q=get_global_id(2);\n"
    "int li=get_local_id(0),lj=get_local_id(1); T acc=0;\n"
    "for(long t=0;t<m;t+=B){\n"
    " ta[li*B+lj]=(row<n&&t+lj<m)?a[(q*n+row)*m+t+lj]:(T)0;\n"
    " tb[lj*B+li]=(col<p&&t+li<m)?b[(q*m+t+li)*p+col]:(T)0;\n"
    " barrier(CLK_LOCAL_MEM_FENCE);\n"
    " for(int k=0;k<B/4;k++)acc+=dot(vload4(k,ta+li*B),vload4(k,tb+lj*B));\n"
    " barrier(CLK_LOCAL_MEM_FENCE);}\n"
    "if(row<n&&col<p)c[(q*n+row)*p+col]=acc;}\n";

/* c[q] = a[q] @ b[q] for q in [0,batch); a is [batch][n][m], b is [batch][m][p]. */
API int32_t mi_MgpuMatMul(int64_t ha, int64_t hb, int64_t hc, int64_t batch, int64_t n, int64_t m, int64_t p) {
    buffer *a = get(ha), *b = get(hb), *c = get(hc);
    if (!a || !b || !c) return MG_E_HANDLE;
    if (c == a || c == b || a->es != b->es || a->es != c->es || batch < 1 || n < 1 || m < 1 || p < 1 ||
        a->n != batch * n * m || b->n != batch * m * p || c->n != batch * n * p)
        return MG_E_ARGS;
    if (state != 1) {
        double *row = malloc((size_t)p * 8);
        if (!row) return MG_E_MEMORY;
        for (int64_t q = 0; q < batch; q++)
            for (int64_t i = 0; i < n; i++) {
                memset(row, 0, (size_t)p * 8);
                for (int64_t k = 0; k < m; k++) {
                    double v = load1(a, (q * n + i) * m + k);
                    for (int64_t j = 0; j < p; j++) row[j] += v * load1(b, (q * m + k) * p + j);
                }
                for (int64_t j = 0; j < p; j++) store1(c, (q * n + i) * p + j, row[j]);
            }
        free(row);
        return 0;
    }
    size_t wg = 0;
    clGetDeviceInfo(device, 0x1004, sizeof wg, &wg, NULL);
    str s = {0};
    add(&s, "%s#define T %s\n%s", a->es == 8 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "",
        a->es == 8 ? "double" : "float", GEMM);
    obj k = s.bad || wg < 256 ? NULL : compile(s.p);
    free(s.p);
    if (!k) return MG_E_DEVICE;
    size_t global[3] = {(size_t)(n + 15) / 16 * 16, (size_t)(p + 15) / 16 * 16, (size_t)batch}, local[3] = {16, 16, 1};
    if (clSetKernelArg(k, 0, sizeof(obj), &a->mem) || clSetKernelArg(k, 1, sizeof(obj), &b->mem) ||
        clSetKernelArg(k, 2, sizeof(obj), &c->mem) || clSetKernelArg(k, 3, 8, &n) || clSetKernelArg(k, 4, 8, &m) ||
        clSetKernelArg(k, 5, 8, &p) || clSetKernelArg(k, 6, 256 * a->es, NULL) || clSetKernelArg(k, 7, 256 * a->es, NULL) ||
        clEnqueueNDRangeKernel(queue, k, 3, NULL, global, local, 0, NULL, NULL) || clFinish(queue))
        return MG_E_DEVICE;
    return 0;
}

static const char *PERM =
    "__kernel void k(__global const T*x,__global T*r,__constant long*d,__constant long*step,int nd){\n"
    "long i=get_global_id(0),rest=i,at=0;\n"
    "for(int a=nd-1;a>=0;a--){at+=(rest%d[a])*step[a];rest/=d[a];}\n"
    "r[i]=x[at];}\n";

/* Like numpy.transpose(src, perm); shape is the source shape. */
API int32_t mi_MgpuPermute(int64_t src, int64_t dst, int32_t nd, const int64_t *shape, const int32_t *perm) {
    buffer *x = get(src), *r = get(dst);
    if (!x || !r) return MG_E_HANDLE;
    if (x == r || x->es != r->es || x->n != r->n || nd < 1 || nd > ND || !shape || !perm) return MG_E_ARGS;
    int64_t stride[ND], out[ND], step[ND], n = 1;
    int seen = 0;
    for (int a = nd - 1; a >= 0; a--) {
        if (shape[a] < 1 || shape[a] > x->n / n) return MG_E_ARGS;
        stride[a] = n, n *= shape[a];
    }
    for (int a = 0; a < nd; a++) {
        if (perm[a] < 0 || perm[a] >= nd || seen & (1 << perm[a])) return MG_E_ARGS;
        seen |= 1 << perm[a];
        out[a] = shape[perm[a]], step[a] = stride[perm[a]];
    }
    if (n != x->n) return MG_E_ARGS;
    if (state != 1) {
        for (int64_t i = 0; i < n; i++) {
            int64_t rest = i, at = 0;
            for (int a = nd - 1; a >= 0; a--) at += rest % out[a] * step[a], rest /= out[a];
            memcpy((char *)r->host + i * x->es, (char *)x->host + at * x->es, x->es);
        }
        return 0;
    }
    int e1 = 0, e2 = 0, rc = MG_E_DEVICE;
    obj d = clCreateBuffer(ctx, 4, nd * 8, NULL, &e1), t = clCreateBuffer(ctx, 4, nd * 8, NULL, &e2);
    if (d && t && !e1 && !e2 && !clEnqueueWriteBuffer(queue, d, 1, 0, nd * 8, out, 0, NULL, NULL) &&
        !clEnqueueWriteBuffer(queue, t, 1, 0, nd * 8, step, 0, NULL, NULL)) {
        karg a[] = {ARG(x->mem), ARG(r->mem), ARG(d), ARG(t), ARG(nd)};
        rc = launch(x->es, PERM, a, 5, (size_t)n);
        if (!rc && clFinish(queue)) rc = MG_E_DEVICE;
    }
    if (d) clReleaseMemObject(d);
    if (t) clReleaseMemObject(t);
    return rc;
}

/* radix-2 Stockham: needs no bit reversal, so each pass goes from one pair of buffers to the other */
static const char *FFT =
    "__kernel void k(__global const T*xr,__global const T*xi,__global T*yr,__global T*yi,long n,long p,int sign){\n"
    "long g=get_global_id(0),mid=n/2,base=g/mid*n,i=g%mid,q=i&(p-1),j=base+2*i-q;\n"
    "T ang=(T)sign*(T)3.14159265358979323846*(T)q/(T)p,c=cos(ang),s=sin(ang);\n"
    "T ar=xr[base+i],ai=xi[base+i],br=xr[base+i+mid],bi=xi[base+i+mid];\n"
    "T tr=br*c-bi*s,ti=br*s+bi*c;\n"
    "yr[j]=ar+tr;yi[j]=ai+ti;yr[j+p]=ar-tr;yi[j+p]=ai-ti;}\n";

/* In-place FFT of every consecutive run of n values (n a power of two). The
   inverse is not scaled: divide by n. */
API int32_t mi_MgpuFFT(int64_t hre, int64_t him, int64_t n, int32_t inverse) {
    buffer *re = get(hre), *im = get(him);
    if (!re || !im) return MG_E_HANDLE;
    if (re == im || re->es != im->es || re->n != im->n || n < 1 || (n & (n - 1)) || re->n % n) return MG_E_ARGS;
    int sign = inverse ? 1 : -1;
    buffer t[2] = {*re, *im};
    for (int i = 0; i < 2; i++) {
        t[i].mem = NULL, t[i].host = NULL;
        if (!make(&t[i])) { drop(&t[0]); return MG_E_MEMORY; }
    }
    int rc = 0;
    for (int64_t p = 1; p < n && !rc; p <<= 1) {
        if (state == 1) {
            karg a[] = {ARG(re->mem), ARG(im->mem), ARG(t[0].mem), ARG(t[1].mem), ARG(n), ARG(p), ARG(sign)};
            rc = launch(re->es, FFT, a, 7, (size_t)(re->n / 2));
        } else {
            for (int64_t g = 0; g < re->n / 2; g++) {
                int64_t half = n / 2, base = g / half * n, i = g % half, q = i & (p - 1), j = base + 2 * i - q;
                double ang = sign * 3.14159265358979323846 * (double)q / (double)p, c = cos(ang), s = sin(ang);
                double ar = load1(re, base + i), ai = load1(im, base + i), br = load1(re, base + i + half), bi = load1(im, base + i + half);
                double tr = br * c - bi * s, ti = br * s + bi * c;
                store1(&t[0], j, ar + tr), store1(&t[1], j, ai + ti), store1(&t[0], j + p, ar - tr), store1(&t[1], j + p, ai - ti);
            }
        }
        obj m;
        void *h;
        m = re->mem, re->mem = t[0].mem, t[0].mem = m, h = re->host, re->host = t[0].host, t[0].host = h;
        m = im->mem, im->mem = t[1].mem, t[1].mem = m, h = im->host, im->host = t[1].host, t[1].host = h;
    }
    if (state == 1 && !rc && clFinish(queue)) rc = MG_E_DEVICE;
    drop(&t[0]);
    drop(&t[1]);
    return rc;
}

/* ── strided copies: slicing, assignment, joining ── */
static const char *STRIDE =
    "__kernel void k(__global const T*x,__global T*r,__constant long*d,__constant long*step,long off,int nd,int scatter){\n"
    "long i=get_global_id(0),rest=i,at=off;\n"
    "for(int a=nd-1;a>=0;a--){at+=(rest%d[a])*step[a];rest/=d[a];}\n"
    "if(scatter)r[at]=x[i];else r[i]=x[at];}\n";

/* A region of `count[nd]` elements starting at `offset`, `stride[nd]` apart.
   scatter = 0: dst = src[region]. scatter = 1: dst[region] = src. */
API int32_t mi_MgpuStrided(int64_t src, int64_t dst, int32_t nd, const int64_t *count, const int64_t *stride,
                           int64_t offset, int32_t scatter) {
    buffer *x = get(src), *r = get(dst);
    if (!x || !r) return MG_E_HANDLE;
    if (x == r || x->es != r->es || nd < 1 || nd > ND || !count || !stride) return MG_E_ARGS;
    buffer *part = scatter ? x : r, *whole = scatter ? r : x;
    int64_t n = 1, lo = offset, hi = offset;
    for (int a = 0; a < nd; a++) {
        if (count[a] < 1 || count[a] > part->n / n || stride[a] > whole->n || stride[a] < -whole->n) return MG_E_ARGS;
        n *= count[a];
        int64_t span = (count[a] - 1) * stride[a];
        if (span < 0) lo += span;
        else hi += span;
    }
    if (n != part->n || lo < 0 || hi >= whole->n) return MG_E_ARGS;
    if (state != 1) {
        for (int64_t i = 0; i < n; i++) {
            int64_t rest = i, at = offset;
            for (int a = nd - 1; a >= 0; a--) at += rest % count[a] * stride[a], rest /= count[a];
            if (scatter) store1(r, at, load1(x, i));
            else store1(r, i, load1(x, at));
        }
        return 0;
    }
    int e1 = 0, e2 = 0, rc = MG_E_DEVICE;
    obj d = clCreateBuffer(ctx, 4, nd * 8, NULL, &e1), t = clCreateBuffer(ctx, 4, nd * 8, NULL, &e2);
    if (d && t && !e1 && !e2 && !clEnqueueWriteBuffer(queue, d, 1, 0, nd * 8, count, 0, NULL, NULL) &&
        !clEnqueueWriteBuffer(queue, t, 1, 0, nd * 8, stride, 0, NULL, NULL)) {
        karg a[] = {ARG(x->mem), ARG(r->mem), ARG(d), ARG(t), ARG(offset), ARG(nd), ARG(scatter)};
        rc = launch(x->es, STRIDE, a, 7, (size_t)n);
        if (!rc && clFinish(queue)) rc = MG_E_DEVICE;
    }
    if (d) clReleaseMemObject(d);
    if (t) clReleaseMemObject(t);
    return rc;
}

/* ── gather / scatter by index ── */
static const char *GATHER =
    "__kernel void k(__global const T*x,__global T*r,__global const long*ix,int scatter){\n"
    "long i=get_global_id(0); if(scatter)r[ix[i]]=x[i];else r[i]=x[ix[i]];}\n";

/* scatter = 0: dst[i] = src[index[i]] for i < count (= dst size).
   scatter = 1: dst[index[i]] = src[i] (src size = count; indices must be unique). */
API int32_t mi_MgpuGather(int64_t src, int64_t dst, const int64_t *index, int64_t count, int32_t scatter) {
    buffer *x = get(src), *r = get(dst);
    if (!x || !r) return MG_E_HANDLE;
    if (x == r || x->es != r->es || !index || count < 1 || count != (scatter ? x->n : r->n)) return MG_E_ARGS;
    int64_t limit = scatter ? r->n : x->n;
    for (int64_t i = 0; i < count; i++)
        if (index[i] < 0 || index[i] >= limit) return MG_E_ARGS;
    if (state != 1) {
        for (int64_t i = 0; i < count; i++) {
            if (scatter) store1(r, index[i], load1(x, i));
            else store1(r, i, load1(x, index[i]));
        }
        return 0;
    }
    int err = 0, rc = MG_E_DEVICE;
    obj ix = clCreateBuffer(ctx, 4, (size_t)count * 8, NULL, &err);
    if (!ix || err) return MG_E_MEMORY;
    if (!clEnqueueWriteBuffer(queue, ix, 1, 0, (size_t)count * 8, index, 0, NULL, NULL)) {
        karg a[] = {ARG(x->mem), ARG(r->mem), ARG(ix), ARG(scatter)};
        rc = launch(x->es, GATHER, a, 4, (size_t)count);
        if (!rc && clFinish(queue)) rc = MG_E_DEVICE;
    }
    clReleaseMemObject(ix);
    return rc;
}

/* ── linear equations ── */
static const char *PICK =
    "__kernel void k(__global const T*a,__global T*out,long w,long c){long i=get_global_id(0);out[i]=a[(c+i)*w+c];}\n";
static const char *SWAP =
    "__kernel void k(__global T*a,long w,long x,long y){long j=get_global_id(0);T t=a[x*w+j];a[x*w+j]=a[y*w+j];a[y*w+j]=t;}\n";
static const char *DIVIDE =
    "__kernel void k(__global T*a,long w,long c,T p){long j=c+1+get_global_id(0);a[c*w+j]/=p;}\n";
static const char *ELIMINATE =
    "__kernel void k(__global T*a,long w,long c){long r=get_global_id(0),j=c+1+get_global_id(1);\n"
    "if(r!=c)a[r*w+j]-=a[r*w+c]*a[c*w+j];}\n";

/* Gauss-Jordan with partial pivoting on the augmented matrix [n][w], w >= n.
   Afterwards columns n..w hold the solutions. det receives the determinant.
   A pivot no larger than `tiny` means singular (-8). */
API int32_t mi_MgpuSolve(int64_t h, int64_t n, double tiny, double *det) {
    buffer *a = get(h);
    if (!a) return MG_E_HANDLE;
    if (n < 1 || a->n % n || a->n / n < n || !det) return MG_E_ARGS;
    int64_t w = a->n / n;
    double d = 1;
    *det = 0;
    void *col = malloc((size_t)n * a->es);
    obj tmp = NULL;
    int rc = col ? 0 : MG_E_MEMORY, err = 0;
    if (!rc && state == 1) {
        tmp = clCreateBuffer(ctx, 1, (size_t)n * a->es, NULL, &err);
        if (!tmp || err) rc = MG_E_MEMORY;
    }
    for (int64_t c = 0; c < n && !rc; c++) {
        int64_t rows = n - c, best = 0, rest = w - c - 1;
        buffer column = {1, a->es, rows, NULL, col};
        if (state == 1) {
            karg k[] = {ARG(a->mem), ARG(tmp), ARG(w), ARG(c)};
            rc = launch(a->es, PICK, k, 4, (size_t)rows);
            if (!rc && clEnqueueReadBuffer(queue, tmp, 1, 0, (size_t)rows * a->es, col, 0, NULL, NULL)) rc = MG_E_DEVICE;
            if (rc) break;
        } else
            for (int64_t i = 0; i < rows; i++) store1(&column, i, load1(a, (c + i) * w + c));
        for (int64_t i = 1; i < rows; i++)
            if (fabs(load1(&column, i)) > fabs(load1(&column, best))) best = i;
        double p = load1(&column, best);
        if (!(fabs(p) > tiny)) { rc = -8; break; }
        d *= best ? -p : p;
        int64_t other = c + best;
        if (state == 1) {
            if (best) {
                karg k[] = {ARG(a->mem), ARG(w), ARG(c), ARG(other)};
                rc = launch(a->es, SWAP, k, 4, (size_t)w);
            }
            if (rest && !rc) {
                float pf = (float)p;
                karg k[] = {ARG(a->mem), ARG(w), ARG(c), {a->es, a->es == 4 ? (void *)&pf : (void *)&p}};
                rc = launch(a->es, DIVIDE, k, 4, (size_t)rest);
            }
            if (rest && !rc) {
                obj k = NULL;
                str s = {0};
                add(&s, "%s#define T %s\n%s", a->es == 8 ? "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" : "",
                    a->es == 8 ? "double" : "float", ELIMINATE);
                if (!s.bad) k = compile(s.p);
                free(s.p);
                size_t global[2] = {(size_t)n, (size_t)rest};
                if (!k || clSetKernelArg(k, 0, sizeof(obj), &a->mem) || clSetKernelArg(k, 1, 8, &w) ||
                    clSetKernelArg(k, 2, 8, &c) || clEnqueueNDRangeKernel(queue, k, 2, NULL, global, NULL, 0, NULL, NULL))
                    rc = MG_E_DEVICE;
            }
        } else {
            for (int64_t j = 0; j < w; j++) {
                double t = load1(a, c * w + j);
                store1(a, c * w + j, load1(a, other * w + j));
                store1(a, other * w + j, t);
            }
            for (int64_t j = c + 1; j < w; j++) store1(a, c * w + j, load1(a, c * w + j) / p);
            for (int64_t r = 0; r < n; r++) {
                double f = load1(a, r * w + c);
                if (r != c && f != 0)
                    for (int64_t j = c + 1; j < w; j++) store1(a, r * w + j, load1(a, r * w + j) - f * load1(a, c * w + j));
            }
        }
    }
    if (state == 1 && clFinish(queue) && !rc) rc = MG_E_DEVICE;
    if (!rc) *det = d;
    if (tmp) clReleaseMemObject(tmp);
    free(col);
    return rc;
}
