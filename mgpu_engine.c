/* mgpu engine: persistent device buffers and per-expression compiled kernels.
   Written in C because Mirai 0.5.2 can neither keep arrays between exported
   calls nor compile kernels at run time. Talks to OpenCL directly (loaded at
   run time) and interprets on the CPU when there is no device. Not thread-safe. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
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
static int make(buffer *b) { /* storage for b->n elements */
    int err = 0;
    if (state == 1) {
        b->mem = clCreateBuffer(ctx, 1, (size_t)b->n * b->es, NULL, &err);
        return b->mem && !err;
    }
    return (b->host = calloc((size_t)b->n, b->es)) != NULL;
}
static void drop(buffer *b) {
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
        if ((op == 2 && (a < 0 || a >= nconsts)) || (op == 13 && nvars < 2) || (op == 23 && (a < 0 || a > 3)) ||
            (op == 31 && (a < 0 || a >= nvars)) || (op == 22 && (a < 0 || a >= noffs || offs[a * 5] < 0 || offs[a * 5] >= nvars)))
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
    add(&s, "long d0,long d1,long d2,long d3,int check,%s tol,__global int*changed){\n"
            "long i=get_global_id(0);if(i>=d0*d1*d2*d3)return;\n"
            "long c3=i%%d3,c2=(i/d3)%%d2,c1=(i/(d3*d2))%%d1,c0=i/(d3*d2*d1);\n", T);
    int pc = 0, t = 0;
    for (int v = 0; v < nstate; v++) {
        int stack[MAXOPS], sp = 0;
        for (int end = pc + lens[v]; pc < end; pc++) {
            int op = ops[pc], a = args[pc], k = arity(op);
            int x = k > 0 ? stack[sp - k] : 0, y = k > 1 ? stack[sp - k + 1] : 0, z = k > 2 ? stack[sp - 1] : 0;
            if (op == 22) {
                const int32_t *o = offs + a * 5;
                add(&s, "long n%d=sh(c0,%d,d0),m%d=sh(c1,%d,d1),p%d=sh(c2,%d,d2),q%d=sh(c3,%d,d3);\n", t, o[1], t, o[2], t, o[3], t, o[4]);
                add(&s, "%s t%d=(n%d<0||m%d<0||p%d<0||q%d<0)?(%s)0:v%d[((n%d*d1+m%d)*d2+p%d)*d3+q%d];\n", T, t, t, t, t, t, T, o[0], t, t, t, t);
            } else {
                add(&s, "%s t%d=", T, t);
                if (op == 1) add(&s, "v0[i]");
                else if (op == 13) add(&s, "v1[i]");
                else if (op == 31) add(&s, "v%d[i]", a);
                else if (op == 23) add(&s, "(%s)c%d", T, a);
                else if (op == 2) {
                    double c = consts[a];
                    if (isnan(c)) add(&s, "(%s)NAN", T);
                    else if (isinf(c)) add(&s, "(%s)%sINFINITY", T, c < 0 ? "-" : "");
                    else add(&s, "(%s)(%a%s)", T, c, dbl ? "" : "f");
                } else if (k == 1) add(&s, "%s(t%d)", unary(op), x);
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
static cached cache[64];
static int cacheNext;

static obj compile(const char *src) { /* takes a copy; cache is round-robin */
    for (int i = 0; i < 64; i++)
        if (cache[i].src && !strcmp(cache[i].src, src)) return cache[i].kernel;
    int err = 0;
    obj p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err), k = NULL;
    if (!p || err) return NULL;
    if (clBuildProgram(p, 1, &device, "", NULL, NULL) || !(k = clCreateKernel(p, "k", &err)) || err) {
        clReleaseProgram(p);
        return NULL;
    }
    cached *c = &cache[cacheNext++ % 64];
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
    int64_t c[4] = {i / (d[3] * d[2] * d[1]), i / (d[3] * d[2]) % d[1], i / d[3] % d[2], i % d[3]};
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
            const int32_t *o = offs + a * 5;
            int64_t j = 0;
            for (int ax = 0; ax < 4 && j >= 0; ax++) {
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
API int32_t mi_MgpuIterate(const int64_t *states, int32_t nstate, const int64_t *aux, int32_t naux,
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
    for (int d = 0; d < 4; d++) {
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
    obj changed = NULL;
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
                for (int i = 0; i < 4 && !bad; i++) bad |= clSetKernelArg(k, a++, 8, &dims[i]);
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
