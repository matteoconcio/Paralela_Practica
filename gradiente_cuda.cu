/* ==================================================================
   GRADIENTE Y JACOBIANO EN GPU CON CUDA (apartados 2.1.2 y 2.1.3) - cuda_v3
   Dos kernels con el mismo algoritmo que derivada_parcial()
   (sistema.h) y todo en double, como en la CPU. Los dos calculan el
   Jacobiano de un sistema de K ecuaciones (K = s->neq) y n variables:
   K*n derivadas, una por casilla c = e*n + i (ecuación e, variable i),
   en el mismo orden que s->res. El gradiente es el caso K = 1.
   - cuda_hilo (cuda_v1): un hilo por derivada. El hilo c recorre los
     monomios de la ecuación e.
   - cuda_bloque (cuda_v2): un bloque por derivada. Los hilos del
     bloque c se reparten los monomios de la ecuación e y suman sus
     resultados parciales en memoria compartida (__shared__).

   Memoria:
   - GPU (memoria global, cudaMalloc una sola vez):
       d_coef [M], d_expo [M*n], d_ini [K+1], d_pot [n*(maxe+1)],
       d_g [K*n]
   - CPU, desde donde se copia:
       normal: coef y expo del propio Sistema (malloc) y dos búferes
               malloc para la tabla de potencias y el gradiente.
       -pin:   las mismas zonas en memoria no paginable
               (cudaMallocHost); la función se copia ahí una vez,
               fuera de las medidas.
       -tras:  además, una copia traspuesta de expo para cuda_bloque,
               que se prepara una vez, fuera de las medidas. En la GPU
               ocupa el mismo d_expo: cada cálculo copia la que usa.
   Cada cálculo: potencias (CPU) -> copia de la función (coef, expo e
   ini) y del punto (CPU->GPU) -> kernel -> copia del resultado
   (GPU->CPU).
   ================================================================== */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include "gpu.h"

/* Reloj de pared de OpenMP (libgomp), el mismo que usa main.c. Se
   declara aquí en lugar de incluir omp.h (ver sistema.h).          */
extern "C" double omp_get_wtime(void);

#define CUDA_OK(llamada)                                                  \
    do {                                                                  \
        cudaError_t _e = (llamada);                                       \
        if (_e != cudaSuccess) {                                          \
            fprintf(stderr, "Error CUDA en %s:%d: %s\n",                  \
                    __FILE__, __LINE__, cudaGetErrorString(_e));          \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

/* ---------------------------- memoria --------------------------- */
static double *d_coef, *d_pot, *d_g;          /* GPU */
static int    *d_expo, *d_ini;
static const double *h_coef;                  /* CPU: origen de las copias */
static const int    *h_expo, *h_ini;
static int          *h_expo_t;                /* expo traspuesta (solo con -tras) */
static double *h_pot, *h_g;
static double *p_coef;                        /* copias pinned (solo con -pin) */
static int    *p_expo, *p_ini;
static int     g_pinned;
static size_t  b_coef, b_expo, b_ini, b_pot, b_g;   /* tamaños en bytes */
static int     g_max_bloque = 1024;

#define CALENTAR_S 1.0                         /* calentamiento antes de medir (s) */

/* ----------------------------- kernels ---------------------------
   Un hilo por derivada: el hilo c calcula g[c] = d f_e / dx_i, con
   e = c / n e i = c % n, recorriendo los monomios de la ecuación e
   (t en [ini[e], ini[e+1])). Hilos consecutivos son variables
   consecutivas de la misma ecuación (salvo en el paso de una ecuación
   a la siguiente), así que en el monomio t:
   - expo[t*n + i]: hilos consecutivos, direcciones consecutivas
     (acceso coalescido);
   - expo[t*n + v]: la misma dirección para todo el warp (una lectura
     que se reparte a los 32 hilos);
   - pot: tabla pequeña, solo lectura (const __restrict__).          */
__global__ void k_grad_hilo(int n, int K, int S,
                            const int    *__restrict__ ini,
                            const double *__restrict__ coef,
                            const int    *__restrict__ expo,
                            const double *__restrict__ pot,
                            double       *__restrict__ g)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K * n) return;                     /* hilos de sobra del último bloque */
    const int ec = c / n, i = c - ec * n;       /* ecuación y variable */
    double acum = 0.0;
    for (int t = ini[ec]; t < ini[ec + 1]; t++) {
        const int *e = expo + (size_t)t * n;
        const int ei = e[i];
        if (ei == 0) continue;                  /* no depende de x_i */
        double prod = coef[t] * ei;             /* nuevo coeficiente */
        for (int v = 0; v < n; v++)
            prod *= pot[v * S + e[v] - (v == i)];   /* x_i baja 1 grado */
        acum += prod;
    }
    g[c] = acum;
}

/* Un bloque por derivada: el bloque c calcula g[c] = d f_e / dx_i,
   con e = c / n e i = c % n (el grid tiene K*n bloques).
   1) Reparto cíclico de los monomios de la ecuación e: el hilo h hace
      ini[e]+h, ini[e]+h+B... (B = hilos por bloque). Si la ecuación
      tiene menos de B monomios, los hilos de sobra suman 0.
   2) Cada hilo deja su suma parcial en memoria compartida.
   3) Reducción en árbol: en cada paso se suman por parejas, así que
      hay log2(B) pasos en lugar de B-1 sumas seguidas. La barrera de
      cada paso evita leer una suma que aún no está escrita.
   'parcial' se dimensiona al lanzar el kernel (B doubles): cada bloque
   ocupa solo la memoria compartida que necesita.

   Exponente de x_v en el monomio t (índice global, de 0 a M-1):
   expo[t*pt + v*pv].
   - original   (pt = n, pv = 1): hilos consecutivos leen monomios
     consecutivos, separados n posiciones (acceso no coalescido);
   - traspuesta (pt = 1, pv = M): hilos consecutivos, direcciones
     consecutivas (acceso coalescido).
   Es el mismo kernel en los dos casos: solo cambia el orden de expo. */
__global__ void k_grad_bloque(int n, int S, int pt, int pv,
                              const int    *__restrict__ ini,
                              const double *__restrict__ coef,
                              const int    *__restrict__ expo,
                              const double *__restrict__ pot,
                              double       *__restrict__ g)
{
    extern __shared__ double parcial[];         /* [B] sumas parciales */
    const int c = blockIdx.x;                   /* casilla de este bloque */
    const int ec = c / n, i = c - ec * n;       /* ecuación y variable */
    const int h = threadIdx.x, B = blockDim.x;

    double acum = 0.0;
    for (int t = ini[ec] + h; t < ini[ec + 1]; t += B) {
        const int *e = expo + (size_t)t * pt;
        const int ei = e[(size_t)i * pv];
        if (ei == 0) continue;                  /* no depende de x_i */
        double prod = coef[t] * ei;             /* nuevo coeficiente */
        for (int v = 0; v < n; v++)
            prod *= pot[v * S + e[(size_t)v * pv] - (v == i)];
        acum += prod;
    }
    parcial[h] = acum;
    __syncthreads();

    for (int paso = 1; paso < B; paso *= 2) {
        if (h % (2 * paso) == 0 && h + paso < B)
            parcial[h] += parcial[h + paso];
        __syncthreads();
    }
    if (h == 0) g[c] = parcial[0];
}

/* --------------------------- funciones --------------------------- */
extern "C" int gpu_info(void)
{
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        printf("  No hay ninguna GPU con CUDA disponible.\n\n");
        return 0;
    }
    /* Creación del contexto CUDA: desde CUDA 12 la hace cudaSetDevice;
       en versiones anteriores, la primera llamada que lo necesita
       (cudaFree(0)). Se miden las dos juntas.                        */
    double t0 = omp_get_wtime();
    CUDA_OK(cudaSetDevice(0));
    CUDA_OK(cudaFree(0));
    double tc = omp_get_wtime() - t0;

    cudaDeviceProp pr;
    CUDA_OK(cudaGetDeviceProperties(&pr, 0));
    g_max_bloque = pr.maxThreadsPerBlock;

    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    printf("  GPU: %s, compute capability %d.%d, %d SM, %.0f MiB, "
           "max. %d hilos por bloque\n",
           pr.name, pr.major, pr.minor, pr.multiProcessorCount,
           pr.totalGlobalMem / 1048576.0, pr.maxThreadsPerBlock);
    printf("  CUDA: driver %d.%d, runtime %d.%d. Contexto creado en %.1f ms "
           "(no entra en las medidas)\n",
           drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10, tc * 1e3);
    return 1;
}

extern "C" int gpu_max_bloque(void) { return g_max_bloque; }

extern "C" int gpu_grid(const Sistema *s, KernelGPU kernel, int bloque)
{
    const int nd = s->neq * s->n;               /* derivadas: K*n          */
    if (kernel == GPU_BLOQUE) return nd;        /* un bloque por derivada */
    return (nd + bloque - 1) / bloque;          /* un hilo por derivada   */
}

extern "C" double gpu_preparar(const Sistema *s, int pinned, int traspuesta)
{
    const int n = s->n, M = s->M, S = s->maxe + 1, K = s->neq;
    b_coef = (size_t)M * sizeof(double);
    b_expo = (size_t)M * n * sizeof(int);
    b_ini  = (size_t)(K + 1) * sizeof(int);
    b_pot  = (size_t)n * S * sizeof(double);
    b_g    = (size_t)K * n * sizeof(double);

    size_t libre = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&libre, &total));
    const size_t hace_falta = b_coef + b_expo + b_ini + b_pot + b_g;
    if (hace_falta > libre) {
        fprintf(stderr, "La funcion necesita %.1f MiB en la GPU y solo hay %.1f MiB libres.\n",
                hace_falta / 1048576.0, libre / 1048576.0);
        exit(1);
    }

    double t0 = omp_get_wtime();
    CUDA_OK(cudaMalloc((void **)&d_coef, b_coef));
    CUDA_OK(cudaMalloc((void **)&d_expo, b_expo));
    CUDA_OK(cudaMalloc((void **)&d_ini,  b_ini));
    CUDA_OK(cudaMalloc((void **)&d_pot,  b_pot));
    CUDA_OK(cudaMalloc((void **)&d_g,    b_g));

    g_pinned = pinned;
    if (pinned) {
        CUDA_OK(cudaMallocHost((void **)&p_coef, b_coef));
        CUDA_OK(cudaMallocHost((void **)&p_expo, b_expo));
        CUDA_OK(cudaMallocHost((void **)&p_ini,  b_ini));
        CUDA_OK(cudaMallocHost((void **)&h_pot,  b_pot));
        CUDA_OK(cudaMallocHost((void **)&h_g,    b_g));
        memcpy(p_coef, s->coef, b_coef);        /* una vez, fuera de las medidas */
        memcpy(p_expo, s->expo, b_expo);
        memcpy(p_ini,  s->ini,  b_ini);
        h_coef = p_coef; h_expo = p_expo; h_ini = p_ini;
    } else {
        h_coef = s->coef; h_expo = s->expo;     /* la memoria del Sistema (malloc) */
        h_ini  = s->ini;
        h_pot = (double *)malloc(b_pot);
        h_g   = (double *)malloc(b_g);
        if (!h_pot || !h_g) { fprintf(stderr, "Sin memoria\n"); exit(1); }
    }
    double tr = omp_get_wtime() - t0;

    printf("  Memoria en la GPU: %.2f MiB (funcion %.2f MiB, punto %.1f KiB, %s %.1f KiB). "
           "Host: %s. Reserva: %.2f ms\n",
           hace_falta / 1048576.0, (b_coef + b_expo + b_ini) / 1048576.0, b_pot / 1024.0,
           K > 1 ? "Jacobiano" : "gradiente", b_g / 1024.0,
           pinned ? "pinned (cudaMallocHost)" : "normal (malloc)", tr * 1e3);

    /* expo traspuesta: expo_t[v*M + t] = expo[t*n + v]. La función no
       cambia entre cálculos, así que se traspone una sola vez.       */
    if (traspuesta) {
        if (pinned) CUDA_OK(cudaMallocHost((void **)&h_expo_t, b_expo));
        else        h_expo_t = (int *)malloc(b_expo);
        if (!h_expo_t) { fprintf(stderr, "Sin memoria\n"); exit(1); }
        double t1 = omp_get_wtime();
        for (int t = 0; t < M; t++)
            for (int v = 0; v < n; v++)
                h_expo_t[(size_t)v * M + t] = s->expo[(size_t)t * n + v];
        printf("  Exponentes traspuestos en la CPU: %.2f ms (una vez, no entra en las medidas)\n",
               (omp_get_wtime() - t1) * 1e3);
    }
    return tr;
}

/* Un cálculo completo. Si ev != NULL, marca los cinco instantes. */
static void calcular(const Sistema *s, KernelGPU kernel, int bloque, cudaEvent_t *ev)
{
    const int n = s->n, M = s->M, S = s->maxe + 1, K = s->neq;
    const int tras = kernel == GPU_BLOQUE && h_expo_t != NULL;
    const int grid = gpu_grid(s, kernel, bloque);
    if (ev) CUDA_OK(cudaEventRecord(ev[0]));
    CUDA_OK(cudaMemcpy(d_coef, h_coef, b_coef, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_expo, tras ? h_expo_t : h_expo, b_expo, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ini,  h_ini, b_ini, cudaMemcpyHostToDevice));
    if (ev) CUDA_OK(cudaEventRecord(ev[1]));
    CUDA_OK(cudaMemcpy(d_pot, h_pot, b_pot, cudaMemcpyHostToDevice));
    if (ev) CUDA_OK(cudaEventRecord(ev[2]));
    if (kernel == GPU_BLOQUE)                   /* 3er dato: bytes de __shared__ por bloque */
        k_grad_bloque<<<grid, bloque, bloque * sizeof(double)>>>(
            n, S, tras ? 1 : n, tras ? M : 1, d_ini, d_coef, d_expo, d_pot, d_g);
    else
        k_grad_hilo<<<grid, bloque>>>(n, K, S, d_ini, d_coef, d_expo, d_pot, d_g);
    CUDA_OK(cudaGetLastError());                /* errores de lanzamiento */
    if (ev) CUDA_OK(cudaEventRecord(ev[3]));
    CUDA_OK(cudaMemcpy(h_g, d_g, b_g, cudaMemcpyDeviceToHost));
    if (ev) {
        CUDA_OK(cudaEventRecord(ev[4]));
        CUDA_OK(cudaEventSynchronize(ev[4]));
    }
}

static double ms_entre(cudaEvent_t a, cudaEvent_t b)
{
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    return ms * 1e-3;
}

extern "C" void gpu_medir(const Sistema *s, KernelGPU kernel, int bloque,
                          int iters, int reps, TiemposGPU *res)
{
    TiemposGPU m[64];
    if (reps > 64) reps = 64;
    cudaEvent_t ev[5];
    for (int k = 0; k < 5; k++) CUDA_OK(cudaEventCreate(&ev[k]));

    /* Calentamiento con este kernel y bloque: cálculos completos durante al
       menos CALENTAR_S segundos (mínimo uno), para que la GPU llegue
       a su frecuencia de trabajo antes de medir. Con 0,2 s, en luna el
       primer bloque medido salía hasta un 38 % más lento. */
    const double c0 = omp_get_wtime();
    do {
        potencias_calcular(s, h_pot);
        calcular(s, kernel, bloque, NULL);
        CUDA_OK(cudaDeviceSynchronize());
    } while (omp_get_wtime() - c0 < CALENTAR_S);

    for (int r = 0; r < reps; r++) {
        TiemposGPU a = {0, 0, 0, 0, 0, 0};
        for (int it = 0; it < iters; it++) {
            double w0 = omp_get_wtime();
            potencias_calcular(s, h_pot);       /* en la CPU, como en OpenMP */
            double w1 = omp_get_wtime();
            calcular(s, kernel, bloque, ev);
            double w2 = omp_get_wtime();
            a.pot     += w1 - w0;
            a.h2d_fun += ms_entre(ev[0], ev[1]);
            a.h2d_pun += ms_entre(ev[1], ev[2]);
            a.kernel  += ms_entre(ev[2], ev[3]);
            a.d2h     += ms_entre(ev[3], ev[4]);
            a.total   += w2 - w0;
        }
        m[r] = a;
    }
    for (int k = 0; k < 5; k++) CUDA_OK(cudaEventDestroy(ev[k]));

    /* la medida con el total mediano, con todas sus partes */
    int idx[64];
    for (int r = 0; r < reps; r++) idx[r] = r;
    for (int i = 1; i < reps; i++)              /* ordenar por total */
        for (int j = i; j > 0 && m[idx[j]].total < m[idx[j - 1]].total; j--) {
            int tmp = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = tmp;
        }
    *res = m[idx[reps / 2]];
}

extern "C" const double *gpu_resultado(void) { return h_g; }

extern "C" void gpu_liberar(void)
{
    CUDA_OK(cudaFree(d_coef)); CUDA_OK(cudaFree(d_expo)); CUDA_OK(cudaFree(d_ini));
    CUDA_OK(cudaFree(d_pot));  CUDA_OK(cudaFree(d_g));
    if (g_pinned) {
        CUDA_OK(cudaFreeHost(p_coef)); CUDA_OK(cudaFreeHost(p_expo)); CUDA_OK(cudaFreeHost(p_ini));
        CUDA_OK(cudaFreeHost(h_pot));  CUDA_OK(cudaFreeHost(h_g));
        if (h_expo_t) CUDA_OK(cudaFreeHost(h_expo_t));
    } else {
        free(h_pot); free(h_g); free(h_expo_t);
    }
    d_coef = d_pot = d_g = NULL; d_expo = d_ini = NULL;
    h_pot = h_g = NULL; p_coef = NULL; p_expo = p_ini = NULL; h_expo_t = NULL;
    h_ini = NULL;

    /* Destruye el contexto CUDA. Así compute-sanitizer (--leak-check full)
       puede comprobar al final que no queda memoria de la GPU sin liberar. */
    CUDA_OK(cudaDeviceReset());
}
