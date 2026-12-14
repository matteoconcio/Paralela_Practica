/* ==================================================================
   GRADIENTE EN GPU CON CUDA (apartado 2.1.2) - cuda_v1
   Kernel cuda_hilo: un hilo por derivada. El hilo i calcula
   g[i] = df/dx_i en el punto con el mismo algoritmo que
   derivada_parcial() (sistema.h): recorre los M monomios y usa la
   tabla de potencias. Todo en double, como en la CPU.

   Memoria:
   - GPU (memoria global, cudaMalloc una sola vez):
       d_coef [M], d_expo [M*n], d_pot [n*(maxe+1)], d_g [n]
   - CPU, desde donde se copia:
       normal: coef y expo del propio Sistema (malloc) y dos búferes
               malloc para la tabla de potencias y el gradiente.
       -pin:   las mismas cuatro zonas en memoria no paginable
               (cudaMallocHost); la función se copia ahí una vez,
               fuera de las medidas.
   Cada cálculo: potencias (CPU) -> copia de la función y del punto
   (CPU->GPU) -> kernel -> copia del gradiente (GPU->CPU).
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
static int    *d_expo;
static const double *h_coef;                  /* CPU: origen de las copias */
static const int    *h_expo;
static double *h_pot, *h_g;
static double *p_coef;                        /* copias pinned (solo con -pin) */
static int    *p_expo;
static int     g_pinned;
static size_t  b_coef, b_expo, b_pot, b_g;    /* tamaños en bytes */
static int     g_max_bloque = 1024;

#define CALENTAR_S 0.2                         /* calentamiento antes de medir (s) */

/* ----------------------------- kernel ----------------------------
   Lecturas de memoria de un warp en el monomio t:
   - expo[t*n + i]: hilos consecutivos, direcciones consecutivas
     (acceso coalescido);
   - expo[t*n + v]: la misma dirección para todo el warp (una lectura
     que se reparte a los 32 hilos);
   - pot: tabla pequeña, solo lectura (const __restrict__).          */
__global__ void k_grad_hilo(int n, int M, int S,
                            const double *__restrict__ coef,
                            const int    *__restrict__ expo,
                            const double *__restrict__ pot,
                            double       *__restrict__ g)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;                         /* hilos de sobra del último bloque */
    double acum = 0.0;
    for (int t = 0; t < M; t++) {
        const int *e = expo + (size_t)t * n;
        const int ei = e[i];
        if (ei == 0) continue;                  /* no depende de x_i */
        double prod = coef[t] * ei;             /* nuevo coeficiente */
        for (int v = 0; v < n; v++)
            prod *= pot[v * S + e[v] - (v == i)];   /* x_i baja 1 grado */
        acum += prod;
    }
    g[i] = acum;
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

extern "C" int gpu_grid(const Sistema *s, int bloque)
{
    return (s->n + bloque - 1) / bloque;
}

extern "C" double gpu_preparar(const Sistema *s, int pinned)
{
    const int n = s->n, M = s->M, S = s->maxe + 1;
    b_coef = (size_t)M * sizeof(double);
    b_expo = (size_t)M * n * sizeof(int);
    b_pot  = (size_t)n * S * sizeof(double);
    b_g    = (size_t)n * sizeof(double);

    size_t libre = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&libre, &total));
    const size_t hace_falta = b_coef + b_expo + b_pot + b_g;
    if (hace_falta > libre) {
        fprintf(stderr, "La funcion necesita %.1f MiB en la GPU y solo hay %.1f MiB libres.\n",
                hace_falta / 1048576.0, libre / 1048576.0);
        exit(1);
    }

    double t0 = omp_get_wtime();
    CUDA_OK(cudaMalloc((void **)&d_coef, b_coef));
    CUDA_OK(cudaMalloc((void **)&d_expo, b_expo));
    CUDA_OK(cudaMalloc((void **)&d_pot,  b_pot));
    CUDA_OK(cudaMalloc((void **)&d_g,    b_g));

    g_pinned = pinned;
    if (pinned) {
        CUDA_OK(cudaMallocHost((void **)&p_coef, b_coef));
        CUDA_OK(cudaMallocHost((void **)&p_expo, b_expo));
        CUDA_OK(cudaMallocHost((void **)&h_pot,  b_pot));
        CUDA_OK(cudaMallocHost((void **)&h_g,    b_g));
        memcpy(p_coef, s->coef, b_coef);        /* una vez, fuera de las medidas */
        memcpy(p_expo, s->expo, b_expo);
        h_coef = p_coef; h_expo = p_expo;
    } else {
        h_coef = s->coef; h_expo = s->expo;     /* la memoria del Sistema (malloc) */
        h_pot = (double *)malloc(b_pot);
        h_g   = (double *)malloc(b_g);
        if (!h_pot || !h_g) { fprintf(stderr, "Sin memoria\n"); exit(1); }
    }
    double tr = omp_get_wtime() - t0;

    printf("  Memoria en la GPU: %.2f MiB (funcion %.2f MiB, punto %.1f KiB, gradiente %.1f KiB). "
           "Host: %s. Reserva: %.2f ms\n",
           hace_falta / 1048576.0, (b_coef + b_expo) / 1048576.0, b_pot / 1024.0, b_g / 1024.0,
           pinned ? "pinned (cudaMallocHost)" : "normal (malloc)", tr * 1e3);
    return tr;
}

/* Un cálculo completo. Si ev != NULL, marca los cinco instantes. */
static void calcular(const Sistema *s, int bloque, cudaEvent_t *ev)
{
    const int n = s->n, M = s->M, S = s->maxe + 1;
    if (ev) CUDA_OK(cudaEventRecord(ev[0]));
    CUDA_OK(cudaMemcpy(d_coef, h_coef, b_coef, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_expo, h_expo, b_expo, cudaMemcpyHostToDevice));
    if (ev) CUDA_OK(cudaEventRecord(ev[1]));
    CUDA_OK(cudaMemcpy(d_pot, h_pot, b_pot, cudaMemcpyHostToDevice));
    if (ev) CUDA_OK(cudaEventRecord(ev[2]));
    k_grad_hilo<<<gpu_grid(s, bloque), bloque>>>(n, M, S, d_coef, d_expo, d_pot, d_g);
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

extern "C" void gpu_medir(const Sistema *s, int bloque, int iters, int reps, TiemposGPU *res)
{
    TiemposGPU m[64];
    if (reps > 64) reps = 64;
    cudaEvent_t ev[5];
    for (int k = 0; k < 5; k++) CUDA_OK(cudaEventCreate(&ev[k]));

    /* Calentamiento con este bloque: cálculos completos durante al
       menos CALENTAR_S segundos (mínimo uno), para que la GPU llegue
       a su frecuencia de trabajo antes de medir.                     */
    const double c0 = omp_get_wtime();
    do {
        potencias_calcular(s, h_pot);
        calcular(s, bloque, NULL);
        CUDA_OK(cudaDeviceSynchronize());
    } while (omp_get_wtime() - c0 < CALENTAR_S);

    for (int r = 0; r < reps; r++) {
        TiemposGPU a = {0, 0, 0, 0, 0, 0};
        for (int it = 0; it < iters; it++) {
            double w0 = omp_get_wtime();
            potencias_calcular(s, h_pot);       /* en la CPU, como en OpenMP */
            double w1 = omp_get_wtime();
            calcular(s, bloque, ev);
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
    CUDA_OK(cudaFree(d_coef)); CUDA_OK(cudaFree(d_expo));
    CUDA_OK(cudaFree(d_pot));  CUDA_OK(cudaFree(d_g));
    if (g_pinned) {
        CUDA_OK(cudaFreeHost(p_coef)); CUDA_OK(cudaFreeHost(p_expo));
        CUDA_OK(cudaFreeHost(h_pot));  CUDA_OK(cudaFreeHost(h_g));
    } else {
        free(h_pot); free(h_g);
    }
    d_coef = d_pot = d_g = NULL; d_expo = NULL;
    h_pot = h_g = NULL; p_coef = NULL; p_expo = NULL;
}
