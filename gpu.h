#ifndef GPU_H
#define GPU_H
/* ==================================================================
   GRADIENTE Y JACOBIANO EN GPU (CUDA) - cuda_v3
   Interfaz entre main.c (C, gcc) y gradiente_cuda.cu (CUDA, nvcc).
   Solo se compila en ./pp_gpu (make gpu, con -DUSE_CUDA).
   ================================================================== */
#ifdef __cplusplus
extern "C" {
#endif

#include "sistema.h"

/* Desglose de tiempos de UNA medida ('iters' cálculos), en segundos.
   Las partes de la GPU se miden con cudaEvent; 'pot' y 'total', con
   omp_get_wtime(). total >= suma de las partes: la diferencia es el
   coste de lanzar el kernel y de esperar a que termine cada paso.   */
typedef struct {
    double pot;       /* CPU: tabla de potencias del punto            */
    double h2d_fun;   /* CPU -> GPU: la función (coef, expo e ini)    */
    double h2d_pun;   /* CPU -> GPU: el punto (tabla de potencias)    */
    double kernel;    /* cálculo en la GPU                            */
    double d2h;       /* GPU -> CPU: el gradiente o el Jacobiano      */
    double total;     /* todo lo anterior, de principio a fin         */
} TiemposGPU;

/* Reparto del cálculo en la GPU */
typedef enum {
    GPU_HILO,         /* cuda_hilo: un hilo por derivada              */
    GPU_BLOQUE        /* cuda_bloque: un bloque por derivada          */
} KernelGPU;

/* Imprime la GPU y crea el contexto CUDA. Devuelve 0 si no hay GPU. */
int    gpu_info(void);
/* Reserva la memoria de la GPU (y la del host, pinned si pinned = 1).
   Con traspuesta = 1 prepara también los exponentes traspuestos, que
   usará GPU_BLOQUE. Devuelve el tiempo de reserva en segundos.       */
double gpu_preparar(const Sistema *s, int pinned, int traspuesta);
/* Mediana de 'reps' medidas de 'iters' cálculos con bloques de 'bloque' hilos. */
void   gpu_medir(const Sistema *s, KernelGPU kernel, int bloque,
                 int iters, int reps, TiemposGPU *t);
/* Resultado del último cálculo, ya copiado a la CPU: el gradiente
   (n valores) o el Jacobiano (neq*n valores, J[e*n + i]).          */
const double *gpu_resultado(void);
/* Bloques del grid para 'bloque' hilos por bloque. */
int    gpu_grid(const Sistema *s, KernelGPU kernel, int bloque);
/* Máximo de hilos por bloque que admite la GPU. */
int    gpu_max_bloque(void);
void   gpu_liberar(void);

#ifdef __cplusplus
}
#endif
#endif
