#ifndef SISTEMA_H
#define SISTEMA_H

#include <stddef.h>
/* gradiente_cuda.cu (nvcc) incluye esta cabecera solo por la estructura
   Sistema y no usa OpenMP: así no depende de que el compilador de CUDA
   entienda el omp.h de gcc.                                          */
#ifndef __CUDACC__
#include <omp.h>
#endif

/* ==================================================================
   REPRESENTACIÓN DE LA FUNCIÓN
   Un sistema de 'neq' ecuaciones polinómicas en 'n' variables.
   Un polinomio escalar (apartado 2.1.1) es un sistema con neq = 1.

   Todos los monomios se guardan en arrays CONTIGUOS:
     ecuación e  -> monomios t en [ini[e], ini[e+1])
     monomio  t  -> coeficiente coef[t]
                    exponentes  expo[t*n + 0 .. t*n + n-1]
   Exponente 0 = la variable no aparece; un monomio con todos los
   exponentes a 0 es el término independiente.

   v4: la función se puede evaluar en P puntos. Se guardan seguidos:
     punto p -> x[p*n + 0 .. p*n + n-1]       (el punto 0 es el de v3)
   ================================================================== */
typedef struct {
    int     n;      /* número de variables              */
    int     neq;    /* número de ecuaciones             */
    int     M;      /* número total de monomios         */
    int     maxe;   /* exponente máximo presente        */
    int     P;      /* número de puntos de evaluación   */
    int    *ini;    /* [neq+1] inicio de cada ecuación  */
    double *coef;   /* [M]                              */
    int    *expo;   /* [M*n]                            */
    double *x;      /* [P*n] puntos de evaluación       */
    /* Resultado guardado en memoria: cada punto se calcula una sola vez
       y después se lee de aquí (ver resultado_punto() en sistema.c).  */
    double *res;    /* [P*neq*n] gradiente o Jacobiano de cada punto */
    char   *hecho;  /* [P] 1 si el resultado del punto p ya está     */
    long    calculados, reutilizados;   /* cuántas veces de cada     */
} Sistema;

/* ---------------- creación / lectura / impresión ---------------- */
Sistema *sistema_crear(int n, int neq, int M);
Sistema *sistema_leer(const char *fichero);
Sistema *sistema_aleatorio(int n, int neq, int k, double densidad, unsigned semilla);
void     sistema_puntos(Sistema *s, int P);   /* deja P puntos (los nuevos, con rand) */
void     sistema_liberar(Sistema *s);

/* ---------------- resultado guardado en memoria ------------------
   resultado_punto(): devuelve el gradiente (o Jacobiano) del punto p.
   La primera vez lo calcula con el núcleo secuencial y lo guarda en
   s->res; las siguientes lo devuelve sin calcular. resultado_todo():
   lo mismo para todos los puntos. No se guarda en ningún fichero.  */
const double *resultado_punto(Sistema *s, const double *pot, int p);
const double *resultado_todo(Sistema *s, const double *pot);
double       *resultado_memoria(Sistema *s);   /* zona donde se guarda  */

void imprimir_sistema(const Sistema *s);      /* la función de partida   */
void imprimir_derivadas(const Sistema *s);    /* PASO 1 y PASO 2         */

/* ---------------- tabla de potencias (sustituye a pow) ----------
   pot[v*(maxe+1) + e] = x_v ^ e        (pot[v*(maxe+1) + 0] = 1)
   v4: una tabla por punto, seguidas. La del punto p empieza en
   pot + p * potencias_tam(s).                                       */
static inline size_t potencias_tam(const Sistema *s)
{
    return (size_t)s->n * (s->maxe + 1);
}
double *potencias_crear(const Sistema *s);
void    potencias_calcular(const Sistema *s, double *pot);

/* ---------------- NÚCLEO COMÚN (PASO 3) --------------------------
   Derivada parcial respecto a x_i de los monomios [a, b), evaluada
   en el punto. Regla: d/dx_i (c·x_i^e·resto) = c·e·x_i^(e-1)·resto
   La usan TODAS las versiones (secuencial y paralelas).            */
static inline double derivada_parcial(const Sistema *s, const double *pot,
                                      int a, int b, int i)
{
    const int n = s->n, S = s->maxe + 1;
    double acum = 0.0;
    for (int t = a; t < b; t++) {
        const int *e = s->expo + (size_t)t * n;
        if (e[i] == 0) continue;                    /* no depende de x_i */
        double prod = s->coef[t] * e[i];            /* nuevo coeficiente */
        for (int v = 0; v < n; v++)
            prod *= pot[v * S + e[v] - (v == i)];   /* x_i baja 1 grado  */
        acum += prod;
    }
    return acum;
}

/* error relativo: max|ref-v| / max|ref| */
double error_rel_max(const double *ref, const double *v, int len);

/* ---------------- medición de carga por hilo ---------------------
   Un elemento por hilo, 64 bytes (una línea de caché) -> sin false
   sharing. Solo se mide en una pasada aparte (g_medir = 1), nunca
   durante la medición de tiempos.                                 */
#define MAX_HILOS 64
typedef struct { double t; long it; char pad[48]; } CargaHilo;
extern CargaHilo g_carga[MAX_HILOS];
extern int g_medir;
void carga_reset(void);

#define CARGA_INI()  double _tc = g_medir ? omp_get_wtime() : 0.0
#define CARGA_FIN(tid)                                              \
    do { if (g_medir) { int _h = (tid);                             \
         if (_h < MAX_HILOS) { g_carga[_h].t += omp_get_wtime() - _tc; \
                               g_carga[_h].it++; } } } while (0)

/* ---------------- versiones del GRADIENTE (gradiente.c) ----------
   Hay dos tipos de versión (v4):
   - de UN punto: reciben la tabla de potencias y el gradiente de un
     solo punto; main las llama una vez por punto (bucle secuencial).
   - de PUNTOS (omp_puntos, omp_anidado_pv): reciben las P tablas y
     los P gradientes seguidos (g[p*n + i]) y reparten ellas mismas el
     bucle de puntos entre los hilos.                                 */
typedef void (*Version)(const Sistema *s, const double *pot, double *out);

extern int g_p_ext, g_p_int;   /* reparto de hilos del paralelismo anidado */
extern int g_chunk;            /* -ch: bloque de static/dynamic/guided (0 = OpenMP) */

/* de un punto */
void grad_secuencial   (const Sistema *s, const double *pot, double *g);
void grad_omp_basico   (const Sistema *s, const double *pot, double *g);
void grad_omp_collapse (const Sistema *s, const double *pot, double *g);
void grad_omp_sections (const Sistema *s, const double *pot, double *g);
void grad_omp_static   (const Sistema *s, const double *pot, double *g);
void grad_omp_dynamic  (const Sistema *s, const double *pot, double *g);
void grad_omp_guided   (const Sistema *s, const double *pot, double *g);
void grad_omp_anidado  (const Sistema *s, const double *pot, double *g);
/* de puntos (v4) */
void grad_omp_puntos     (const Sistema *s, const double *pot, double *g);
void grad_omp_anidado_pv (const Sistema *s, const double *pot, double *g);

/* ---------------- versiones del JACOBIANO (jacobiano.c) ---------- */
void jac_secuencial    (const Sistema *s, const double *pot, double *J);
void jac_omp_basico    (const Sistema *s, const double *pot, double *J);
void jac_omp_collapse  (const Sistema *s, const double *pot, double *J);
void jac_omp_sections  (const Sistema *s, const double *pot, double *J);
void jac_omp_static    (const Sistema *s, const double *pot, double *J);
void jac_omp_dynamic   (const Sistema *s, const double *pot, double *J);
void jac_omp_guided    (const Sistema *s, const double *pot, double *J);
void jac_omp_anidado   (const Sistema *s, const double *pot, double *J);

#endif