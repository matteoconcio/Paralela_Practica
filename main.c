/* ==================================================================
   PRÁCTICA FINAL PP - Parte OpenMP
   Cálculo paralelo del gradiente y del Jacobiano.

   Uso:
     ./pp grad -f fichero.txt            gradiente de un polinomio leído
     ./pp grad -r N M                    polinomio aleatorio N vars, M monomios
     ./pp grad -r N M -P 120             el mismo, evaluado en 120 puntos (v4)
     ./pp jac  -f fichero.txt            Jacobiano de un sistema leído
     ./pp jac  -r N NEQ K                sistema aleatorio: NEQ ecuaciones de K monomios
   Opciones:
     -p 1,2,4,6,8,12  lista de hilos             (por defecto 1,2,4,6,8,12)
     -P 1         número de puntos donde se evalúa el gradiente (v4). El
                  primero es el de siempre; los que falten se generan con
                  la semilla. Con -f, sin -P, se usan los puntos del fichero
     -V lista     versiones a ejecutar, separadas por comas (por defecto todas):
                  omp_basico,omp_collapse,omp_sections,omp_static,
                  omp_dynamic,omp_guided,omp_anidado,
                  omp_puntos,omp_anidado_pv (estas dos, solo con P > 1
                  o si se piden en -V)
                  (la secuencial se ejecuta siempre: es la referencia)
     -ch 0        tamaño de bloque (chunk) de omp_static, omp_dynamic y
                  omp_guided (0 = el de OpenMP por defecto)
     -R 5         repeticiones por medida (mediana)
     -it 0        llamadas por medida (0 = automático, ~0.3 s secuencial)
     -d 0.5       densidad de exponentes no nulos (aleatorio)
     -s 1         semilla (aleatorio)
     -csv f.csv   añade los resultados a un CSV
     -ent         (con -r) punto de coordenadas enteras (1 o -1): el
                  resultado es entero y exacto en double, así que todas
                  las versiones deben dar EXACTAMENTE lo mismo que la
                  secuencial (tolerancia 0 en lugar de 1e-9)
   El resultado (gradiente o Jacobiano) se guarda en memoria: cada punto
   se calcula una vez y después se lee de memoria (ver sistema.c).
     -v           muestra la carga detallada por hilo
   Solo en ./pp_gpu (make gpu), gradiente o Jacobiano en la GPU con CUDA:
     -b 32,64,128,256,512,1024  tamaños de bloque (hilos por bloque)
     -pin         copias CPU<->GPU desde memoria no paginable (pinned)
     -csvgpu f.csv  añade el desglose de tiempos de la GPU a un CSV
     -tras        cuda_bloque usa los exponentes traspuestos (acceso
                  coalescido); en los resultados sale como cuda_bloque_t
     -V cuda_hilo,cuda_bloque   solo la GPU (sin las versiones OpenMP):
                  un hilo por derivada / un bloque por derivada
   ================================================================== */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sistema.h"

/* Nivel de optimización con el que se compiló (Makefile: make OPT=-O3) */
#ifndef OPT_NIVEL
#define OPT_NIVEL "?"
#endif
#ifdef USE_CUDA
#include "gpu.h"
#endif

#define TOL 1e-9

/* ---------------- verificación automática --------------------------
   Cada versión (OpenMP y GPU) se compara con el resultado secuencial
   guardado en memoria. Con -ent la tolerancia es 0: deben coincidir
   exactamente. Al final se imprime un resumen y, si alguna falla, el
   programa termina con código 1 (útil en scripts y en make).       */
static double g_tol = TOL;
static int    g_comparadas = 0, g_fallos = 0;
static double g_err_max = 0.0;

static int verificar(double err)
{
    int ok = g_tol > 0.0 ? err < g_tol : err == 0.0;
    g_comparadas++;
    if (!ok) g_fallos++;
    if (err > g_err_max) g_err_max = err;
    return ok;
}
#define PRESUPUESTO 2.0   /* segundos máximos por medida (versiones muy lentas) */

/* puntos = 0: versión de UN punto (main la llama una vez por punto)
   puntos = 1: versión de PUNTOS (recibe los P puntos de una vez)    */
typedef struct { const char *nombre; Version f; int puntos; } Entrada;

static const Entrada SEQ_GRAD = {"secuencial", grad_secuencial, 0};
static const Entrada SEQ_JAC  = {"secuencial", jac_secuencial,  0};

static const Entrada VERS_GRAD[] = {
    {"omp_basico",   grad_omp_basico,   0},
    {"omp_collapse", grad_omp_collapse, 0},
    {"omp_sections", grad_omp_sections, 0},
    {"omp_static",   grad_omp_static,   0},
    {"omp_dynamic",  grad_omp_dynamic,  0},
    {"omp_guided",   grad_omp_guided,   0},
    {"omp_puntos",   grad_omp_puntos,   1},     /* v4 */
};
static const Entrada VERS_JAC[] = {
    {"omp_basico",   jac_omp_basico,   0},
    {"omp_collapse", jac_omp_collapse, 0},
    {"omp_sections", jac_omp_sections, 0},
    {"omp_static",   jac_omp_static,   0},
    {"omp_dynamic",  jac_omp_dynamic,  0},
    {"omp_guided",   jac_omp_guided,   0},
};
/* Estudio de paralelismo anidado: externo x interno */
typedef struct { Entrada e; const char *ext, *in; } Anidado;
static const Anidado ANI_GRAD[] = {
    {{"omp_anidado",    grad_omp_anidado,    0}, "variables", "monomios"},
    {{"omp_anidado_pv", grad_omp_anidado_pv, 1}, "puntos",    "variables"},   /* v4 */
};
static const Anidado ANI_JAC[] = {
    {{"omp_anidado",    jac_omp_anidado,     0}, "ecuaciones", "variables"},
};
#define LEN(v) ((int)(sizeof(v) / sizeof((v)[0])))

typedef struct {
    int jac;                 /* 0 = gradiente, 1 = Jacobiano */
    const char *fichero;
    int n, m, k;             /* grad: n,m   jac: n,neq(m),k  */
    double densidad;
    unsigned semilla;
    int hilos[32], nh;
    int P, P_dado;           /* -P: puntos de evaluación (v4)  */
    int reps, iters, verbose;
    const char *csv;
    const char *sel;         /* -V: versiones elegidas (NULL = todas) */
    int bloques[16], nb;     /* -b: tamaños de bloque de la GPU (pp_gpu) */
    int ent;                 /* -ent: punto entero, verificación exacta */
    int pin;                 /* -pin: memoria del host no paginable      */
    int tras;                /* -tras: exponentes traspuestos (cuda_bloque) */
    const char *csvgpu;      /* -csvgpu: CSV del desglose de la GPU      */
} Config;

/* ---------------------------------------------------------------- */
static void uso(void)
{
    fprintf(stderr,
        "Uso: ./pp grad (-f fichero | -r N M)      [opciones]\n"
        "     ./pp jac  (-f fichero | -r N NEQ K)  [opciones]\n"
        "Opciones: -p 1,2,4,6,8,12  -P 1  -V omp_basico,...  -ch 0  -R 5  -it 0  -d 0.5  -s 1\n"
        "          -csv res.csv  -v  -ent\n"
#ifdef USE_CUDA
        "GPU:      -b 32,64,128,256,512,1024  -pin  -tras  -csvgpu gpu.csv\n"
        "          (-V cuda_hilo,cuda_bloque: solo la GPU)\n"
#endif
        );
    exit(1);
}

static Config leer_args(int argc, char **argv)
{
    Config c = {0};
    c.densidad = 0.5; c.semilla = 1; c.reps = 5; c.iters = 0; c.P = 1;
    int def[] = {1, 2, 4, 6, 8, 12}; c.nh = 6; memcpy(c.hilos, def, sizeof def);
    int defb[] = {32, 64, 128, 256, 512, 1024}; c.nb = 6; memcpy(c.bloques, defb, sizeof defb);

    if (argc < 3) uso();
    if      (!strcmp(argv[1], "grad")) c.jac = 0;
    else if (!strcmp(argv[1], "jac"))  c.jac = 1;
    else uso();

    for (int a = 2; a < argc; a++) {
        if (!strcmp(argv[a], "-f") && a + 1 < argc) c.fichero = argv[++a];
        else if (!strcmp(argv[a], "-r")) {
            int nec = c.jac ? 3 : 2;
            if (a + nec >= argc) uso();
            c.n = atoi(argv[++a]); c.m = atoi(argv[++a]);
            if (c.jac) c.k = atoi(argv[++a]);
        }
        else if (!strcmp(argv[a], "-p") && a + 1 < argc) {
            c.nh = 0;
            for (char *t = strtok(argv[++a], ","); t && c.nh < 32; t = strtok(NULL, ","))
                c.hilos[c.nh++] = atoi(t);
        }
        else if (!strcmp(argv[a], "-R")   && a + 1 < argc) c.reps     = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-it")  && a + 1 < argc) c.iters    = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-d")   && a + 1 < argc) c.densidad = atof(argv[++a]);
        else if (!strcmp(argv[a], "-s")   && a + 1 < argc) c.semilla  = (unsigned)atoi(argv[++a]);
        else if (!strcmp(argv[a], "-csv") && a + 1 < argc) c.csv      = argv[++a];
        else if (!strcmp(argv[a], "-V")   && a + 1 < argc) c.sel      = argv[++a];
        else if (!strcmp(argv[a], "-ch")  && a + 1 < argc) g_chunk    = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-P")   && a + 1 < argc) { c.P = atoi(argv[++a]); c.P_dado = 1; }
        else if (!strcmp(argv[a], "-v")) c.verbose = 1;
        else if (!strcmp(argv[a], "-ent")) c.ent = 1;
#ifdef USE_CUDA
        else if (!strcmp(argv[a], "-b") && a + 1 < argc) {
            c.nb = 0;
            for (char *t = strtok(argv[++a], ","); t && c.nb < 16; t = strtok(NULL, ","))
                c.bloques[c.nb++] = atoi(t);
        }
        else if (!strcmp(argv[a], "-pin")) c.pin = 1;
        else if (!strcmp(argv[a], "-tras")) c.tras = 1;
        else if (!strcmp(argv[a], "-csvgpu") && a + 1 < argc) c.csvgpu = argv[++a];
#endif
        else uso();
    }
    if (!c.fichero && c.n <= 0) uso();
    if (c.ent && c.fichero) {
        fprintf(stderr, "-ent solo con -r (con -f se usa el punto del fichero).\n"); exit(1);
    }
    if (c.P < 1) { fprintf(stderr, "-P debe ser >= 1\n"); uso(); }
    if (c.jac && c.P > 1) {
        fprintf(stderr, "El modo jac evalua un solo punto (-P 1).\n"); exit(1);
    }
    if (c.sel && strcmp(c.sel, "all")) {               /* nombres válidos en -V */
        static const char *ok[] = {"omp_basico", "omp_collapse", "omp_sections", "omp_static",
                                   "omp_dynamic", "omp_guided", "omp_anidado",
                                   "omp_puntos", "omp_anidado_pv",
#ifdef USE_CUDA
                                   "cuda_hilo", "cuda_bloque",
#endif
                                   };
        char copia[256];
        snprintf(copia, sizeof copia, "%s", c.sel);
        for (char *t = strtok(copia, ","); t; t = strtok(NULL, ",")) {
            int valido = 0;
            for (int k = 0; k < LEN(ok); k++) if (!strcmp(t, ok[k])) valido = 1;
            if (!valido) { fprintf(stderr, "Version desconocida en -V: %s\n", t); uso(); }
        }
    }
    if (c.reps < 1) c.reps = 1;
    return c;
}

/* ¿Está 'nombre' en la lista de -V? (sin -V se ejecutan todas) */
static int seleccionada(const Config *c, const char *nombre)
{
    if (!c->sel || !strcmp(c->sel, "all")) return 1;
    size_t n = strlen(nombre);
    for (const char *p = c->sel; (p = strstr(p, nombre)) != NULL; p += n) {
        int ini_ok = (p == c->sel) || p[-1] == ',';
        int fin_ok = p[n] == '\0' || p[n] == ',';
        if (ini_ok && fin_ok) return 1;
    }
    return 0;
}

/* ¿Se ejecuta esta versión? Las de PUNTOS solo tienen sentido con
   P > 1 (con un punto trabajaría un solo hilo externo): con P = 1 se
   saltan, salvo que se pidan por su nombre en -V. Así, sin -P, la
   salida es la misma que en la v3.                                 */
static int ejecutar(const Config *c, const Entrada *e, int P)
{
    if (!seleccionada(c, e->nombre)) return 0;
    if (!e->puntos || P > 1) return 1;
    return c->sel && strcmp(c->sel, "all");          /* nombrada en -V */
}

/* ------------------------- MEDICIÓN ------------------------------- */
/* v4: un cálculo = gradiente en los P puntos. Las versiones de un
   punto se llaman una vez por punto (este bucle es secuencial); las
   de puntos reciben todo y reparten ellas el bucle de puntos.
   'paso' = tamaño del resultado de un punto (n, o n*neq en jac).    */
static void evaluar(const Entrada *e, const Sistema *s, const double *pot,
                    double *out, int paso)
{
    if (e->puntos) { e->f(s, pot, out); return; }
    const size_t T = potencias_tam(s);
    for (int p = 0; p < s->P; p++)
        e->f(s, pot + (size_t)p * T, out + (size_t)p * paso);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Mediana de 'reps' medidas; cada medida = 'iters' cálculos completos
   (potencias de los puntos + derivadas). Tiempos con omp_get_wtime(). */
static double medir(const Entrada *f, const Sistema *s, double *pot, double *out,
                    int paso, int iters, int reps)
{
    double t[64];
    if (reps > 64) reps = 64;

    /* calentamiento + coste aproximado de una llamada */
    double tc = omp_get_wtime();
    potencias_calcular(s, pot); evaluar(f, s, pot, out, paso);
    tc = omp_get_wtime() - tc;

    /* Si la versión es muy lenta (p. ej. anidado con muchos hilos internos),
       se miden menos llamadas y el resultado se reescala a 'iters'. Así el
       tiempo sigue siendo comparable y la prueba no tarda minutos.        */
    int it_ef = iters;
    if (tc * iters > PRESUPUESTO) {
        it_ef = (int)(PRESUPUESTO / tc);
        if (it_ef < 1) it_ef = 1;
        if (reps > 3) reps = 3;
    }

    for (int r = 0; r < reps; r++) {
        double t0 = omp_get_wtime();
        for (int it = 0; it < it_ef; it++) {
            potencias_calcular(s, pot);
            evaluar(f, s, pot, out, paso);
        }
        t[r] = omp_get_wtime() - t0;
    }
    qsort(t, reps, sizeof(double), cmp_double);
    return t[reps / 2] * iters / it_ef;
}

/* Pasada APARTE para medir la carga (tiempo de cómputo por hilo).
   Devuelve el desequilibrio = tiempo máx. / tiempo medio (1 = perfecto). */
static double medir_carga(const Entrada *f, const Sistema *s, double *pot, double *out,
                          int paso, int iters, int nhilos, int verbose)
{
    if (nhilos > MAX_HILOS) nhilos = MAX_HILOS;
    carga_reset(); g_medir = 1;
    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; it++) {
        potencias_calcular(s, pot); evaluar(f, s, pot, out, paso);
        if (omp_get_wtime() - t0 > PRESUPUESTO) break;    /* basta con una muestra */
    }
    g_medir = 0;

    double max = 0.0, suma = 0.0;
    for (int h = 0; h < nhilos; h++) {
        suma += g_carga[h].t;
        if (g_carga[h].t > max) max = g_carga[h].t;
    }
    if (verbose) {
        printf("      carga: ");
        for (int h = 0; h < nhilos; h++)
            printf("h%d=%.1f%% ", h, suma > 0 ? 100.0 * g_carga[h].t / suma : 0.0);
        printf("\n");
    }
    double media = suma / nhilos;
    return media > 0 ? max / media : 0.0;
}

/* ------------------------- SALIDA --------------------------------- */
static FILE *abrir_csv(const char *ruta)
{
    if (!ruta) return NULL;
    FILE *f = fopen(ruta, "a");
    if (!f) { perror(ruta); return NULL; }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "problema,n,ecuaciones,monomios,densidad,version,hilos,p_ext,p_int,"
                   "tiempo,speedup,eficiencia,overhead,desequilibrio,error,puntos\n");
    return f;
}

static void fila(FILE *csv, const Config *c, const Sistema *s, const char *ver,
                 int p_ext, int p_int, double Ts, double Tp, double deseq, double err)
{
    int    p   = p_ext * p_int;
    double sp  = Tp > 0.0 ? Ts / Tp : 0.0;
    double ef  = sp / p;
    double ovh = p * Tp - Ts;                  /* T_o = p·T_p - T_s */
    printf("  %-14s %3d  %2dx%-2d  %10.6f  %8.3f  %7.3f  %10.6f  %6.2f  %8.1e %s\n",
           ver, p, p_ext, p_int, Tp, sp, ef, ovh, deseq, err,
           strcmp(ver, "secuencial") == 0 || verificar(err) ? "OK" : "FALLO");
    if (csv)
        fprintf(csv, "%s,%d,%d,%d,%.2f,%s,%d,%d,%d,%.6f,%.4f,%.4f,%.6f,%.3f,%.2e,%d\n",
                c->jac ? "jacobiano" : "gradiente", s->n, s->neq, s->M,
                c->fichero ? -1.0 : c->densidad, ver, p, p_ext, p_int,
                Tp, sp, ef, ovh, deseq, err, s->P);
}

static void imprimir_vector(const double *v, int n)   /* (a, b, c, ...) */
{
    int mv = n < 10 ? n : 10;
    printf("(");
    for (int i = 0; i < mv; i++) printf("%g%s", v[i], i < mv - 1 ? ", " : "");
    printf("%s)", n > mv ? ", ..." : "");
}

static void imprimir_resultado(const Sistema *s, const double *r, int jac)
{
    int mv = s->n < 10 ? s->n : 10;
    if (!jac) {
        /* v4: se muestran como mucho los 3 primeros puntos */
        int mp = s->P < 3 ? s->P : 3;
        if (s->P == 1) printf("\nPASO 3. Evaluacion en el punto ");
        else           printf("\nPASO 3. Evaluacion en %d puntos (se muestran %d)\n", s->P, mp);
        for (int p = 0; p < mp; p++) {
            if (s->P > 1) printf("  punto %d ", p + 1);
            imprimir_vector(s->x + (size_t)p * s->n, s->n);
            printf("\n  grad f = ");
            imprimir_vector(r + (size_t)p * s->n, s->n);
            printf("\n");
        }
        if (s->P > mp) printf("  ...\n");
    } else {
        printf("\nPASO 3. Evaluacion en el punto ");
        imprimir_vector(s->x, s->n);
        printf("\n");
        int me = s->neq < 5 ? s->neq : 5;
        for (int e = 0; e < me; e++) {
            printf("  [ ");
            for (int j = 0; j < mv; j++) printf("%10g ", r[(size_t)e * s->n + j]);
            printf("%s]\n", s->n > mv ? "... " : "");
        }
        if (s->neq > me) printf("  ...\n");
    }
}

#ifdef USE_CUDA
/* Kernels de la GPU que se pueden elegir con -V */
static const struct { const char *nombre; KernelGPU kernel; } VERS_GPU[] = {
    {"cuda_hilo",   GPU_HILO},
    {"cuda_bloque", GPU_BLOQUE},                /* cuda_v2 */
};

/* ------------------------- GPU (cuda_v3) --------------------------
   Gradiente o Jacobiano (cuda_v3) en la GPU con los kernels elegidos
   (cuda_hilo, un hilo por derivada; cuda_bloque, un bloque por
   derivada) para cada tamaño de bloque de -b. Cada medida son los
   mismos 'iters' cálculos que la secuencial, así que los tiempos son
   comparables con Ts. Desglose (apartado 2.1.2): potencias en la CPU,
   copia de la función y del punto CPU->GPU, kernel, copia del
   resultado GPU->CPU y total. El resultado (n o neq*n valores) se
   comprueba con el guardado en memoria.                            */
static void medir_gpu(const Config *c, Sistema *s, const double *pot, double Ts, int iters)
{
    printf("  GPU con CUDA (cuda_v3, %s): cuda_hilo, un hilo por derivada; "
           "cuda_bloque, un bloque por derivada\n", c->jac ? "Jacobiano" : "gradiente");
    if (s->P > 1) {
        printf("  La GPU calcula un solo punto: se omite con -P %d.\n\n", s->P);
        return;
    }
    if (!gpu_info()) return;
    gpu_preparar(s, c->pin, c->tras && seleccionada(c, "cuda_bloque"));

    FILE *csv = NULL;
    if (c->csvgpu) {
        csv = fopen(c->csvgpu, "a");
        if (!csv) perror(c->csvgpu);
        else {
            fseek(csv, 0, SEEK_END);
            if (ftell(csv) == 0)
                fprintf(csv, "problema,n,ecuaciones,monomios,densidad,version,bloque,grid,host,calculos,"
                             "t_secuencial,t_potencias,t_cpu_gpu_funcion,t_cpu_gpu_punto,"
                             "t_kernel,t_gpu_cpu,t_total,speedup_kernel,speedup_total,error\n");
        }
    }

    printf("  Tiempos de una medida (%d calculos) en segundos\n", iters);
    printf("  %-13s %6s %5s  %9s  %9s  %9s  %9s  %9s  %9s  %8s  %8s  %8s\n",
           "version", "bloque", "grid", "potencias", "CPU>GPU f", "CPU>GPU p",
           "kernel", "GPU>CPU", "total", "Sp kern.", "Sp total", "Error");
    for (int q = 0; q < LEN(VERS_GPU); q++) {
        const KernelGPU ker = VERS_GPU[q].kernel;
        if (!seleccionada(c, VERS_GPU[q].nombre)) continue;
        /* con -tras, cuda_bloque aparece como cuda_bloque_t */
        const char *nombre = ker == GPU_BLOQUE && c->tras ? "cuda_bloque_t" : VERS_GPU[q].nombre;
        for (int k = 0; k < c->nb; k++) {
            const int b = c->bloques[k];
            if (b < 1 || b > gpu_max_bloque()) {
                printf("  bloque %d no valido (1 a %d): se omite\n", b, gpu_max_bloque());
                continue;
            }
            TiemposGPU t;
            gpu_medir(s, ker, b, iters, c->reps, &t);
            double err = error_rel_max(resultado_todo(s, pot), gpu_resultado(), s->neq * s->n);
            double spk = t.kernel > 0 ? Ts / t.kernel : 0.0;
            double spt = t.total  > 0 ? Ts / t.total  : 0.0;
            printf("  %-13s %6d %5d  %9.6f  %9.6f  %9.6f  %9.6f  %9.6f  %9.6f  %8.2f  %8.2f  %8.1e %s\n",
                   nombre, b, gpu_grid(s, ker, b), t.pot, t.h2d_fun, t.h2d_pun, t.kernel, t.d2h,
                   t.total, spk, spt, err, verificar(err) ? "OK" : "FALLO");
            if (csv)
                fprintf(csv, "%s,%d,%d,%d,%.2f,%s,%d,%d,%s,%d,%.6f,%.6f,%.6f,%.6f,"
                             "%.6f,%.6f,%.6f,%.4f,%.4f,%.2e\n",
                        c->jac ? "jacobiano" : "gradiente", s->n, s->neq, s->M, c->fichero ? -1.0 : c->densidad, nombre, b, gpu_grid(s, ker, b),
                        c->pin ? "pinned" : "normal", iters, Ts, t.pot, t.h2d_fun, t.h2d_pun,
                        t.kernel, t.d2h, t.total, spk, spt, err);
        }
    }
    printf("\n");
    if (csv) { fclose(csv); printf("Desglose de la GPU anadido a %s\n", c->csvgpu); }
    gpu_liberar();
}
#endif

/* ======================================================================= */
int main(int argc, char **argv)
{
    Config c = leer_args(argc, argv);

    /* ---------- construir la función ---------- */
    Sistema *s = c.fichero ? sistema_leer(c.fichero)
                           : sistema_aleatorio(c.n, c.jac ? c.m : 1, c.jac ? c.k : c.m,
                                               c.densidad, c.semilla);
    if (!c.jac && s->neq != 1) {
        fprintf(stderr, "El modo grad necesita UNA ecuacion (el fichero tiene %d). "
                        "Usa el modo jac.\n", s->neq);
        return 1;
    }

    /* ---------- v4: puntos de evaluación ----------
       Aleatoria: el punto 0 sale de sistema_aleatorio() y los demás
       siguen la misma secuencia de rand(). Fichero: sus puntos; si -P
       pide más, los que faltan se generan con la semilla.            */
    if (c.jac)           sistema_puntos(s, 1);
    else if (!c.fichero) sistema_puntos(s, c.P);
    else if (c.P_dado) { srand(c.semilla); sistema_puntos(s, c.P); }

    /* -ent: coordenadas 1 o -1 (con la misma semilla). Así todas las
       potencias valen 1 o -1 y el gradiente es una suma de enteros
       pequeños, exacta en double sea cual sea el orden de las sumas. */
    if (c.ent) {
        srand(c.semilla);
        for (size_t q = 0; q < (size_t)s->P * s->n; q++)
            s->x[q] = rand() % 2 ? 1.0 : -1.0;
        g_tol = 0.0;
    }

    const Entrada *vers = c.jac ? VERS_JAC : VERS_GRAD;
    const int nvers     = c.jac ? LEN(VERS_JAC) : LEN(VERS_GRAD);
    const Anidado *ani  = c.jac ? ANI_JAC : ANI_GRAD;
    const int nani      = c.jac ? LEN(ANI_JAC) : LEN(ANI_GRAD);
    const Entrada *seq  = c.jac ? &SEQ_JAC : &SEQ_GRAD;
    const int paso = c.jac ? s->n * s->neq : s->n;   /* resultado de un punto */
    const int len  = paso * s->P;                    /* resultado completo    */

    printf("==============================================================\n");
    printf(" %s | n = %d variables, %d ecuacion(es), %d monomios en total\n",
           c.jac ? "JACOBIANO" : "GRADIENTE", s->n, s->neq, s->M);
    if (s->P > 1) printf(" Puntos de evaluacion: %d\n", s->P);
    if (c.ent) printf(" Punto entero (1 o -1): verificacion exacta (tolerancia 0)\n");
    printf(" Entorno: %d procesadores logicos, %d hilos maximos. Compilado con %s\n",
       omp_get_num_procs(), omp_get_max_threads(), OPT_NIVEL);
    printf("==============================================================\n");

    /* ---------- PASOS 1 y 2 (simbólico, solo si es pequeño) ---------- */
    if (s->n <= 10 && s->M <= 40) {
        printf("\nFuncion de partida:\n");
        imprimir_sistema(s);
        imprimir_derivadas(s);
    }

    /* ---------- PASO 3: evaluación secuencial = referencia ---------- */
    double *pot = potencias_crear(s);
    double *out = malloc((size_t)len * sizeof(double));
    if (!out) { fprintf(stderr, "Sin memoria\n"); return 1; }
    /* ref apunta al resultado guardado en memoria dentro de s (s->res) */
    const double *ref = resultado_memoria(s);

    /* El resultado se calcula una sola vez y queda en memoria (s->res):
       mostrarlo y comprobar cada versión paralela lo leen de ahí.
       Las medidas de tiempo de después calculan igualmente, porque lo
       que miden es el cálculo.                                       */
    potencias_calcular(s, pot);                   /* la usan también las medidas */
    double t0 = omp_get_wtime();
    resultado_todo(s, pot);
    double tc = omp_get_wtime() - t0;
    imprimir_resultado(s, ref, c.jac);
    printf("\nResultado calculado en %.3f ms y guardado en memoria.\n", tc * 1e3);

    /* ---------- calibrar iteraciones ---------- */
    int iters = c.iters;
    if (iters <= 0) {
        double t0 = omp_get_wtime();
        evaluar(seq, s, pot, out, paso);
        double t1 = omp_get_wtime() - t0;
        iters = t1 > 0 ? (int)(0.3 / t1) : 1000;
        if (iters < 1) iters = 1;
        if (iters > 100000) iters = 100000;
    }

    omp_set_dynamic(0);
    omp_set_max_active_levels(1);

    double Ts = medir(seq, s, pot, out, paso, iters, c.reps);
    printf("\nTiempos: mediana de %d repeticiones, %d calculos por medida\n", c.reps, iters);
    printf("Tiempo secuencial: %.6f s\n", Ts);
    printf("Chunk de static/dynamic/guided: %d%s\n\n", g_chunk, g_chunk ? "" : " (el de OpenMP por defecto)");
    printf("  %-14s %3s  %-5s  %10s  %8s  %7s  %10s  %6s  %8s\n",
           "version", "P", "ext x int", "T (s)", "Speedup", "Efic.", "Overhead", "Deseq", "Error");

    FILE *csv = abrir_csv(c.csv);
    fila(csv, &c, s, "secuencial", 1, 1, Ts, Ts, 1.0, 0.0);
    printf("\n");

    /* ---------- versiones OpenMP x número de hilos ---------- */
    for (int v = 0; v < nvers; v++) {
        if (!ejecutar(&c, &vers[v], s->P)) continue;
        for (int h = 0; h < c.nh; h++) {
            int p = c.hilos[h];
            omp_set_num_threads(p);

            double Tp = medir(&vers[v], s, pot, out, paso, iters, c.reps);
            potencias_calcular(s, pot);
            evaluar(&vers[v], s, pot, out, paso);
            double err = error_rel_max(resultado_todo(s, pot), out, len);
            double des = medir_carga(&vers[v], s, pot, out, paso, iters, p, c.verbose);
            fila(csv, &c, s, vers[v].nombre, p, 1, Ts, Tp, des, err);
        }
        printf("\n");
    }

    /* ---------- estudio de paralelismo anidado: p = p_ext x p_int ----------
       v4: dos anidados en el gradiente, variables x monomios (v3) y
       puntos x variables (solo con P > 1, como omp_puntos).           */
    omp_set_max_active_levels(2);
    for (int k = 0; k < nani; k++) {
        const Entrada *fa = &ani[k].e;
        if (!ejecutar(&c, fa, s->P)) continue;
        printf("  Paralelismo anidado %s (externo: %s, interno: %s)\n",
               fa->nombre, ani[k].ext, ani[k].in);
        for (int h = 0; h < c.nh; h++) {
            int p = c.hilos[h];
            for (int pe = p; pe >= 1; pe--) {
                if (p % pe) continue;
                g_p_ext = pe; g_p_int = p / pe;

                double Tp = medir(fa, s, pot, out, paso, iters, c.reps);
                potencias_calcular(s, pot);
                evaluar(fa, s, pot, out, paso);
                double err = error_rel_max(resultado_todo(s, pot), out, len);
                /* v2: la carga se mide en TODOS los hilos (externos x internos) */
                double des = medir_carga(fa, s, pot, out, paso, iters, g_p_ext * g_p_int, c.verbose);
                fila(csv, &c, s, fa->nombre, g_p_ext, g_p_int, Ts, Tp, des, err);
            }
            printf("\n");
        }
    }
    omp_set_max_active_levels(1);

#ifdef USE_CUDA
    /* ---------- GPU con CUDA: gradiente o Jacobiano (cuda_v3) ---------- */
    if (seleccionada(&c, "cuda_hilo") || seleccionada(&c, "cuda_bloque"))
        medir_gpu(&c, s, pot, Ts, iters);
#endif

    if (csv) { fclose(csv); printf("Resultados anadidos a %s\n", c.csv); }
    printf("Verificacion automatica: %d resultado(s) comparado(s) con la secuencial, ", g_comparadas);
    if (g_fallos == 0) printf("todos correctos");
    else               printf("%d FALLO(S)", g_fallos);
    printf(" (error maximo %.1e, tolerancia %s)\n", g_err_max, g_tol > 0.0 ? "1e-9" : "0, exacta");
    printf("Resultado en memoria: %ld punto(s) calculado(s) y %ld lectura(s) sin recalcular.\n",
           s->calculados, s->reutilizados);
    free(out); free(pot);
    sistema_liberar(s);
    return g_fallos ? 1 : 0;
}