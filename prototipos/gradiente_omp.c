/*
 * =====================================================================
 *  gradiente_omp.c
 *  Práctica final - Programación Paralela
 *  Apartado 2.1.1: gradiente de una función escalar multivariable
 *  (N variables, M monomios) evaluado en P puntos.
 *  Versión secuencial + versiones paralelas con OpenMP.
 * =====================================================================
 *
 *  Compilar:
 *     gcc -O2 -fopenmp -o gradiente gradiente_omp.c
 *
 *  Modos de uso:
 *     ./gradiente -K [-t T]       Función y puntos introducidos por teclado
 *     ./gradiente -n N -m M -p P -t T [opciones]
 *                                 Pruebas de rendimiento con función aleatoria
 *
 *  Opciones del modo rendimiento:
 *     -n N     número de variables                      (por defecto 50)
 *     -m M     número de monomios                       (por defecto 100)
 *     -p P     número de puntos donde evaluar           (por defecto 1000)
 *     -t T     hilos para las versiones de 1 nivel      (por defecto: min(núcleos, 12))
 *     -e TE    hilos del nivel EXTERNO (anidado)        (por defecto T/2)
 *     -i TI    hilos del nivel INTERNO (anidado)        (por defecto T/TE)
 *     -r R     repeticiones para promediar el tiempo    (por defecto 3)
 *     -s S     planificación: static | dynamic | guided (por defecto static)
 *     -c C     tamaño de chunk (0 = el de por defecto)  (por defecto 0)
 *     -v LIST  versiones separadas por comas o "all":
 *              puntos,variables,collapse,anidado_pv,anidado_vm
 *     -S SEED  semilla aleatoria                        (por defecto 1234)
 *     -C       salida solo en CSV (para el script de pruebas)
 *     -H       imprime la cabecera CSV y termina
 * =====================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <omp.h>

#define MAX_HILOS 256

/* Núcleos disponibles en el servidor compartido de prácticas.
 * Por defecto nunca se usan más hilos que estos (se puede forzar con -t). */
#define LIMITE_NUCLEOS 12

/* =====================================================================
 *  1. REPRESENTACIÓN DINÁMICA DE LA FUNCIÓN
 * ---------------------------------------------------------------------
 *  f(x0..xN-1) = sum_k  coef[k] * prod_v  x_v ^ expo[k*N + v]
 *
 *  Todo se guarda en arrays contiguos (coef y expo "aplanado" por filas),
 *  así cada monomio ocupa N enteros seguidos en memoria -> buena
 *  localidad de caché y reparto sencillo entre hilos.
 * ===================================================================== */
typedef struct {
    int     N;      /* número de variables                         */
    int     M;      /* número de monomios                          */
    double *coef;   /* coef[k]                                     */
    int    *expo;   /* expo[k*N + v] = exponente de x_v en mono. k  */
} Polinomio;

static void pol_crear(Polinomio *f, int N, int M)
{
    f->N = N;
    f->M = M;
    f->coef = (double *)malloc((size_t)(M > 0 ? M : 1) * sizeof(double));
    f->expo = (int *)calloc((size_t)(M > 0 ? M : 1) * N, sizeof(int));
    if (!f->coef || !f->expo) { fprintf(stderr, "Sin memoria\n"); exit(1); }
}

static void pol_liberar(Polinomio *f)
{
    free(f->coef);
    free(f->expo);
}

/* Nombre de la variable v: x,y,z si hay <=3 variables; x1..xN si hay más */
static void nombre_var(int v, int N, char *buf)
{
    if (N <= 3) sprintf(buf, "%c", "xyz"[v]);
    else        sprintf(buf, "x%d", v + 1);
}

/* Imprime un polinomio de forma legible, p.ej.  3xy + 4yz + 2x + 5 */
static void pol_imprimir(const Polinomio *f)
{
    int N = f->N, impresos = 0;
    char nom[16];

    for (int k = 0; k < f->M; k++) {
        double c = f->coef[k];
        if (c == 0.0) continue;

        const int *e = &f->expo[(size_t)k * N];
        int tiene_vars = 0;
        for (int v = 0; v < N; v++) if (e[v] > 0) { tiene_vars = 1; break; }

        /* signo */
        if (impresos == 0) { if (c < 0) printf("-"); }
        else               printf(c < 0 ? " - " : " + ");
        double a = fabs(c);

        /* coeficiente (se omite el 1 si hay variables detrás) */
        if (!tiene_vars || a != 1.0) printf("%g", a);

        /* variables */
        int primera = 1;
        for (int v = 0; v < N; v++) {
            if (e[v] == 0) continue;
            nombre_var(v, N, nom);
            if (N > 3 && (!primera || !(tiene_vars && a == 1.0))) printf("*");
            printf("%s", nom);
            if (e[v] > 1) printf("^%d", e[v]);
            primera = 0;
        }
        impresos++;
    }
    if (impresos == 0) printf("0");
}

/* =====================================================================
 *  2. PASO 1 DEL ENUNCIADO: DERIVADAS PARCIALES (simbólicas)
 * ---------------------------------------------------------------------
 *  d/dx_i ( c * x_i^e * resto ) = (c*e) * x_i^(e-1) * resto
 *  Los monomios con e = 0 en x_i desaparecen (su derivada es 0).
 * ===================================================================== */
static void derivar(const Polinomio *f, int i, Polinomio *df)
{
    int N = f->N, cuenta = 0;

    for (int k = 0; k < f->M; k++)
        if (f->expo[(size_t)k * N + i] > 0) cuenta++;

    pol_crear(df, N, cuenta);

    int j = 0;
    for (int k = 0; k < f->M; k++) {
        int e = f->expo[(size_t)k * N + i];
        if (e == 0) continue;
        df->coef[j] = f->coef[k] * e;
        memcpy(&df->expo[(size_t)j * N], &f->expo[(size_t)k * N], N * sizeof(int));
        df->expo[(size_t)j * N + i] = e - 1;
        j++;
    }
}

/* PASO 2: el gradiente es el vector de las N derivadas parciales */
static Polinomio *gradiente_simbolico(const Polinomio *f)
{
    Polinomio *g = (Polinomio *)malloc(f->N * sizeof(Polinomio));
    for (int i = 0; i < f->N; i++) derivar(f, i, &g[i]);
    return g;
}

static void gradiente_liberar(Polinomio *g, int N)
{
    for (int i = 0; i < N; i++) pol_liberar(&g[i]);
    free(g);
}

/* =====================================================================
 *  3. PASO 3: EVALUACIÓN NUMÉRICA
 * ---------------------------------------------------------------------
 *  potencia() usa multiplicaciones en lugar de pow(): los exponentes son
 *  enteros pequeños y pow() es mucho más lento.
 * ===================================================================== */
static inline double potencia(double x, int e)
{
    double r = 1.0;
    while (e-- > 0) r *= x;
    return r;
}

static inline double eval_monomio(double c, const int *e, const double *x, int N)
{
    double prod = c;
    for (int v = 0; v < N; v++)
        if (e[v] > 0) prod *= potencia(x[v], e[v]);
    return prod;
}

/* Evalúa un polinomio (una derivada parcial) en el punto x */
static inline double eval_pol(const Polinomio *d, const double *x)
{
    double suma = 0.0;
    for (int k = 0; k < d->M; k++)
        suma += eval_monomio(d->coef[k], &d->expo[(size_t)k * d->N], x, d->N);
    return suma;
}

/* =====================================================================
 *  4. MEDIDA DE LA CARGA DE TRABAJO POR HILO
 * ---------------------------------------------------------------------
 *  Cada hilo cuenta en una variable LOCAL cuántos monomios evalúa y al
 *  final escribe UNA vez en su casilla. Cada casilla ocupa 64 bytes
 *  (una línea de caché) para evitar "false sharing" entre hilos.
 * ===================================================================== */
typedef struct { long v; char relleno[64 - sizeof(long)]; } Contador;
static Contador carga[MAX_HILOS];

static void carga_reset(void) { for (int h = 0; h < MAX_HILOS; h++) carga[h].v = 0; }

/* Desequilibrio = carga máxima / carga media (1.00 = reparto perfecto) */
static double carga_desequilibrio(int hilos)
{
    long max = 0, total = 0;
    for (int h = 0; h < hilos; h++) {
        total += carga[h].v;
        if (carga[h].v > max) max = carga[h].v;
    }
    return total > 0 ? (double)max / ((double)total / hilos) : 0.0;
}

/* =====================================================================
 *  5. VERSIÓN SECUENCIAL (referencia de corrección y de tiempo)
 *     G[p*N + i] = df/dx_i evaluada en el punto p
 * ===================================================================== */
static void grad_secuencial(const Polinomio *g, int N, int P,
                            const double *X, double *G, int te, int ti)
{
    (void)te; (void)ti;
    long trabajo = 0;
    for (int p = 0; p < P; p++) {
        const double *x = &X[(size_t)p * N];
        for (int i = 0; i < N; i++) {
            G[(size_t)p * N + i] = eval_pol(&g[i], x);
            trabajo += g[i].M;
        }
    }
    carga[0].v += trabajo;
}

/* =====================================================================
 *  6. VERSIONES OPENMP
 *  Todas usan schedule(runtime): la planificación (static/dynamic/guided
 *  y chunk) se elige desde la línea de comandos con omp_set_schedule(),
 *  así no hay que duplicar el código para cada política.
 * ===================================================================== */

/* --- V1. Paralelismo sobre PUNTOS (bucle externo) ---------------------
 * Cada hilo calcula el gradiente completo de un bloque de puntos.
 * Grano grueso: un único reparto y una única barrera al final.        */
static void grad_omp_puntos(const Polinomio *g, int N, int P,
                            const double *X, double *G, int te, int ti)
{
    (void)te; (void)ti;
    #pragma omp parallel
    {
        long trabajo = 0;
        #pragma omp for schedule(runtime)
        for (int p = 0; p < P; p++) {
            const double *x = &X[(size_t)p * N];
            for (int i = 0; i < N; i++) {
                G[(size_t)p * N + i] = eval_pol(&g[i], x);
                trabajo += g[i].M;
            }
        }
        carga[omp_get_thread_num()].v += trabajo;
    }
}

/* --- V2. Paralelismo sobre VARIABLES (bucle interno) ------------------
 * Para cada punto, los hilos se reparten las N derivadas parciales.
 * Se abre UNA sola región paralela (no una por punto) y dentro se usa
 * "omp for": así no se crean/destruyen hilos P veces, aunque sí hay
 * una barrera implícita al final de cada punto.                       */
static void grad_omp_variables(const Polinomio *g, int N, int P,
                               const double *X, double *G, int te, int ti)
{
    (void)te; (void)ti;
    #pragma omp parallel
    {
        long trabajo = 0;
        for (int p = 0; p < P; p++) {
            const double *x = &X[(size_t)p * N];
            #pragma omp for schedule(runtime)
            for (int i = 0; i < N; i++) {
                G[(size_t)p * N + i] = eval_pol(&g[i], x);
                trabajo += g[i].M;
            }
        }
        carga[omp_get_thread_num()].v += trabajo;
    }
}

/* --- V3. COLLAPSE(2): puntos x variables en un único espacio ----------
 * Se fusionan los dos bucles en P*N iteraciones independientes.
 * Cada (p,i) escribe en una casilla distinta de G: no hace falta
 * atomic ni reduction.                                                */
static void grad_omp_collapse(const Polinomio *g, int N, int P,
                              const double *X, double *G, int te, int ti)
{
    (void)te; (void)ti;
    #pragma omp parallel
    {
        long trabajo = 0;
        #pragma omp for collapse(2) schedule(runtime)
        for (int p = 0; p < P; p++)
            for (int i = 0; i < N; i++) {
                G[(size_t)p * N + i] = eval_pol(&g[i], &X[(size_t)p * N]);
                trabajo += g[i].M;
            }
        carga[omp_get_thread_num()].v += trabajo;
    }
}

/* --- V4. ANIDADO: PUNTOS (externo, TE hilos) x VARIABLES (interno, TI) -
 * Cada hilo externo toma un punto y abre un equipo interno de TI hilos
 * que se reparte las N derivadas. Total = TE*TI hilos.                */
static void grad_omp_anidado_pv(const Polinomio *g, int N, int P,
                                const double *X, double *G, int te, int ti)
{
    omp_set_max_active_levels(2);           /* activa 2 niveles de paralelismo */

    #pragma omp parallel for num_threads(te) schedule(runtime)
    for (int p = 0; p < P; p++) {
        int ext = omp_get_thread_num();
        const double *x = &X[(size_t)p * N];

        #pragma omp parallel num_threads(ti)
        {
            long trabajo = 0;
            #pragma omp for schedule(runtime)
            for (int i = 0; i < N; i++) {
                G[(size_t)p * N + i] = eval_pol(&g[i], x);
                trabajo += g[i].M;
            }
            /* id global único = ext*TI + id interno */
            carga[ext * ti + omp_get_thread_num()].v += trabajo;
        }
    }
}

/* --- V5. ANIDADO: VARIABLES (externo, TE) x MONOMIOS (interno, TI) ----
 * Cada hilo externo se encarga de una derivada parcial; para cada punto,
 * un equipo interno se reparte los monomios y suma con reduction.
 * Es el grano más fino: se abre una región interna por cada (i,p).    */
static void grad_omp_anidado_vm(const Polinomio *g, int N, int P,
                                const double *X, double *G, int te, int ti)
{
    omp_set_max_active_levels(2);

    #pragma omp parallel for num_threads(te) schedule(runtime)
    for (int i = 0; i < N; i++) {
        int ext = omp_get_thread_num();
        const Polinomio *d = &g[i];

        for (int p = 0; p < P; p++) {
            const double *x = &X[(size_t)p * N];
            double suma = 0.0;

            #pragma omp parallel num_threads(ti) reduction(+:suma)
            {
                long trabajo = 0;
                #pragma omp for schedule(static)
                for (int k = 0; k < d->M; k++) {
                    suma += eval_monomio(d->coef[k], &d->expo[(size_t)k * N], x, N);
                    trabajo++;
                }
                carga[ext * ti + omp_get_thread_num()].v += trabajo;
            }
            G[(size_t)p * N + i] = suma;
        }
    }
}

/* Tabla de versiones paralelas */
typedef void (*FnGrad)(const Polinomio *, int, int, const double *, double *, int, int);
typedef struct { const char *nombre; FnGrad fn; int anidada; } Version;

static const Version VERSIONES[] = {
    { "puntos",     grad_omp_puntos,     0 },
    { "variables",  grad_omp_variables,  0 },
    { "collapse",   grad_omp_collapse,   0 },
    { "anidado_pv", grad_omp_anidado_pv, 1 },
    { "anidado_vm", grad_omp_anidado_vm, 1 },
};
#define NUM_VERSIONES ((int)(sizeof(VERSIONES) / sizeof(VERSIONES[0])))

/* =====================================================================
 *  7. UTILIDADES: medida de tiempo y verificación
 * ===================================================================== */

/* Ejecuta 'reps' veces y devuelve el tiempo MEDIO (omp_get_wtime).
 * Antes hace una ejecución de calentamiento sin medir: carga los datos
 * en caché y crea el equipo de hilos, para no penalizar a la primera. */
static double medir(FnGrad fn, const Polinomio *g, int N, int P,
                    const double *X, double *G, int te, int ti, int reps)
{
    fn(g, N, P, X, G, te, ti);          /* calentamiento */
    carga_reset();
    double t0 = omp_get_wtime();
    for (int r = 0; r < reps; r++) fn(g, N, P, X, G, te, ti);
    return (omp_get_wtime() - t0) / reps;
}

/* Error relativo máximo entre el resultado paralelo y el secuencial */
static double error_max(const double *ref, const double *G, size_t n)
{
    double err = 0.0;
    for (size_t j = 0; j < n; j++) {
        double den = fabs(ref[j]) > 1.0 ? fabs(ref[j]) : 1.0;
        double e = fabs(ref[j] - G[j]) / den;
        if (e > err) err = e;
    }
    return err;
}

#define TOLERANCIA 1e-9

/* =====================================================================
 *  8. MODO TECLADO: procedimiento paso a paso
 * ===================================================================== */
static void resolver_paso_a_paso(const Polinomio *f, int P, const double *X,
                                 int T, int te, int ti)
{
    int N = f->N;
    char nom[16];

    printf("\nf = ");
    pol_imprimir(f);
    printf("\n");

    /* PASO 1 */
    printf("\nPASO 1. Derivadas parciales\n");
    Polinomio *g = gradiente_simbolico(f);
    for (int i = 0; i < N; i++) {
        nombre_var(i, N, nom);
        printf("  df/d%s = ", nom);
        pol_imprimir(&g[i]);
        printf("\n");
    }

    /* PASO 2 */
    printf("\nPASO 2. Gradiente\n  grad f = (");
    for (int i = 0; i < N; i++) {
        pol_imprimir(&g[i]);
        printf(i < N - 1 ? ", " : ")\n");
    }

    /* PASO 3 (secuencial) */
    double *G   = (double *)malloc((size_t)P * N * sizeof(double));
    double *Ref = (double *)malloc((size_t)P * N * sizeof(double));
    grad_secuencial(g, N, P, X, Ref, 1, 1);

    printf("\nPASO 3. Evaluacion numerica\n");
    int mostrar = P < 10 ? P : 10;
    for (int p = 0; p < mostrar; p++) {
        printf("  punto (");
        for (int v = 0; v < N; v++) printf("%g%s", X[(size_t)p * N + v], v < N - 1 ? ", " : "");
        printf(")\n");
        for (int i = 0; i < N; i++) {
            nombre_var(i, N, nom);
            printf("    df/d%s = %g\n", nom, Ref[(size_t)p * N + i]);
        }
        printf("    grad f = (");
        for (int i = 0; i < N; i++) printf("%g%s", Ref[(size_t)p * N + i], i < N - 1 ? ", " : ")\n");
    }
    if (P > mostrar) printf("  ... (%d puntos mas)\n", P - mostrar);

    /* Comprobación: todas las versiones OpenMP deben dar lo mismo */
    printf("\nComprobacion de las versiones OpenMP (T=%d, TE=%d, TI=%d):\n", T, te, ti);
    omp_set_num_threads(T);
    for (int v = 0; v < NUM_VERSIONES; v++) {
        VERSIONES[v].fn(g, N, P, X, G, te, ti);
        double err = error_max(Ref, G, (size_t)P * N);
        printf("  %-11s %s (error max %.2e)\n", VERSIONES[v].nombre,
               err < TOLERANCIA ? "OK " : "MAL", err);
    }

    free(G); free(Ref);
    gradiente_liberar(g, N);
}

static int leer_int(const char *msg, int minimo)
{
    int x;
    printf("%s", msg);
    while (scanf("%d", &x) != 1 || x < minimo) {
        int c; while ((c = getchar()) != '\n' && c != EOF) {}
        if (c == EOF) exit(1);
        printf("Valor no valido (minimo %d). Repite: ", minimo);
    }
    return x;
}

static double leer_double(void)
{
    double x;
    while (scanf("%lf", &x) != 1) {
        int c; while ((c = getchar()) != '\n' && c != EOF) {}
        if (c == EOF) exit(1);
        printf("Numero no valido. Repite: ");
    }
    return x;
}

static void modo_teclado(int T, int te, int ti)
{
    int N = leer_int("Numero de variables: ", 1);
    int M = leer_int("Numero de monomios: ", 1);
    Polinomio f;
    pol_crear(&f, N, M);

    for (int k = 0; k < M; k++) {
        printf("Monomio %d -> coeficiente y %d exponentes (enteros >= 0): ", k + 1, N);
        f.coef[k] = leer_double();
        for (int v = 0; v < N; v++) {
            int e;
            while (scanf("%d", &e) != 1 || e < 0) {
                int c; while ((c = getchar()) != '\n' && c != EOF) {}
                if (c == EOF) exit(1);
                printf("Exponente no valido. Repite el exponente %d: ", v + 1);
            }
            f.expo[(size_t)k * N + v] = e;
        }
    }

    int P = leer_int("Numero de puntos donde evaluar: ", 1);
    double *X = (double *)malloc((size_t)P * N * sizeof(double));
    for (int p = 0; p < P; p++) {
        printf("Punto %d (%d coordenadas): ", p + 1, N);
        for (int v = 0; v < N; v++) X[(size_t)p * N + v] = leer_double();
    }

    resolver_paso_a_paso(&f, P, X, T, te, ti);
    free(X);
    pol_liberar(&f);
}

/* =====================================================================
 *  9. MODO RENDIMIENTO (función y puntos aleatorios)
 * ===================================================================== */
static void generar_aleatorio(Polinomio *f, int N, int M, double **X, int P)
{
    pol_crear(f, N, M);
    for (int k = 0; k < M; k++) {
        f->coef[k] = 1 + rand() % 9;                    /* coeficientes 1..9 */
        for (int v = 0; v < N; v++)
            f->expo[(size_t)k * N + v] = rand() % 4;    /* exponentes 0..3   */
    }
    /* Puntos en [0.5, 1.5]: evita desbordamientos con muchas variables */
    *X = (double *)malloc((size_t)P * N * sizeof(double));
    for (size_t j = 0; j < (size_t)P * N; j++)
        (*X)[j] = 0.5 + (double)rand() / RAND_MAX;
}

static const char *CABECERA_CSV =
    "version,N,M,P,hilos,TE,TI,schedule,chunk,t_seq,t_par,speedup,eficiencia,desequilibrio,error";

static void modo_rendimiento(int N, int M, int P, int T, int te, int ti, int reps,
                             const char *sched, int chunk, const char *lista, int csv)
{
    Polinomio f;
    double *X;
    generar_aleatorio(&f, N, M, &X, P);
    Polinomio *g = gradiente_simbolico(&f);

    size_t tam = (size_t)P * N;
    double *Ref = (double *)malloc(tam * sizeof(double));
    double *G   = (double *)malloc(tam * sizeof(double));

    /* Planificación elegida para todas las versiones (schedule(runtime)) */
    omp_sched_t kind = omp_sched_static;
    if      (strcmp(sched, "dynamic") == 0) kind = omp_sched_dynamic;
    else if (strcmp(sched, "guided")  == 0) kind = omp_sched_guided;
    omp_set_schedule(kind, chunk);

    /* Referencia secuencial */
    double t_seq = medir(grad_secuencial, g, N, P, X, Ref, 1, 1, reps);

    if (!csv) {
        long total_mon = 0;
        for (int i = 0; i < N; i++) total_mon += g[i].M;
        printf("N=%d variables, M=%d monomios, P=%d puntos, reps=%d, schedule=%s,%d\n",
               N, M, P, reps, sched, chunk);
        printf("Monomios en las derivadas: %ld (media %.1f por derivada)\n",
               total_mon, (double)total_mon / N);
        printf("Hilos: T=%d | anidado TE=%d x TI=%d\n\n", T, te, ti);
        printf("%-11s %6s %12s %9s %10s %13s %10s\n",
               "version", "hilos", "tiempo(s)", "speedup", "eficienc.", "desequilibrio", "error");
        printf("%-11s %6d %12.6f %9s %10s %13s %10s\n",
               "secuencial", 1, t_seq, "1.000", "1.000", "1.00", "-");
    }

    omp_set_num_threads(T);
    for (int v = 0; v < NUM_VERSIONES; v++) {
        const Version *ver = &VERSIONES[v];
        if (strcmp(lista, "all") != 0) {
            /* ¿está el nombre en la lista separada por comas? */
            char copia[256];
            strncpy(copia, lista, sizeof(copia) - 1);
            copia[sizeof(copia) - 1] = '\0';
            int esta = 0;
            for (char *tok = strtok(copia, ","); tok; tok = strtok(NULL, ","))
                if (strcmp(tok, ver->nombre) == 0) esta = 1;
            if (!esta) continue;
        }

        int hilos = ver->anidada ? te * ti : T;
        memset(G, 0, tam * sizeof(double));
        double t_par = medir(ver->fn, g, N, P, X, G, te, ti, reps);
        double sp  = t_seq / t_par;
        double ef  = sp / hilos;
        double des = carga_desequilibrio(hilos);
        double err = error_max(Ref, G, tam);

        if (csv)
            printf("%s,%d,%d,%d,%d,%d,%d,%s,%d,%.6f,%.6f,%.4f,%.4f,%.4f,%.2e\n",
                   ver->nombre, N, M, P, hilos, ver->anidada ? te : T, ver->anidada ? ti : 1,
                   sched, chunk, t_seq, t_par, sp, ef, des, err);
        else
            printf("%-11s %6d %12.6f %9.3f %10.3f %13.2f %10.1e%s\n",
                   ver->nombre, hilos, t_par, sp, ef, des, err,
                   err < TOLERANCIA ? "" : "  <-- ERROR");
    }

    free(Ref); free(G); free(X);
    gradiente_liberar(g, N);
    pol_liberar(&f);
}

/* =====================================================================
 *  10. MAIN: lectura de opciones
 * ===================================================================== */
int main(int argc, char **argv)
{
    int N = 50, M = 100, P = 1000, reps = 3, chunk = 0, csv = 0;
    int T = omp_get_num_procs(), te = -1, ti = -1;
    if (T > LIMITE_NUCLEOS) T = LIMITE_NUCLEOS;     /* servidor compartido */
    unsigned seed = 1234;
    char modo = 'R';                    /* R = rendimiento, K = teclado */
    const char *sched = "static";
    const char *lista = "all";
    int opt;

    while ((opt = getopt(argc, argv, "Kn:m:p:t:e:i:r:s:c:v:S:CHh")) != -1) {
        switch (opt) {
            case 'K': modo = 'K'; break;
            case 'n': N = atoi(optarg); break;
            case 'm': M = atoi(optarg); break;
            case 'p': P = atoi(optarg); break;
            case 't': T = atoi(optarg); break;
            case 'e': te = atoi(optarg); break;
            case 'i': ti = atoi(optarg); break;
            case 'r': reps = atoi(optarg); break;
            case 's': sched = optarg; break;
            case 'c': chunk = atoi(optarg); break;
            case 'v': lista = optarg; break;
            case 'S': seed = (unsigned)atoi(optarg); break;
            case 'C': csv = 1; break;
            case 'H': printf("%s\n", CABECERA_CSV); return 0;
            default:
                fprintf(stderr, "Uso: %s [-K | -n N -m M -p P -t T ...]\n"
                                "Mira la cabecera del fichero .c para todas las opciones.\n", argv[0]);
                return 1;
        }
    }

    /* Reparto por defecto para el anidado: TE = T/2, TI = T/TE */
    if (T < 1) T = 1;
    if (te < 1) te = (T >= 2) ? T / 2 : 1;
    if (ti < 1) ti = T / te > 0 ? T / te : 1;

    if (N < 1 || M < 1 || P < 1 || reps < 1 || te * ti > MAX_HILOS || T > MAX_HILOS) {
        fprintf(stderr, "Parametros no validos (N,M,P,reps >= 1; hilos <= %d)\n", MAX_HILOS);
        return 1;
    }

    srand(seed);

    if (modo == 'K') modo_teclado(T, te, ti);
    else modo_rendimiento(N, M, P, T, te, ti, reps, sched, chunk, lista, csv);

    return 0;
}
