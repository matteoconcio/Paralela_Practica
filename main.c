/* ==================================================================
   PRÁCTICA FINAL PP - Parte OpenMP
   Cálculo paralelo del gradiente y del Jacobiano.

   Uso:
     ./pp grad -f fichero.txt            gradiente de un polinomio leído
     ./pp grad -r N M                    polinomio aleatorio N vars, M monomios
     ./pp jac  -f fichero.txt            Jacobiano de un sistema leído
     ./pp jac  -r N NEQ K                sistema aleatorio: NEQ ecuaciones de K monomios
   Opciones:
     -p 1,2,4,6,8,12  lista de hilos             (por defecto 1,2,4,6,8,12)
     -V lista     versiones a ejecutar, separadas por comas (por defecto todas):
                  omp_basico,omp_collapse,omp_sections,omp_static,
                  omp_dynamic,omp_guided,omp_anidado
                  (la secuencial se ejecuta siempre: es la referencia)
     -ch 0        tamaño de bloque (chunk) de omp_static, omp_dynamic y
                  omp_guided (0 = el de OpenMP por defecto)
     -R 5         repeticiones por medida (mediana)
     -it 0        llamadas por medida (0 = automático, ~0.3 s secuencial)
     -d 0.5       densidad de exponentes no nulos (aleatorio)
     -s 1         semilla (aleatorio)
     -csv f.csv   añade los resultados a un CSV
     -v           muestra la carga detallada por hilo
   ================================================================== */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sistema.h"

#define TOL 1e-9
#define PRESUPUESTO 2.0   /* segundos máximos por medida (versiones muy lentas) */

typedef struct { const char *nombre; Version f; } Entrada;

static const Entrada VERS_GRAD[] = {
    {"omp_basico",   grad_omp_basico},
    {"omp_collapse", grad_omp_collapse},
    {"omp_sections", grad_omp_sections},
    {"omp_static",   grad_omp_static},
    {"omp_dynamic",  grad_omp_dynamic},
    {"omp_guided",   grad_omp_guided},
};
static const Entrada VERS_JAC[] = {
    {"omp_basico",   jac_omp_basico},
    {"omp_collapse", jac_omp_collapse},
    {"omp_sections", jac_omp_sections},
    {"omp_static",   jac_omp_static},
    {"omp_dynamic",  jac_omp_dynamic},
    {"omp_guided",   jac_omp_guided},
};
#define NVERS 6

typedef struct {
    int jac;                 /* 0 = gradiente, 1 = Jacobiano */
    const char *fichero;
    int n, m, k;             /* grad: n,m   jac: n,neq(m),k  */
    double densidad;
    unsigned semilla;
    int hilos[32], nh;
    int reps, iters, verbose;
    const char *csv;
    const char *sel;         /* -V: versiones elegidas (NULL = todas) */
} Config;

/* ---------------------------------------------------------------- */
static void uso(void)
{
    fprintf(stderr,
        "Uso: ./pp grad (-f fichero | -r N M)      [opciones]\n"
        "     ./pp jac  (-f fichero | -r N NEQ K)  [opciones]\n"
        "Opciones: -p 1,2,4,6,8,12  -V omp_basico,...  -ch 0  -R 5  -it 0  -d 0.5  -s 1\n"
        "          -csv res.csv  -v\n");
    exit(1);
}

static Config leer_args(int argc, char **argv)
{
    Config c = {0};
    c.densidad = 0.5; c.semilla = 1; c.reps = 5; c.iters = 0;
    int def[] = {1, 2, 4, 6, 8, 12}; c.nh = 6; memcpy(c.hilos, def, sizeof def);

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
        else if (!strcmp(argv[a], "-v")) c.verbose = 1;
        else uso();
    }
    if (!c.fichero && c.n <= 0) uso();
    if (c.sel && strcmp(c.sel, "all")) {               /* nombres válidos en -V */
        static const char *ok[] = {"omp_basico", "omp_collapse", "omp_sections", "omp_static",
                                   "omp_dynamic", "omp_guided", "omp_anidado"};
        char copia[256];
        snprintf(copia, sizeof copia, "%s", c.sel);
        for (char *t = strtok(copia, ","); t; t = strtok(NULL, ",")) {
            int valido = 0;
            for (int k = 0; k < 7; k++) if (!strcmp(t, ok[k])) valido = 1;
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

/* ------------------------- MEDICIÓN ------------------------------- */
static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Mediana de 'reps' medidas; cada medida = 'iters' cálculos completos
   (potencias del punto + derivadas). Tiempos con omp_get_wtime().   */
static double medir(Version f, const Sistema *s, double *pot, double *out,
                    int iters, int reps)
{
    double t[64];
    if (reps > 64) reps = 64;

    /* calentamiento + coste aproximado de una llamada */
    double tc = omp_get_wtime();
    potencias_calcular(s, pot); f(s, pot, out);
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
            f(s, pot, out);
        }
        t[r] = omp_get_wtime() - t0;
    }
    qsort(t, reps, sizeof(double), cmp_double);
    return t[reps / 2] * iters / it_ef;
}

/* Pasada APARTE para medir la carga (tiempo de cómputo por hilo).
   Devuelve el desequilibrio = tiempo máx. / tiempo medio (1 = perfecto). */
static double medir_carga(Version f, const Sistema *s, double *pot, double *out,
                          int iters, int nhilos, int verbose)
{
    if (nhilos > MAX_HILOS) nhilos = MAX_HILOS;
    carga_reset(); g_medir = 1;
    double t0 = omp_get_wtime();
    for (int it = 0; it < iters; it++) {
        potencias_calcular(s, pot); f(s, pot, out);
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
                   "tiempo,speedup,eficiencia,overhead,desequilibrio,error\n");
    return f;
}

static void fila(FILE *csv, const Config *c, const Sistema *s, const char *ver,
                 int p_ext, int p_int, double Ts, double Tp, double deseq, double err)
{
    int    p   = p_ext * p_int;
    double sp  = Tp > 0.0 ? Ts / Tp : 0.0;
    double ef  = sp / p;
    double ovh = p * Tp - Ts;                  /* T_o = p·T_p - T_s */
    printf("  %-13s %3d  %2dx%-2d  %10.6f  %8.3f  %7.3f  %10.6f  %6.2f  %8.1e %s\n",
           ver, p, p_ext, p_int, Tp, sp, ef, ovh, deseq, err, err < TOL ? "OK" : "FALLO");
    if (csv)
        fprintf(csv, "%s,%d,%d,%d,%.2f,%s,%d,%d,%d,%.6f,%.4f,%.4f,%.6f,%.3f,%.2e\n",
                c->jac ? "jacobiano" : "gradiente", s->n, s->neq, s->M,
                c->fichero ? -1.0 : c->densidad, ver, p, p_ext, p_int,
                Tp, sp, ef, ovh, deseq, err);
}

static void imprimir_resultado(const Sistema *s, const double *r, int jac)
{
    printf("\nPASO 3. Evaluacion en el punto (");
    int mv = s->n < 10 ? s->n : 10;
    for (int v = 0; v < mv; v++) printf("%g%s", s->x[v], v < mv - 1 ? ", " : "");
    printf("%s)\n", s->n > mv ? ", ..." : "");

    if (!jac) {
        printf("  grad f = (");
        for (int i = 0; i < mv; i++) printf("%g%s", r[i], i < mv - 1 ? ", " : "");
        printf("%s)\n", s->n > mv ? ", ..." : "");
    } else {
        int me = s->neq < 5 ? s->neq : 5;
        for (int e = 0; e < me; e++) {
            printf("  [ ");
            for (int j = 0; j < mv; j++) printf("%10g ", r[(size_t)e * s->n + j]);
            printf("%s]\n", s->n > mv ? "... " : "");
        }
        if (s->neq > me) printf("  ...\n");
    }
}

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

    const Entrada *vers = c.jac ? VERS_JAC : VERS_GRAD;
    Version f_seq = c.jac ? jac_secuencial  : grad_secuencial;
    Version f_ani = c.jac ? jac_omp_anidado : grad_omp_anidado;
    int len = c.jac ? s->n * s->neq : s->n;

    printf("==============================================================\n");
    printf(" %s | n = %d variables, %d ecuacion(es), %d monomios en total\n",
           c.jac ? "JACOBIANO" : "GRADIENTE", s->n, s->neq, s->M);
    printf(" Entorno: %d procesadores logicos, %d hilos maximos\n",
       omp_get_num_procs(), omp_get_max_threads());
    printf("==============================================================\n");

    /* ---------- PASOS 1 y 2 (simbólico, solo si es pequeño) ---------- */
    if (s->n <= 10 && s->M <= 40) {
        printf("\nFuncion de partida:\n");
        imprimir_sistema(s);
        imprimir_derivadas(s);
    }

    /* ---------- PASO 3: evaluación secuencial = referencia ---------- */
    double *pot = potencias_crear(s);
    double *ref = malloc((size_t)len * sizeof(double));
    double *out = malloc((size_t)len * sizeof(double));
    if (!ref || !out) { fprintf(stderr, "Sin memoria\n"); return 1; }

    potencias_calcular(s, pot);
    f_seq(s, pot, ref);
    imprimir_resultado(s, ref, c.jac);

    /* ---------- calibrar iteraciones ---------- */
    int iters = c.iters;
    if (iters <= 0) {
        double t0 = omp_get_wtime();
        f_seq(s, pot, out);
        double t1 = omp_get_wtime() - t0;
        iters = t1 > 0 ? (int)(0.3 / t1) : 1000;
        if (iters < 1) iters = 1;
        if (iters > 100000) iters = 100000;
    }

    omp_set_dynamic(0);
    omp_set_max_active_levels(1);

    double Ts = medir(f_seq, s, pot, out, iters, c.reps);
    printf("\nTiempos: mediana de %d repeticiones, %d calculos por medida\n", c.reps, iters);
    printf("Tiempo secuencial: %.6f s\n", Ts);
    printf("Chunk de static/dynamic/guided: %d%s\n\n", g_chunk, g_chunk ? "" : " (el de OpenMP por defecto)");
    printf("  %-13s %3s  %-5s  %10s  %8s  %7s  %10s  %6s  %8s\n",
           "version", "P", "ext x int", "T (s)", "Speedup", "Efic.", "Overhead", "Deseq", "Error");

    FILE *csv = abrir_csv(c.csv);
    fila(csv, &c, s, "secuencial", 1, 1, Ts, Ts, 1.0, 0.0);
    printf("\n");

    /* ---------- versiones OpenMP x número de hilos ---------- */
    for (int v = 0; v < NVERS; v++) {
        if (!seleccionada(&c, vers[v].nombre)) continue;
        for (int h = 0; h < c.nh; h++) {
            int p = c.hilos[h];
            omp_set_num_threads(p);

            double Tp = medir(vers[v].f, s, pot, out, iters, c.reps);
            potencias_calcular(s, pot);
            vers[v].f(s, pot, out);
            double err = error_rel_max(ref, out, len);
            double des = medir_carga(vers[v].f, s, pot, out, iters, p, c.verbose);
            fila(csv, &c, s, vers[v].nombre, p, 1, Ts, Tp, des, err);
        }
        printf("\n");
    }

    /* ---------- estudio de paralelismo anidado: p = p_ext x p_int ---------- */
    if (seleccionada(&c, "omp_anidado")) {
    printf("  Paralelismo anidado (externo: %s, interno: %s)\n",
           c.jac ? "ecuaciones" : "variables", c.jac ? "variables" : "monomios");
    omp_set_max_active_levels(2);
    for (int h = 0; h < c.nh; h++) {
        int p = c.hilos[h];
        for (int pe = p; pe >= 1; pe--) {
            if (p % pe) continue;
            g_p_ext = pe; g_p_int = p / pe;

            double Tp = medir(f_ani, s, pot, out, iters, c.reps);
            potencias_calcular(s, pot);
            f_ani(s, pot, out);
            double err = error_rel_max(ref, out, len);
            /* v2: la carga se mide en TODOS los hilos (externos x internos) */
            double des = medir_carga(f_ani, s, pot, out, iters, g_p_ext * g_p_int, c.verbose);
            fila(csv, &c, s, "omp_anidado", g_p_ext, g_p_int, Ts, Tp, des, err);
        }
        printf("\n");
    }
    omp_set_max_active_levels(1);
    }

    if (csv) { fclose(csv); printf("Resultados anadidos a %s\n", c.csv); }
    free(ref); free(out); free(pot);
    sistema_liberar(s);
    return 0;
}