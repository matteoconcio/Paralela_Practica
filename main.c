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
     -o f.txt     guarda en un fichero el resultado completo (gradiente
                  en cada punto o matriz Jacobiana), con 17 cifras
     -c f.txt     fichero donde se guarda el resultado (por defecto
                  guardados/grad_<huella>.txt o guardados/jac_<huella>.txt)
   El resultado se guarda SIEMPRE. Si ya está guardado el de la MISMA
   función y los MISMOS puntos, se lee del fichero y no se recalcula.
     -v           muestra la carga detallada por hilo
   ================================================================== */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "sistema.h"

#define TOL 1e-9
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
    const char *salida;      /* -o: fichero con el resultado completo */
    const char *cache;       /* -c: fichero del resultado guardado (por
                                defecto, en guardados/ con la huella)  */
    const char *sel;         /* -V: versiones elegidas (NULL = todas) */
} Config;

/* ---------------------------------------------------------------- */
static void uso(void)
{
    fprintf(stderr,
        "Uso: ./pp grad (-f fichero | -r N M)      [opciones]\n"
        "     ./pp jac  (-f fichero | -r N NEQ K)  [opciones]\n"
        "Opciones: -p 1,2,4,6,8,12  -P 1  -V omp_basico,...  -ch 0  -R 5  -it 0  -d 0.5  -s 1\n"
        "          -csv res.csv  -o resultado.txt  -c cache.txt  -v\n");
    exit(1);
}

static Config leer_args(int argc, char **argv)
{
    Config c = {0};
    c.densidad = 0.5; c.semilla = 1; c.reps = 5; c.iters = 0; c.P = 1;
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
        else if (!strcmp(argv[a], "-o")   && a + 1 < argc) c.salida   = argv[++a];
        else if (!strcmp(argv[a], "-c")   && a + 1 < argc) c.cache    = argv[++a];
        else if (!strcmp(argv[a], "-V")   && a + 1 < argc) c.sel      = argv[++a];
        else if (!strcmp(argv[a], "-ch")  && a + 1 < argc) g_chunk    = atoi(argv[++a]);
        else if (!strcmp(argv[a], "-P")   && a + 1 < argc) { c.P = atoi(argv[++a]); c.P_dado = 1; }
        else if (!strcmp(argv[a], "-v")) c.verbose = 1;
        else uso();
    }
    if (!c.fichero && c.n <= 0) uso();
    if (c.P < 1) { fprintf(stderr, "-P debe ser >= 1\n"); uso(); }
    if (c.jac && c.P > 1) {
        fprintf(stderr, "El modo jac evalua un solo punto (-P 1).\n"); exit(1);
    }
    if (c.sel && strcmp(c.sel, "all")) {               /* nombres válidos en -V */
        static const char *ok[] = {"omp_basico", "omp_collapse", "omp_sections", "omp_static",
                                   "omp_dynamic", "omp_guided", "omp_anidado",
                                   "omp_puntos", "omp_anidado_pv"};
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
           ver, p, p_ext, p_int, Tp, sp, ef, ovh, deseq, err, err < TOL ? "OK" : "FALLO");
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

/* ---------------- GUARDAR Y REUTILIZAR EL RESULTADO ----------------
   Huella de la función y de los puntos (FNV-1a de 64 bits sobre todos
   sus datos). Si cambia un coeficiente, un exponente o un punto, la
   huella cambia y el resultado guardado deja de valer.               */
static unsigned long long huella_datos(unsigned long long h, const void *d, size_t len)
{
    const unsigned char *b = d;
    for (size_t i = 0; i < len; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static unsigned long long huella(const Sistema *s, int jac)
{
    unsigned long long h = 14695981039346656037ULL;
    int cab[5] = {jac, s->n, s->neq, s->M, s->P};
    h = huella_datos(h, cab, sizeof cab);
    h = huella_datos(h, s->ini,  (size_t)(s->neq + 1) * sizeof(int));
    h = huella_datos(h, s->coef, (size_t)s->M * sizeof(double));
    h = huella_datos(h, s->expo, (size_t)s->M * s->n * sizeof(int));
    h = huella_datos(h, s->x,    (size_t)s->P * s->n * sizeof(double));
    return h;
}

/* Guarda el resultado completo (no solo lo que cabe en pantalla).
   Línea 'huella', y después: gradiente, por cada punto una línea 'x'
   con el punto y una 'g' con el gradiente; Jacobiano, la línea 'x' y
   una línea 'j' por ecuación. 17 cifras: un double se lee igual.    */
static int guardar_resultado(const char *ruta, const Sistema *s,
                             const double *r, int jac)
{
    FILE *f = fopen(ruta, "w");
    if (!f) { perror(ruta); return 0; }
    if (!jac) fprintf(f, "# gradiente: %d variables, %d monomios, %d puntos\n", s->n, s->M, s->P);
    else      fprintf(f, "# jacobiano: %d ecuaciones x %d variables\n", s->neq, s->n);
    fprintf(f, "huella %016llx\n", huella(s, jac));
    for (int p = 0; p < s->P; p++) {
        fprintf(f, "x");
        for (int i = 0; i < s->n; i++) fprintf(f, " %.17g", s->x[(size_t)p * s->n + i]);
        fprintf(f, "\n");
        const int filas = jac ? s->neq : 1;
        for (int e = 0; e < filas; e++) {
            const double *fila = r + ((size_t)p * filas + e) * s->n;
            fprintf(f, "%c", jac ? 'j' : 'g');
            for (int i = 0; i < s->n; i++) fprintf(f, " %.17g", fila[i]);
            fprintf(f, "\n");
        }
    }
    fclose(f);
    return 1;
}

/* Lee un resultado guardado. Devuelve 1 solo si el fichero existe,
   su huella es la de esta función y estos puntos, y trae los 'len'
   valores; en cualquier otro caso devuelve 0 y hay que calcular.   */
static int leer_resultado(const char *ruta, const Sistema *s,
                          double *r, int len, int jac)
{
    FILE *f = fopen(ruta, "r");
    if (!f) return 0;
    char linea[64];
    unsigned long long h = 0;
    int ok = 0, k = 0, c;
    while (fscanf(f, "%63s", linea) == 1) {
        if (linea[0] == '#') { while ((c = fgetc(f)) != '\n' && c != EOF); continue; }
        if (!strcmp(linea, "huella")) {
            ok = fscanf(f, "%llx", &h) == 1 && h == huella(s, jac);
            if (!ok) break;
        } else if (!strcmp(linea, "x")) {
            while ((c = fgetc(f)) != '\n' && c != EOF);      /* el punto ya está en s */
        } else if (ok && (linea[0] == 'g' || linea[0] == 'j') && linea[1] == '\0') {
            for (int i = 0; i < s->n; i++)
                if (k >= len || fscanf(f, "%lf", &r[k++]) != 1) { ok = 0; break; }
            if (!ok) break;
        } else { ok = 0; break; }
    }
    fclose(f);
    return ok && k == len;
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
    double *out = malloc((size_t)len * sizeof(double));
    if (!out) { fprintf(stderr, "Sin memoria\n"); return 1; }
    /* ref apunta al resultado guardado en memoria dentro de s (s->res):
       se rellena una sola vez, desde el fichero o calculándolo.       */
    const double *ref = resultado_memoria(s);

    /* El resultado se guarda siempre. Si el de esta función y estos
       puntos ya está guardado (misma huella), se lee del fichero y no se
       calcula otra vez; si no, se calcula y se guarda. Por defecto el
       fichero va en guardados/ y su nombre lleva la huella, así cada
       función tiene el suyo. Las medidas de tiempo de después calculan
       igualmente, porque lo que miden es el cálculo.                  */
    char ruta_def[64];
    const char *ruta = c.cache;
    if (!ruta) {
        mkdir("guardados", 0755);                 /* si ya existe, no pasa nada */
        snprintf(ruta_def, sizeof ruta_def, "guardados/%s_%016llx.txt",
                 c.jac ? "jac" : "grad", huella(s, c.jac));
        ruta = ruta_def;
    }
    potencias_calcular(s, pot);                   /* la usan también las medidas */
    double t0 = omp_get_wtime();
    if (leer_resultado(ruta, s, resultado_memoria(s), len, c.jac)) {
        resultado_cargar(s);
        double tl = omp_get_wtime() - t0;
        imprimir_resultado(s, ref, c.jac);
        printf("\nResultado leido de %s en %.3f ms: no se recalcula.\n", ruta, tl * 1e3);
    } else {
        resultado_todo(s, pot);                   /* lo calcula y lo deja en memoria */
        double tc = omp_get_wtime() - t0;
        imprimir_resultado(s, ref, c.jac);
        if (guardar_resultado(ruta, s, ref, c.jac))
            printf("\nResultado calculado en %.3f ms y guardado en %s\n", tc * 1e3, ruta);
    }
    if (c.salida && guardar_resultado(c.salida, s, ref, c.jac))
        printf("Resultado completo guardado en %s\n", c.salida);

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

    if (csv) { fclose(csv); printf("Resultados anadidos a %s\n", c.csv); }
    printf("Resultado en memoria: %ld punto(s) calculado(s) y %ld lectura(s) sin recalcular.\n",
           s->calculados, s->reutilizados);
    free(out); free(pot);
    sistema_liberar(s);
    return 0;
}