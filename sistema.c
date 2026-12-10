#include <stdio.h>
#include <stdlib.h>
#include <ctype.h>
#include <string.h>
#include <math.h>
#include "sistema.h"

CargaHilo g_carga[MAX_HILOS];
int g_medir = 0;

void carga_reset(void)
{
    for (int h = 0; h < MAX_HILOS; h++) { g_carga[h].t = 0.0; g_carga[h].it = 0; }
}

static void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes);
    if (!p) { fprintf(stderr, "Sin memoria (%zu bytes)\n", bytes); exit(1); }
    return p;
}

/* ============================ CREACIÓN ============================ */
Sistema *sistema_crear(int n, int neq, int M)
{
    Sistema *s = xmalloc(sizeof *s);
    s->n = n; s->neq = neq; s->M = M; s->maxe = 0; s->P = 1;
    s->ini  = xmalloc((size_t)(neq + 1) * sizeof(int));
    s->coef = xmalloc((size_t)M * sizeof(double));
    s->expo = xmalloc((size_t)M * n * sizeof(int));
    s->x    = xmalloc((size_t)n * sizeof(double));
    s->res = NULL; s->hecho = NULL; s->calculados = s->reutilizados = 0;
    return s;
}

void sistema_liberar(Sistema *s)
{
    if (!s) return;
    free(s->ini); free(s->coef); free(s->expo); free(s->x);
    free(s->res); free(s->hecho); free(s);
}

static void calcular_maxe(Sistema *s)
{
    s->maxe = 0;
    for (size_t q = 0; q < (size_t)s->M * s->n; q++)
        if (s->expo[q] > s->maxe) s->maxe = s->expo[q];
}

/* ====================== LECTURA DESDE FICHERO ======================
   Formato (las líneas que empiezan por # son comentarios):
       n neq
       k1                      <- nº de monomios de la ecuación 1
       coef e1 e2 ... en       <- k1 líneas
       k2
       ...
       x1 x2 ... xn            <- punto de evaluación
       x1 x2 ... xn            <- (v4, opcional) más puntos, uno por línea */
static int leer_token(FILE *f, char *buf, size_t tam)
{
    int c;
    for (;;) {
        c = fgetc(f);
        if (c == EOF) return 0;
        if (c == '#') { while ((c = fgetc(f)) != EOF && c != '\n') ; continue; }
        if (!isspace(c)) break;
    }
    size_t k = 0;
    do {
        if (k + 1 < tam) buf[k++] = (char)c;
        c = fgetc(f);
    } while (c != EOF && !isspace(c) && c != '#');
    if (c == '#') ungetc(c, f);
    buf[k] = '\0';
    return 1;
}

static double leer_num(FILE *f, const char *que)
{
    char b[64], *fin;
    if (!leer_token(f, b, sizeof b)) {
        fprintf(stderr, "Fichero incompleto: falta %s\n", que); exit(1);
    }
    double v = strtod(b, &fin);
    if (*fin) { fprintf(stderr, "Valor no numerico '%s' (%s)\n", b, que); exit(1); }
    return v;
}

Sistema *sistema_leer(const char *fichero)
{
    FILE *f = fopen(fichero, "r");
    if (!f) { perror(fichero); exit(1); }

    int n = (int)leer_num(f, "n"), neq = (int)leer_num(f, "neq");
    if (n < 1 || neq < 1) { fprintf(stderr, "n y neq deben ser >= 1\n"); exit(1); }

    int cap = 16, M = 0;
    int    *ini  = xmalloc((size_t)(neq + 1) * sizeof(int));
    double *coef = xmalloc((size_t)cap * sizeof(double));
    int    *expo = xmalloc((size_t)cap * n * sizeof(int));

    ini[0] = 0;
    for (int e = 0; e < neq; e++) {
        int k = (int)leer_num(f, "numero de monomios");
        if (k < 0) { fprintf(stderr, "k negativo\n"); exit(1); }
        for (int t = 0; t < k; t++) {
            if (M == cap) {
                cap *= 2;
                coef = realloc(coef, (size_t)cap * sizeof(double));
                expo = realloc(expo, (size_t)cap * n * sizeof(int));
                if (!coef || !expo) { fprintf(stderr, "Sin memoria\n"); exit(1); }
            }
            coef[M] = leer_num(f, "coeficiente");
            for (int v = 0; v < n; v++) {
                int ex = (int)leer_num(f, "exponente");
                if (ex < 0) { fprintf(stderr, "Exponente negativo\n"); exit(1); }
                expo[(size_t)M * n + v] = ex;
            }
            M++;
        }
        ini[e + 1] = M;
    }

    Sistema *s = xmalloc(sizeof *s);
    s->n = n; s->neq = neq; s->M = M; s->P = 1;
    s->ini = ini; s->coef = coef; s->expo = expo;
    s->x = xmalloc((size_t)n * sizeof(double));
    for (int v = 0; v < n; v++) s->x[v] = leer_num(f, "coordenada del punto");

    /* v4: puntos adicionales hasta el final del fichero (n números cada uno) */
    char b[64];
    int v = 0;                                          /* coordenada que toca leer */
    while (leer_token(f, b, sizeof b)) {
        if (v == 0) {                                   /* empieza un punto nuevo */
            s->x = realloc(s->x, (size_t)(s->P + 1) * n * sizeof(double));
            if (!s->x) { fprintf(stderr, "Sin memoria\n"); exit(1); }
        }
        char *fin;
        s->x[(size_t)s->P * n + v] = strtod(b, &fin);
        if (*fin) { fprintf(stderr, "Valor no numerico '%s' (punto %d)\n", b, s->P + 1); exit(1); }
        if (++v == n) { v = 0; s->P++; }
    }
    if (v != 0) { fprintf(stderr, "El punto %d esta incompleto (%d de %d coordenadas)\n",
                          s->P + 1, v, n); exit(1); }
    fclose(f);
    calcular_maxe(s);
    return s;
}

/* ====================== GENERACIÓN ALEATORIA =======================
   neq ecuaciones de k monomios. Cada exponente es 0 con probabilidad
   (1 - densidad) y 1..3 con probabilidad densidad -> polinomios
   dispersos y carga irregular. Coeficientes enteros en [-9,9] \ {0},
   punto en [0.5, 1.5] para evitar desbordamientos.                  */
Sistema *sistema_aleatorio(int n, int neq, int k, double densidad, unsigned semilla)
{
    srand(semilla);
    Sistema *s = sistema_crear(n, neq, neq * k);
    for (int e = 0; e <= neq; e++) s->ini[e] = e * k;
    for (int t = 0; t < s->M; t++) {
        s->coef[t] = (double)((1 + rand() % 9) * (rand() % 2 ? 1 : -1));
        for (int v = 0; v < n; v++)
            s->expo[(size_t)t * n + v] =
                (rand() / (RAND_MAX + 1.0) < densidad) ? 1 + rand() % 3 : 0;
    }
    for (int v = 0; v < n; v++) s->x[v] = 0.5 + rand() / (double)RAND_MAX;
    calcular_maxe(s);
    return s;
}

/* ====================== PUNTOS DE EVALUACIÓN (v4) ==================
   Deja la función con P puntos. Si ya tiene P o más, se quedan los P
   primeros. Si faltan, se generan con rand() en [0.5, 1.5], igual que
   el punto de sistema_aleatorio(): así el punto 0 es siempre el de
   la v3 y con la misma semilla salen siempre los mismos puntos.     */
void sistema_puntos(Sistema *s, int P)
{
    if (P < 1) P = 1;
    if (P > s->P) {
        s->x = realloc(s->x, (size_t)P * s->n * sizeof(double));
        if (!s->x) { fprintf(stderr, "Sin memoria\n"); exit(1); }
        for (size_t q = (size_t)s->P * s->n; q < (size_t)P * s->n; q++)
            s->x[q] = 0.5 + rand() / (double)RAND_MAX;
    }
    s->P = P;
    /* los puntos han cambiado: lo guardado en memoria ya no vale */
    free(s->res); free(s->hecho); s->res = NULL; s->hecho = NULL;
}

/* ================ RESULTADO GUARDADO EN MEMORIA ===================
   El gradiente (o Jacobiano) de cada punto se calcula una sola vez y
   se guarda en s->res; s->hecho[p] indica si el del punto p ya está.
   Cualquier uso posterior (mostrarlo, guardarlo en fichero, comprobar
   las versiones paralelas) lo lee de memoria sin volver a calcularlo.
   Las medidas de tiempo no pasan por aquí: miden el cálculo.        */
double *resultado_memoria(Sistema *s)
{
    if (!s->res) {
        s->res   = xmalloc((size_t)s->P * s->neq * s->n * sizeof(double));
        s->hecho = calloc((size_t)s->P, 1);
        if (!s->hecho) { fprintf(stderr, "Sin memoria\n"); exit(1); }
    }
    return s->res;
}

const double *resultado_punto(Sistema *s, const double *pot, int p)
{
    const size_t paso = (size_t)s->neq * s->n;
    double *r = resultado_memoria(s) + (size_t)p * paso;
    if (s->hecho[p]) { s->reutilizados++; return r; }
    const double *pp = pot + (size_t)p * potencias_tam(s);   /* tabla del punto p */
    for (int e = 0; e < s->neq; e++)          /* con neq = 1, el gradiente */
        for (int j = 0; j < s->n; j++)
            r[(size_t)e * s->n + j] = derivada_parcial(s, pp, s->ini[e], s->ini[e + 1], j);
    s->hecho[p] = 1;
    s->calculados++;
    return r;
}

const double *resultado_todo(Sistema *s, const double *pot)
{
    for (int p = 0; p < s->P; p++) resultado_punto(s, pot, p);
    return s->res;
}

void resultado_cargar(Sistema *s)
{
    resultado_memoria(s);
    for (int p = 0; p < s->P; p++) s->hecho[p] = 1;
}

/* ====================== POTENCIAS DE LOS PUNTOS ==================== */
double *potencias_crear(const Sistema *s)
{
    return xmalloc((size_t)s->P * potencias_tam(s) * sizeof(double));
}

/* v4: una tabla por punto (con P = 1 hace exactamente lo de la v3) */
void potencias_calcular(const Sistema *s, double *pot)
{
    const int S = s->maxe + 1;
    for (int p = 0; p < s->P; p++) {
        const double *x = s->x + (size_t)p * s->n;
        double *t = pot + (size_t)p * potencias_tam(s);
        for (int v = 0; v < s->n; v++) {
            t[v * S] = 1.0;
            for (int e = 1; e < S; e++) t[v * S + e] = t[v * S + e - 1] * x[v];
        }
    }
}

/* ====================== VERIFICACIÓN =============================== */
double error_rel_max(const double *ref, const double *v, int len)
{
    double dif = 0.0, escala = 0.0;
    for (int i = 0; i < len; i++) {
        double d = fabs(ref[i] - v[i]);
        if (d > dif) dif = d;
        if (fabs(ref[i]) > escala) escala = fabs(ref[i]);
    }
    return escala > 0.0 ? dif / escala : dif;
}

/* ====================== IMPRESIÓN SIMBÓLICA ======================== */
static void imprimir_var(int v, int n)
{
    if (n <= 3) putchar("xyz"[v]);
    else        printf("x%d", v + 1);
}

/* Imprime c·∏ x_v^e_v. Si i >= 0, el exponente de x_i se reduce en 1
   (es el término ya derivado).                                      */
static void imprimir_termino(double c, const int *e, int n, int i, int primero)
{
    if (primero) { if (c < 0) printf("-"); }
    else         printf(c < 0 ? " - " : " + ");

    double a = fabs(c);
    int hay_var = 0;
    for (int v = 0; v < n; v++) if (e[v] - (v == i) > 0) hay_var = 1;

    int escrito = 0;
    if (a != 1.0 || !hay_var) { printf("%g", a); escrito = 1; }
    for (int v = 0; v < n; v++) {
        int ev = e[v] - (v == i);
        if (ev > 0) {
            if (escrito) putchar('*');
            imprimir_var(v, n);
            if (ev > 1) printf("^%d", ev);
            escrito = 1;
        }
    }
}

static void imprimir_nombre_f(const Sistema *s, int eq)
{
    if (s->neq == 1) printf("f");
    else             printf("f%d", eq + 1);
}

void imprimir_sistema(const Sistema *s)
{
    for (int eq = 0; eq < s->neq; eq++) {
        imprimir_nombre_f(s, eq);
        printf(" = ");
        int primero = 1;
        for (int t = s->ini[eq]; t < s->ini[eq + 1]; t++) {
            if (s->coef[t] == 0.0) continue;
            imprimir_termino(s->coef[t], s->expo + (size_t)t * s->n, s->n, -1, primero);
            primero = 0;
        }
        if (primero) printf("0");
        printf("\n");
    }
}

/* Expresión simbólica de d f_eq / d x_i: se recorren los monomios,
   se descartan los que no contienen x_i, se aplica c·e·x_i^(e-1) y se
   agrupan los términos semejantes (2 + 2 -> 4).                     */
static void imprimir_derivada_expr(const Sistema *s, int eq, int i)
{
    const int n = s->n, k = s->ini[eq + 1] - s->ini[eq];
    double *c  = xmalloc((size_t)(k > 0 ? k : 1) * sizeof(double));
    int    *ex = xmalloc((size_t)(k > 0 ? k : 1) * n * sizeof(int));
    int nt = 0;

    for (int t = s->ini[eq]; t < s->ini[eq + 1]; t++) {
        const int *e = s->expo + (size_t)t * n;
        if (e[i] == 0) continue;                       /* derivada nula */
        int *d = ex + (size_t)nt * n;
        for (int v = 0; v < n; v++) d[v] = e[v] - (v == i);
        int j;
        for (j = 0; j < nt; j++)                       /* ¿término semejante? */
            if (!memcmp(ex + (size_t)j * n, d, n * sizeof(int))) break;
        if (j < nt) c[j] += s->coef[t] * e[i];
        else        c[nt++] = s->coef[t] * e[i];
    }

    int primero = 1;
    for (int j = 0; j < nt; j++) {
        if (c[j] == 0.0) continue;
        imprimir_termino(c[j], ex + (size_t)j * n, n, -1, primero);
        primero = 0;
    }
    if (primero) printf("0");
    free(c); free(ex);
}

void imprimir_derivadas(const Sistema *s)
{
    printf("\nPASO 1. Derivadas parciales\n");
    for (int eq = 0; eq < s->neq; eq++)
        for (int i = 0; i < s->n; i++) {
            printf("  d"); imprimir_nombre_f(s, eq);
            printf("/d"); imprimir_var(i, s->n);
            printf(" = ");
            imprimir_derivada_expr(s, eq, i);
            printf("\n");
        }

    if (s->neq == 1) {
        printf("\nPASO 2. Gradiente\n  grad f = (");
        for (int i = 0; i < s->n; i++) {
            imprimir_derivada_expr(s, 0, i);
            if (i < s->n - 1) printf(", ");
        }
        printf(")\n");
    } else {
        printf("\nPASO 2. Matriz Jacobiana (fila = ecuacion, columna = variable)\n");
        for (int eq = 0; eq < s->neq; eq++) {
            printf("  [ ");
            for (int i = 0; i < s->n; i++) {
                imprimir_derivada_expr(s, eq, i);
                if (i < s->n - 1) printf(" | ");
            }
            printf(" ]\n");
        }
    }
}