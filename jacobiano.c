/* ==================================================================
   MATRIZ JACOBIANA DE UN SISTEMA (apartado 2.1.3)
   J[e*n + j] = d f_e / d x_j      (matriz neq x n contigua)
   Mismo núcleo derivada_parcial() que el gradiente: cada fila del
   Jacobiano es el gradiente de una ecuación.
   ================================================================== */
#include "sistema.h"

#define JAC(e, j) J[(size_t)(e) * s->n + (j)]

/* ----------------------- SECUENCIAL (referencia) ------------------ */
void jac_secuencial(const Sistema *s, const double *pot, double *J)
{
    for (int e = 0; e < s->neq; e++)
        for (int j = 0; j < s->n; j++)
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
}

/* ----------------------- BÁSICO: solo bucle de ecuaciones --------- */
/* Paraleliza únicamente el bucle externo: con pocas ecuaciones hay
   pocas iteraciones que repartir (comparar con collapse).           */
void jac_omp_basico(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for
    for (int e = 0; e < s->neq; e++) {
        CARGA_INI();
        for (int j = 0; j < s->n; j++)
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
        CARGA_FIN(omp_get_thread_num());
    }
}

/* ----------------------- COLLAPSE(2): ecuaciones x variables ------ */
/* neq*n iteraciones independientes, cada una escribe su J[e][j].   */
void jac_omp_collapse(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for collapse(2)
    for (int e = 0; e < s->neq; e++)
        for (int j = 0; j < s->n; j++) {
            CARGA_INI();
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
}

/* ----------------------- SECTIONS: dos mitades de ecuaciones ------ */
void jac_omp_sections(const Sistema *s, const double *pot, double *J)
{
    const int mitad = s->neq / 2;
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            CARGA_INI();
            for (int e = 0; e < mitad; e++)
                for (int j = 0; j < s->n; j++)
                    JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
        #pragma omp section
        {
            CARGA_INI();
            for (int e = mitad; e < s->neq; e++)
                for (int j = 0; j < s->n; j++)
                    JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
    }
}

/* ----------------------- PLANIFICACIONES (sobre collapse) --------- */
void jac_omp_static(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for collapse(2) schedule(static)
    for (int e = 0; e < s->neq; e++)
        for (int j = 0; j < s->n; j++) {
            CARGA_INI();
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
}

void jac_omp_dynamic(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int e = 0; e < s->neq; e++)
        for (int j = 0; j < s->n; j++) {
            CARGA_INI();
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
}

void jac_omp_guided(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for collapse(2) schedule(guided)
    for (int e = 0; e < s->neq; e++)
        for (int j = 0; j < s->n; j++) {
            CARGA_INI();
            JAC(e, j) = derivada_parcial(s, pot, s->ini[e], s->ini[e + 1], j);
            CARGA_FIN(omp_get_thread_num());
        }
}

/* ----------------------- ANIDADO: ecuaciones x variables ---------- */
/* Externo: ecuaciones (g_p_ext hilos). Interno: variables (g_p_int).
   Se crea UNA región interna por ecuación (no una por elemento),
   para que cada región tenga trabajo suficiente.
   v2: la carga se mide en cada hilo INTERNO (id = ext*g_p_int + int). */
void jac_omp_anidado(const Sistema *s, const double *pot, double *J)
{
    #pragma omp parallel for num_threads(g_p_ext)
    for (int e = 0; e < s->neq; e++) {
        const int ext = omp_get_thread_num();
        const int a = s->ini[e], b = s->ini[e + 1];
        #pragma omp parallel num_threads(g_p_int)
        {
            CARGA_INI();
            #pragma omp for nowait
            for (int j = 0; j < s->n; j++)
                JAC(e, j) = derivada_parcial(s, pot, a, b, j);
            CARGA_FIN(ext * g_p_int + omp_get_thread_num());
        }
    }
}
