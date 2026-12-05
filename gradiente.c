/* ==================================================================
   GRADIENTE DE UN POLINOMIO MULTIVARIABLE (apartado 2.1.1)
   Se usa la ecuación 0 del sistema: monomios [ini[0], ini[1]).
   Todas las versiones llaman al mismo núcleo derivada_parcial(),
   así solo cambia la forma de repartir el trabajo.
   ================================================================== */
#include "sistema.h"

int g_p_ext = 1, g_p_int = 1;

/* ----------------------- SECUENCIAL (referencia) ------------------ */
void grad_secuencial(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    for (int i = 0; i < s->n; i++)
        g[i] = derivada_parcial(s, pot, a, b, i);
}

/* ----------------------- BÁSICO: bucle de variables --------------- */
/* Cada iteración i es una derivada parcial independiente: no hay
   dependencias ni escrituras compartidas (cada hilo escribe su g[i]). */
void grad_omp_basico(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    #pragma omp parallel for
    for (int i = 0; i < s->n; i++) {
        CARGA_INI();
        g[i] = derivada_parcial(s, pot, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

/* ----------------------- COLLAPSE(2): variables x monomios -------- */
/* Espacio de n*m iteraciones. Varias iteraciones acumulan sobre el
   mismo g[i].
   v3: en lugar de un atomic en cada suma, reduction sobre el array:
   cada hilo suma en su propia copia de g y OpenMP las combina al
   cerrar la región. La carga se mide una vez por hilo ("nowait"
   para que apunte su cálculo antes de esperar a los demás).        */
void grad_omp_collapse(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1], n = s->n;
    for (int i = 0; i < n; i++) g[i] = 0.0;

    #pragma omp parallel reduction(+: g[:n])
    {
        CARGA_INI();
        #pragma omp for collapse(2) nowait
        for (int i = 0; i < n; i++)
            for (int t = a; t < b; t++)
                g[i] += derivada_parcial(s, pot, t, t + 1, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

/* ----------------------- SECTIONS: dos mitades -------------------- */
/* Número de secciones fijo (2): como mucho trabajan 2 hilos aunque
   se pidan más. Se incluye para compararlo con los bucles.          */
void grad_omp_sections(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1], mitad = s->n / 2;
    #pragma omp parallel sections
    {
        #pragma omp section
        {
            CARGA_INI();
            for (int i = 0; i < mitad; i++) g[i] = derivada_parcial(s, pot, a, b, i);
            CARGA_FIN(omp_get_thread_num());
        }
        #pragma omp section
        {
            CARGA_INI();
            for (int i = mitad; i < s->n; i++) g[i] = derivada_parcial(s, pot, a, b, i);
            CARGA_FIN(omp_get_thread_num());
        }
    }
}

/* ----------------------- PLANIFICACIONES -------------------------- */
void grad_omp_static(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < s->n; i++) {
        CARGA_INI();
        g[i] = derivada_parcial(s, pot, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

void grad_omp_dynamic(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < s->n; i++) {
        CARGA_INI();
        g[i] = derivada_parcial(s, pot, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

void grad_omp_guided(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    #pragma omp parallel for schedule(guided)
    for (int i = 0; i < s->n; i++) {
        CARGA_INI();
        g[i] = derivada_parcial(s, pot, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

/* ----------------------- ANIDADO: g_p_ext x g_p_int --------------- */
/* Nivel externo: variables (g_p_ext hilos).
   Nivel interno: monomios  (g_p_int hilos por cada hilo externo).
   Total de hilos = g_p_ext * g_p_int. Requiere
   omp_set_max_active_levels(2) (lo hace main antes de llamarla).
   v2: la carga se mide en cada hilo INTERNO (id = ext*g_p_int + int).
   "nowait" hace que cada hilo apunte su tiempo de cálculo antes de
   esperar a los demás; la suma (reduction) se hace al cerrar la región. */
void grad_omp_anidado(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1];
    #pragma omp parallel for num_threads(g_p_ext)
    for (int i = 0; i < s->n; i++) {
        const int ext = omp_get_thread_num();
        double acum = 0.0;
        #pragma omp parallel num_threads(g_p_int) reduction(+:acum)
        {
            CARGA_INI();
            #pragma omp for nowait
            for (int t = a; t < b; t++)
                acum += derivada_parcial(s, pot, t, t + 1, i);
            CARGA_FIN(ext * g_p_int + omp_get_thread_num());
        }
        g[i] = acum;
    }
}
