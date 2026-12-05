/* ==================================================================
   GRADIENTE DE UN POLINOMIO MULTIVARIABLE (apartado 2.1.1)
   Se usa la ecuación 0 del sistema: monomios [ini[0], ini[1]).
   Todas las versiones llaman al mismo núcleo derivada_parcial(),
   así solo cambia la forma de repartir el trabajo.

   v4: las versiones de UN punto (secuencial ... anidado) no cambian;
   main las llama una vez por cada punto. Al final del fichero están
   las dos versiones de PUNTOS, que reparten el bucle de puntos.
   ================================================================== */
#include "sistema.h"

int g_p_ext = 1, g_p_int = 1;
int g_chunk = 0;   /* -ch: tamaño de bloque de static/dynamic/guided (0 = el de OpenMP) */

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
/* v3: schedule(runtime) + omp_set_schedule(tipo, g_chunk). El tipo
   sigue fijo en cada versión; el tamaño de bloque se elige con -ch.
   Con -ch 0 (por defecto) se usa el de OpenMP, igual que en v2.    */
static void plan_bucle(const Sistema *s, const double *pot, double *g,
                       omp_sched_t tipo)
{
    const int a = s->ini[0], b = s->ini[1];
    omp_set_schedule(tipo, g_chunk);
    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < s->n; i++) {
        CARGA_INI();
        g[i] = derivada_parcial(s, pot, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

void grad_omp_static(const Sistema *s, const double *pot, double *g)
{
    plan_bucle(s, pot, g, omp_sched_static);
}

void grad_omp_dynamic(const Sistema *s, const double *pot, double *g)
{
    plan_bucle(s, pot, g, omp_sched_dynamic);
}

void grad_omp_guided(const Sistema *s, const double *pot, double *g)
{
    plan_bucle(s, pot, g, omp_sched_guided);
}

/* ----------------------- ANIDADO: g_p_ext x g_p_int --------------- */
/* Nivel externo: variables (g_p_ext hilos), en bloques contiguos.
   Nivel interno: monomios  (g_p_int hilos por cada hilo externo).
   Total de hilos = g_p_ext * g_p_int. Requiere
   omp_set_max_active_levels(2) (lo hace main antes de llamarla).

   v3: cada hilo externo abre UNA sola región interna por cálculo
   (antes, una por variable: n regiones). Su equipo se reparte los
   monomios y cada hilo interno calcula, para sus monomios, las
   derivadas de TODAS las variables del bloque; las sumas parciales
   se combinan con una reduction sobre ese trozo de g.
   La carga se mide en cada hilo interno (id = ext*g_p_int + int).  */
void grad_omp_anidado(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1], n = s->n;
    #pragma omp parallel num_threads(g_p_ext)
    {
        const int ext = omp_get_thread_num(), pe = omp_get_num_threads();
        const int i0 = (int)((long)n * ext / pe);         /* bloque de variables */
        const int i1 = (int)((long)n * (ext + 1) / pe);   /* de este hilo externo */
        const int len = i1 - i0;
        double *acc = g + i0;
        for (int k = 0; k < len; k++) acc[k] = 0.0;

        if (len > 0) {
            #pragma omp parallel num_threads(g_p_int) reduction(+: acc[:len])
            {
                CARGA_INI();
                #pragma omp for nowait
                for (int t = a; t < b; t++)
                    for (int k = 0; k < len; k++)
                        acc[k] += derivada_parcial(s, pot, t, t + 1, i0 + k);
                CARGA_FIN(ext * g_p_int + omp_get_thread_num());
            }
        }
    }
}

/* ======================= VERSIONES DE PUNTOS (v4) ==================
   Reciben las P tablas de potencias (la del punto p en pot + p*T) y
   devuelven los P gradientes seguidos: g[p*n + i] = df/dx_i en p.   */

/* ----------------------- PUNTOS: bucle de puntos ------------------ */
/* Cada hilo calcula el gradiente COMPLETO de los puntos que le tocan.
   Grano grueso: una iteración son n derivadas parciales. No hay
   escrituras compartidas (cada punto tiene su trozo de g) ni más
   sincronización que la barrera final. Todos los puntos cuestan lo
   mismo (mismos monomios), así que vale el reparto estático por
   defecto. Si P < hilos, sobran hilos: P = 1 usa un solo hilo.     */
void grad_omp_puntos(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1], n = s->n;
    const size_t T = potencias_tam(s);
    #pragma omp parallel for
    for (int p = 0; p < s->P; p++) {
        CARGA_INI();
        const double *pp = pot + (size_t)p * T;
        double *gp = g + (size_t)p * n;
        for (int i = 0; i < n; i++)
            gp[i] = derivada_parcial(s, pp, a, b, i);
        CARGA_FIN(omp_get_thread_num());
    }
}

/* ----------------------- ANIDADO: puntos x variables -------------- */
/* Nivel externo: puntos (g_p_ext hilos), en bloques contiguos.
   Nivel interno: variables (g_p_int hilos por cada hilo externo).
   Igual que en el anidado de la v3, cada hilo externo abre UNA sola
   región interna para todo su bloque de puntos. Dentro, para cada
   punto, el equipo se reparte las variables con "omp for nowait":
   cada derivada escribe su propia casilla g[p*n + i], así que no
   hace falta esperar al resto del equipo entre un punto y otro.
   La carga se mide en cada hilo interno (id = ext*g_p_int + int).  */
void grad_omp_anidado_pv(const Sistema *s, const double *pot, double *g)
{
    const int a = s->ini[0], b = s->ini[1], n = s->n, P = s->P;
    const size_t T = potencias_tam(s);
    #pragma omp parallel num_threads(g_p_ext)
    {
        const int ext = omp_get_thread_num(), pe = omp_get_num_threads();
        const int p0 = (int)((long)P * ext / pe);         /* bloque de puntos */
        const int p1 = (int)((long)P * (ext + 1) / pe);   /* de este hilo externo */

        if (p1 > p0) {
            #pragma omp parallel num_threads(g_p_int)
            {
                CARGA_INI();
                for (int p = p0; p < p1; p++) {
                    const double *pp = pot + (size_t)p * T;
                    double *gp = g + (size_t)p * n;
                    #pragma omp for nowait
                    for (int i = 0; i < n; i++)
                        gp[i] = derivada_parcial(s, pp, a, b, i);
                }
                CARGA_FIN(ext * g_p_int + omp_get_thread_num());
            }
        }
    }
}
