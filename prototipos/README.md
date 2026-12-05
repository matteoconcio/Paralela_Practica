# Prototipo: gradiente evaluado en varios puntos

Primera implementación (noviembre 2026), anterior al código principal del
repositorio. **No se usa como versión principal**: se guarda como referencia
porque contiene ideas previstas para versiones futuras.

| Fichero | Qué es |
| --- | --- |
| `gradiente_omp.c` | Gradiente de N variables y M monomios evaluado en P puntos a la vez. Secuencial + 5 versiones OpenMP: `puntos`, `variables`, `collapse`, `anidado_pv` (puntos × variables) y `anidado_vm` (variables × monomios) |
| `pruebas_omp.sh` | Batería de pruebas de este prototipo (escalabilidad, anidado y planificación), con un máximo de 12 hilos |

## Por qué no sustituye al código principal

Comparando solo el cálculo, en secuencial y con el mismo problema
(300 variables, 2000 monomios, unos 1500 monomios por derivada), el prototipo
tarda **0,91 s** por gradiente y el código principal **0,14 s**: unas
6 veces más lento. La medida se hizo fuera de `luna`, con un solo hilo.

La diferencia está en cómo se calculan las potencias:

- **Código principal:** precalcula una tabla con x¹, x², x³ de cada variable
  y cada factor del monomio es una lectura de esa tabla, sin condiciones.
- **Prototipo:** en cada variable comprueba `if (e[v] > 0)` y multiplica en
  un bucle. Con exponentes aleatorios, el procesador falla mucho al predecir
  esos saltos.

## Qué se reutilizará

- **Evaluar en P puntos a la vez** (mejora B3, prevista para v4): da el bucle
  de puntos, de grano grueso, y el anidado puntos × variables que pide el
  enunciado ("variables vs. monomios/puntos").
- **Collapse sin `atomic`** (mejora B4): al fusionar puntos × variables, cada
  iteración escribe en su propia casilla del resultado.
- **`schedule(runtime)`**: la planificación se elige al ejecutar, sin duplicar
  funciones.

Esas ideas se aplicarán sobre la tabla de potencias del código principal, no
con el cálculo de este prototipo.

## Compilar y ejecutar

```bash
cd prototipos
gcc -O2 -fopenmp -o gradiente gradiente_omp.c -lm
./gradiente -n 50 -m 100 -p 1000 -t 4      # rendimiento con función aleatoria
./gradiente -K -t 4                         # función y puntos por teclado
./pruebas_omp.sh                            # batería completa (máx. 12 hilos)
```
