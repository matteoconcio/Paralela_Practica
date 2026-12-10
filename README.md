# Práctica final PP — Gradiente con OpenMP

Cálculo del gradiente de una función polinómica de N variables y M monomios
(apartado 2.1.1) y de la matriz Jacobiana de un sistema (apartado 2.1.3),
en versión secuencial y en varias versiones paralelas con OpenMP.

## Compilar

```bash
make            # genera el ejecutable ./pp  (gcc -O2 -fopenmp)
make prueba     # comprueba los dos ejemplos del enunciado
make clean
```

## Ejecutar

```bash
./pp grad -f ejemplo.txt                 # gradiente de una función leída de fichero
./pp grad -r 200 1000                    # función aleatoria: 200 variables, 1000 monomios
./pp grad -r 50 200 -P 120               # la misma clase de función, evaluada en 120 puntos
./pp jac  -f sistema_ejemplo.txt         # Jacobiano de un sistema leído de fichero
./pp jac  -r 100 10 500                  # sistema aleatorio: 10 ecuaciones de 500 monomios
./pp grad -f ejemplo.txt -o grad.txt     # además guarda el gradiente completo en grad.txt
./pp grad -f ejemplo.txt -c grad.txt     # el resultado se guarda en grad.txt en vez de en guardados/
```

Con `-o` el resultado de la versión secuencial (la referencia, con la que se
comparan todas las paralelas) se guarda entero en un fichero de texto: el
gradiente de cada punto (líneas `x` y `g`) o la matriz Jacobiana (líneas `j`,
una por ecuación). En pantalla solo se muestran las primeras componentes.

**El resultado se guarda siempre.** El programa calcula una huella de la
función y de los puntos (coeficientes, exponentes y coordenadas) y guarda el
resultado en `guardados/grad_<huella>.txt` o `guardados/jac_<huella>.txt`, o
en el fichero que se indique con `-c`. Si ese fichero ya tiene el resultado de
la misma función y los mismos puntos, lo lee y no lo calcula otra vez; si no
existe, es de otra función o está incompleto, lo calcula y lo guarda. Las
versiones paralelas se comprueban contra ese resultado. Las medidas de tiempo
siguen calculando, porque lo que miden es el cálculo. Para obligar a
recalcularlo todo, basta con borrar la carpeta `guardados/`.

**El resultado también se guarda en memoria.** Dentro de una ejecución, el
gradiente (o Jacobiano) de cada punto se guarda en la propia estructura de la
función (`s->res`, con `s->hecho[p]` para saber qué puntos ya están). La
función `resultado_punto()` lo calcula la primera vez que se pide y las
siguientes lo devuelve sin calcular: mostrarlo, guardarlo en fichero y
comprobar cada versión paralela lo leen de memoria. Al terminar, el programa
dice cuántos puntos calculó y cuántas veces los reutilizó. Si cambian los
puntos, lo guardado se descarta.

| Opción | Significado | Por defecto |
| --- | --- | --- |
| `-p 1,2,4` | Lista de números de hilos | `1,2,4,6,8,12` |
| `-P 120` | Número de puntos donde se evalúa el gradiente (solo `grad`). El primero es el de siempre y los que falten se generan con la semilla; con `-f` y sin `-P` se usan los puntos del fichero | `1` |
| `-V omp_basico,omp_anidado` | Versiones que se ejecutan (la secuencial siempre se ejecuta) | todas |
| `-ch 4` | Tamaño de bloque (chunk) de `omp_static`, `omp_dynamic` y `omp_guided` (0 = el de OpenMP) | 0 |
| `-R 5` | Repeticiones por medida (se toma la mediana) | 5 |
| `-it 0` | Cálculos por medida (0 = automático, unos 0,3 s en secuencial) | 0 |
| `-d 0.5` | Densidad de exponentes no nulos (modo aleatorio) | 0.5 |
| `-s 1` | Semilla (modo aleatorio) | 1 |
| `-csv f.csv` | Añade los resultados a un CSV | — |
| `-o f.txt` | Guarda el resultado completo (gradiente en cada punto o matriz Jacobiana) con 17 cifras | — |
| `-c f.txt` | Fichero donde se guarda (y de donde se reutiliza) el resultado | `guardados/<tipo>_<huella>.txt` |
| `-v` | Muestra la carga de cada hilo | — |

Versiones: `omp_basico`, `omp_collapse`, `omp_sections`, `omp_static`,
`omp_dynamic`, `omp_guided` y `omp_anidado` (variables × monomios: prueba
todos los repartos externo × interno de cada número de hilos). Con varios
puntos, estas versiones los recorren de uno en uno y reparten dentro de cada
punto como con uno solo.

Desde v4 hay dos versiones más, que reparten los puntos y solo se ejecutan
con `-P` mayor que 1 (o si se piden en `-V`):

- `omp_puntos`: cada hilo calcula el gradiente completo de un bloque de puntos.
- `omp_anidado_pv`: anidado puntos × variables (externo: bloques de puntos;
  interno: las variables de cada punto), con todos los repartos.

Sin `-P` la salida es la misma que en v3; el CSV lleva al final la columna
`puntos`.

Para cada versión el programa muestra el tiempo, el speedup, la eficiencia,
el overhead (p·Tp − Ts), el desequilibrio de carga (máximo / media) y el error
frente a la versión secuencial (OK si es menor que 1e-9).

## Formato del fichero de entrada

Las líneas que empiezan por `#` son comentarios.

```
n neq                  número de variables y de ecuaciones (gradiente: neq = 1)
k                      número de monomios de la ecuación 1
coef e1 e2 ... en      una línea por monomio: coeficiente y exponente de cada variable
...                    (k y sus monomios para cada ecuación)
x1 x2 ... xn           punto donde se evalúa
x1 x2 ... xn           (opcional, desde v4) más puntos, uno por línea
```

Ejemplo (`ejemplo.txt`): f(x,y,z) = 3xy + 4yz + 2x + 5 en (1,2,3) → ∇f = (8, 15, 8).

## Medir en el servidor

```bash
chmod +x medir_version.sh
./medir_version.sh v2        # máximo 12 hilos (servidor compartido)
./medir_version.sh v2 8      # máximo 8 hilos
```

Lanza siempre la misma batería (casos S, M y L con 1 a 12 hilos), mide el uso
de CPU y memoria y lo guarda en `resultados/<version>_<fecha>/` y en un
`.tar.gz`. No cambies los casos entre versiones: dejarían de ser comparables.

### Comparar dos versiones seguidas

```bash
mkdir -p ../comparacion/v1 ../comparacion/v2
git archive bb49af3 | tar -x -C ../comparacion/v1     # código de v1
git archive main    | tar -x -C ../comparacion/v2     # código actual
cd ../comparacion
<ruta del repo>/herramientas/comparar_versiones.sh v1 v2
```

Mide las dos carpetas con el mismo `medir_version.sh`, una detrás de otra, y
deja `resultados_comparacion.tar.gz` y un `resumen.txt` con el speedup por
hilos de cada versión.

### Medir con varios puntos (desde v4)

```bash
nohup bash herramientas/medir_puntos.sh > puntos.log 2>&1 &
```

Desde la carpeta del código. Mide todas las versiones con 1 a 12 hilos en los
casos S (P = 12 y P = 120) y M (P = 12), y repite 3 veces el anidado con
12 hilos, sin afinidad y con `OMP_PLACES=cores OMP_PROC_BIND=spread,close`
(incluye M y L con P = 1 para compararlos con las medidas de v3). Deja
`resultados/puntos_<fecha>/` con un `resumen.txt` y un `.tar.gz`.

### Medir el Jacobiano

```bash
nohup bash herramientas/medir_jacobiano.sh > jacobiano.log 2>&1 &
```

Desde la carpeta del código. Comprueba primero el sistema del enunciado y mide
cuatro sistemas con casi el mismo trabajo total y distinto número de
ecuaciones (2, 4, 12 y 120): las versiones de un nivel con 1 a 12 hilos y el
anidado ecuaciones × variables con 12 hilos (3 ejecuciones sin afinidad y 3 con
`OMP_PLACES=cores OMP_PROC_BIND=spread,close`). Deja
`resultados/jacobiano_<fecha>/` con un `resumen.txt` y un `.tar.gz`.

## Estructura del repositorio

| Ruta | Contenido |
| --- | --- |
| `main.c`, `sistema.c/.h`, `gradiente.c`, `jacobiano.c`, `Makefile` | Código principal (`./pp`) |
| `ejemplo.txt`, `sistema_ejemplo.txt` | Ejemplos del enunciado |
| `medir_version.sh` | Batería de medida de una versión |
| `herramientas/comparar_versiones.sh` | Mide dos versiones seguidas y resume la comparación |
| `herramientas/medir_puntos.sh` | Medidas con varios puntos de evaluación (desde v4) |
| `herramientas/medir_jacobiano.sh` | Medidas del Jacobiano con pocas y con muchas ecuaciones |
| `mediciones/<fecha>_luna/` | Resultados guardados de cada medición en el servidor |
| `guardados/` | Resultados guardados por el programa (no se suben al repositorio) |
| `prototipos/` | Primera implementación (evaluación en varios puntos), guardada como referencia; ver su README |

## Mediciones

| Fecha | Versiones | Resultado principal | Carpeta |
| --- | --- | --- | --- |
| 5 dic 2026 | v1 y v2 | Speedup de 11,9 con 12 hilos en el caso L (eficiencia 0,99). v2 rinde igual que v1: 36 de 36 configuraciones del caso L dentro del ±5 % | `mediciones/2026-12-05_luna/` |
| 5 dic 2026 | v2, solo anidado (3 ejecuciones) | Los repartos intermedios del anidado son inestables (2 × 6 en L: 1,04 · 6,44 · 5,25); 12 × 1 es estable. Las diferencias del anidado entre v1 y v2 eran ruido | `mediciones/2026-12-05_luna/anidado_repeticion/` |
| 5 dic 2026 | v2 y v3 | Mismos resultados (0 errores) y misma escalabilidad en las versiones de un nivel; collapse sube del 1 % al 4 % en M y L | `mediciones/2026-12-05_luna/v2_v3/` |
| 5 dic 2026 | v3, solo anidado (3 ejecuciones, con y sin afinidad) | Los repartos intermedios suben a 10–10,5 en L (v2: 4,9–9,5). Con `OMP_PROC_BIND=spread,close` son estables; con `close` los equipos internos se solapan y bajan a 4–6 | `mediciones/2026-12-05_luna/anidado_v3/` |
| 5 dic 2026 | v3, chunk (`-ch 0` y `-ch 4`) | Un chunk de 4 empeora static, dynamic y guided (del 2 % al 15 % con 12 hilos): se deja el valor por defecto | `mediciones/2026-12-05_luna/chunk_v3/` |
| 5 dic 2026 | v3 y v4 (P = 1) | Mismos resultados (0 errores) y misma escalabilidad: 35 de 36 configuraciones de M y 36 de 36 de L dentro del ±5 % | `mediciones/2026-12-05_luna/v3_v4/` |
| 5 dic 2026 | v4 con varios puntos (S con P = 12 y 120, M con P = 12) | Repartir puntos (`omp_puntos`) da 11,32 con 12 hilos en S, frente a 9,2 repartiendo variables; en M todas dan 11,7. El anidado puntos × variables supera a variables × monomios (S, 2 × 6 con afinidad: 10,06 frente a 1,48). Con P = 1 el anidado repite a la v3 | `mediciones/2026-12-05_luna/puntos_v4/` |
| 6 dic 2026 | v4 (`-O2`) frente a `-O3` y `-O3 -march=native` (mejora B9, PR #8 cerrado sin fusionar) | `-O3` no cambia nada. `-march=native` hace un 2 % más rápidas la secuencial y las versiones `for` en M y L, pero un 4-5 % más lentas `omp_puntos` y `omp_anidado_pv` y hasta un 12 % `omp_sections`. El bucle interno no se vectoriza con ninguna de las opciones. Se mantiene `-O2` | `mediciones/2026-12-06_luna/v4_v5/` |

## Versiones

| Versión | Cambios |
| --- | --- |
| v1 | Código inicial: secuencial + 7 versiones OpenMP, gradiente y Jacobiano |
| v2 | Infraestructura de medida: opción `-V`, hilos por defecto 1–12, carga de los hilos internos del anidado, script `medir_version.sh` y este README. El cálculo no cambia |
| v3 | Mejor reparto del trabajo: anidado con una sola región interna por hilo externo (antes, una por variable), collapse con `reduction` sobre el array en lugar de `atomic`, y opción `-ch` para el chunk de la planificación (por defecto igual que v2) |
| v4 | Evaluación en P puntos: opción `-P` (por defecto 1, igual que v3), varios puntos en el fichero, versiones `omp_puntos` y `omp_anidado_pv` (puntos × variables) y script `herramientas/medir_puntos.sh` |
