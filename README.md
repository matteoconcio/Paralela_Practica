# Práctica final PP — Gradiente con OpenMP y CUDA

Cálculo del gradiente de una función polinómica de N variables y M monomios
(apartado 2.1.1) y de la matriz Jacobiana de un sistema (apartado 2.1.3),
en versión secuencial y en varias versiones paralelas con OpenMP. Desde
cuda_v1, el gradiente también en la GPU con CUDA (apartado 2.1.2, `./pp_gpu`).

## Compilar

```bash
make            # genera el ejecutable ./pp  (gcc -O2 -fopenmp)
make prueba     # comprueba los dos ejemplos del enunciado
make OPT=-O3    # otro nivel de optimización: -O0, -O1, -O2 (por defecto) o -O3
make prueba_niveles   # make prueba con los cuatro niveles, uno detrás de otro
make prueba_niveles_gpu   # lo mismo con make prueba_gpu (./pp_gpu)
make clean
```

`OPT` se aplica a gcc y, en `./pp_gpu`, también a nvcc: `-O` para el código de
la CPU y `-Xptxas -O` para el de la GPU. El programa muestra al empezar con qué
nivel se compiló («Compilado con -O3»). Si se cambia `OPT`, `make` recompila
todo solo, sin `make clean`, porque el nivel se guarda en el fichero `.opt`.

## Ejecutar

```bash
./pp grad -f ejemplo.txt                 # gradiente de una función leída de fichero
./pp grad -r 200 1000                    # función aleatoria: 200 variables, 1000 monomios
./pp grad -r 50 200 -P 120               # la misma clase de función, evaluada en 120 puntos
./pp jac  -f sistema_ejemplo.txt         # Jacobiano de un sistema leído de fichero
./pp jac  -r 100 10 500                  # sistema aleatorio: 10 ecuaciones de 500 monomios
```

**El resultado se guarda en memoria, no en ficheros.** Dentro de una ejecución, el
gradiente (o Jacobiano) de cada punto se guarda en la propia estructura de la
función (`s->res`, con `s->hecho[p]` para saber qué puntos ya están). La
función `resultado_punto()` lo calcula la primera vez que se pide y las
siguientes lo devuelve sin calcular: mostrarlo y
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
| `-ent` | Con `-r`: punto de coordenadas 1 o -1; todas las versiones deben dar exactamente lo mismo que la secuencial (tolerancia 0) | punto en [0,5; 1,5], tolerancia 1e-9 |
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

**Verificación automática.** Cada versión (OpenMP y GPU) se compara con el
resultado secuencial guardado en memoria, y al final el programa resume cuántos
resultados ha comparado y si alguno falla. Si falla alguno, termina con código 1,
así que `make prueba` y los scripts se detienen. Con `-ent` el punto tiene
coordenadas 1 o -1: como los coeficientes son enteros, el gradiente es una suma
de enteros pequeños, que en `double` es exacta aunque se sume en otro orden. Por
eso con `-ent` se exige error 0 exacto a todas las versiones. No se usan enteros
mayores porque, con cientos de variables por monomio, los productos pasarían de
2^53 y `double` empezaría a redondear.

## GPU con CUDA (`./pp_gpu`, desde cuda_v1)

```bash
make gpu          # genera ./pp_gpu (nvcc, sm_75 = RTX 2080 Ti); ./pp no cambia
make prueba_gpu   # ejemplos del enunciado y funciones aleatorias en la GPU
./pp_gpu grad -r 500 4000 -V cuda_hilo,cuda_bloque     # solo la GPU, caso L
./pp_gpu jac  -r 1000 3 4000 -V cuda_hilo,cuda_bloque  # Jacobiano (desde cuda_v3)
./pp_gpu grad -r 500 4000 -V cuda_hilo -pin            # con memoria pinned
./pp_gpu grad -r 500 4000 -V cuda_bloque -tras         # con los exponentes traspuestos
./pp_gpu grad -r 500 4000 -p 12 -V omp_dynamic,cuda_hilo   # GPU frente a OpenMP
```

`./pp_gpu` hace todo lo que hace `./pp` y, al final, mide el gradiente (`grad`)
o, desde cuda_v3, el Jacobiano (`jac`) en la GPU con dos kernels, en `double`,
para cada tamaño de bloque. Calcula un solo punto (`-P 1`).

Los dos kernels sirven para los dos casos: un sistema de K ecuaciones y n
variables tiene K·n derivadas, una por casilla `c = e·n + i` (ecuación `e`,
variable `i`), en el mismo orden que el resultado de la CPU. El gradiente es el
caso K = 1. Cada derivada recorre solo los monomios de su ecuación.

- `cuda_hilo`: un hilo por derivada. El grid tiene ⌈K·n / bloque⌉ bloques.
- `cuda_bloque` (desde cuda_v2): un bloque por derivada, así que el grid tiene
  K·n bloques. Los hilos del bloque se reparten los monomios y suman sus
  resultados parciales en memoria compartida (`__shared__`) con una reducción
  en árbol. Como las sumas van en otro orden, el resultado puede diferir del
  secuencial en el redondeo.

Con `-tras`, `cuda_bloque` lee los exponentes traspuestos (todos los de una
variable seguidos): los hilos de un bloque, que trabajan con monomios
consecutivos, leen posiciones consecutivas (acceso coalescido). En los
resultados aparece como `cuda_bloque_t`. La traspuesta se calcula una vez en la
CPU; su tiempo se muestra aparte y no entra en las medidas.

| Opción | Significado | Por defecto |
| --- | --- | --- |
| `-b 32,128` | Tamaños de bloque (hilos por bloque) | `32,64,128,256,512,1024` |
| `-pin` | Copias CPU↔GPU desde memoria no paginable (`cudaMallocHost`) | memoria normal (`malloc`) |
| `-tras` | `cuda_bloque` usa los exponentes traspuestos | orden original |
| `-csvgpu f.csv` | Añade el desglose de tiempos de la GPU a un CSV | — |
| `-V cuda_hilo,cuda_bloque` | Solo la GPU (sin las versiones OpenMP) | todas |

Para cada bloque muestra el **desglose** de una medida (los mismos cálculos que
la secuencial): tabla de potencias en la CPU, copia de la función (coeficientes y
exponentes) y del punto de la CPU a la GPU, kernel, copia del gradiente de la GPU
a la CPU y total; el speedup del kernel y del total frente a la secuencial; y el
error frente al resultado guardado en memoria (OK si es menor que 1e-9). La
memoria de la GPU se reserva una sola vez y el contexto CUDA se crea antes de
medir, así que ninguna de las dos cosas entra en los tiempos. Antes de medir
cada bloque, la GPU se calienta con cálculos completos durante 1 s para que
trabaje ya a su frecuencia estable.

## Revisión de la memoria (`make revision`, `make revision_gpu`)

Comprueba que el programa no usa mal la memoria, compilado con `-O3`:

| Objetivo | Herramienta | Qué detecta |
| --- | --- | --- |
| `make revision` | `./pp_asan`: `./pp` con `-O3 -g -fsanitize=address,undefined` (AddressSanitizer y UndefinedBehaviorSanitizer de gcc) | Fugas de memoria, accesos fuera de un array, uso de memoria ya liberada y comportamiento indefinido |
| `make revision_gpu` | `compute-sanitizer` de NVIDIA sobre `./pp_gpu` (`memcheck`, `racecheck`, `initcheck` y `synccheck`) | Accesos fuera de la memoria reservada en la GPU y fugas, carreras en la memoria compartida, lecturas sin inicializar y `__syncthreads()` mal colocados |

Los casos cubren el gradiente y el Jacobiano, con `-f`, `-r`, `-ent` y `-P`, y
en la GPU los dos kernels con y sin `-tras` y `-pin`. Se para en el primer
error. Con las herramientas el programa va mucho más lento, así que los tiempos
que muestra no valen. Se usa AddressSanitizer en lugar de `valgrind` porque
`valgrind` no está instalado en el servidor.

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

### Batería de corrección

```bash
./herramientas/bateria.sh            # niveles -O0, -O1, -O2 y -O3
./herramientas/bateria.sh -O2        # solo un nivel
```

Comprueba que la secuencial, OpenMP y CUDA dan exactamente lo mismo, de pequeño
a grande:
- **Casos**: 19, de 1 a 1000 variables y de 1 a 12 ecuaciones:
  - los ejemplos del enunciado, comparados también con sus valores (8, 15, 8) y
    J = [6 3 3; 4 27 54; 9 24 25];
  - casos límite: una sola variable, densidad 0,1 y 0,9, y menos monomios que
    hilos.

  Casi todos llevan `-ent`, así que se exige error 0.
- **Niveles**: compila cada nivel con `make OPT=...` y, en cada caso, lanza dos
  ejecuciones:
  - A: secuencial, OpenMP (3 y 12 hilos) y los dos kernels con bloques 32 y 256;
  - B: solo la GPU, con `-tras`, `-pin` y bloque 1024.
- **Sin GPU**: si no hay GPU (o no hay nvcc), usa `./pp` y comprueba solo la CPU.
- **Fallos**: se para en el primer fallo y dice por qué (código de salida 1).
- **Una medida a la vez**: no arranca si ya hay otra batería o un benchmark en
  marcha (`resultados/.en_curso`) o si hay un `./pp` o `./pp_gpu` ejecutándose en
  el servidor. Si la carga es alta, avisa.
- **Resultado**: deja `resultados/bateria_<fecha>/` con `resumen.txt` (una línea
  por caso y nivel), `entorno.txt`, la compilación y las salidas, más un
  `.tar.gz`.
- **No mide tiempos** (`-R 1 -it 1`); eso lo hace el benchmark.

### Benchmark de rendimiento (campaña de la GPU)

```bash
./herramientas/benchmark.sh rapido                         # prueba corta (los tiempos no valen)
nohup ./herramientas/benchmark.sh > benchmark.log 2>&1 &   # la campaña completa
tail -3 benchmark.log                                      # por dónde va
```

- **Parte 1, con `-O2`**: casos S 50×200, M 200×1000, L 500×4000 y XL
  1000×4000 del gradiente, y J3 200×3×1000 y J3XL 1000×3×1334 (unos 4000
  monomios) del Jacobiano. En cada caso:
  - la secuencial, `omp_dynamic` y `omp_collapse` con 1 a 12 hilos;
  - los dos kernels con bloques de 32 a 1024, con memoria normal y con `-pin`;
  - `cuda_bloque` con `-tras`, normal y con `-pin`.
- **Parte 2, niveles `-O0` a `-O3`**: casos M, L y J3, con 12 hilos y bloques
  128 y 256.
- **Medidas**: cada una es la mediana de 5 repeticiones, y todas se verifican
  con la secuencial; si alguna falla, el benchmark se para.
- **Servidor**: no arranca si la carga pasa de 1, si hay otro proceso en la
  GPU o si ya hay otra medida en marcha. Para medir igualmente: `FORZAR=1`.
- **Resultado**: deja `resultados/benchmark_<fecha>/` con:
  - `entorno.txt`;
  - `resumen.txt`, con el tiempo de un cálculo, los speedups, el mejor bloque
    de cada variante y una tabla del kernel por tamaño de bloque;
  - los CSV de la CPU y de la GPU (`niveles/` para la parte 2) y las salidas;
  - `carga.txt`, `vmstat.txt` y `gpu_monitor.csv` (frecuencia, temperatura y
    uso de la GPU cada 5 s);
  - un `.tar.gz`.

## Estructura del repositorio

| Ruta | Contenido |
| --- | --- |
| `main.c`, `sistema.c/.h`, `gradiente.c`, `jacobiano.c`, `Makefile` | Código principal (`./pp`) |
| `gradiente_cuda.cu`, `gpu.h` | Gradiente (desde cuda_v1) y Jacobiano (desde cuda_v3) en la GPU con CUDA (`./pp_gpu`) |
| `ejemplo.txt`, `sistema_ejemplo.txt` | Ejemplos del enunciado |
| `medir_version.sh` | Batería de medida de una versión |
| `herramientas/comparar_versiones.sh` | Mide dos versiones seguidas y resume la comparación |
| `herramientas/medir_puntos.sh` | Medidas con varios puntos de evaluación (desde v4) |
| `herramientas/medir_jacobiano.sh` | Medidas del Jacobiano con pocas y con muchas ecuaciones |
| `herramientas/bateria.sh` | Batería de corrección: secuencial, OpenMP y CUDA, de 1 a 1000 variables y de -O0 a -O3 |
| `herramientas/benchmark.sh` | Benchmark de rendimiento: CPU frente a GPU, tamaños de bloque, normal frente a pinned, `-tras` y niveles de optimización |
| `mediciones/<fecha>_luna/` | Resultados guardados de cada medición en el servidor |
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
| 10 dic 2026 | Jacobiano con 2, 4, 12 y 120 ecuaciones (`medir_jacobiano.sh`) | Repartir solo las ecuaciones (`omp_basico`) no pasa de K hilos (12 hilos: 1,98 con 2 ecuaciones y 3,96 con 4); repartir las casillas (`collapse`, `static`, `dynamic`, `guided`) da 11,4–11,9 en todos los casos. El anidado ecuaciones × variables mejora a `omp_basico` con pocas ecuaciones (2 × 6: 7,42) pero no llega a `collapse` | `mediciones/2026-12-10_luna/jacobiano/` |
| 10 dic 2026 | Jacobiano, repetición de la medida anterior (16:35 UTC) | Hasta 8 hilos todas las versiones salvo `omp_sections` repiten el speedup con menos del 1 % de diferencia; el anidado con `spread,close` repite cada reparto (diferencia media 0,5 %). Con 12 hilos hay caídas aisladas que no se repiten (`omp_collapse` en J120: 9,35 frente a 11,94). Las conclusiones no cambian | `mediciones/2026-12-10_luna/jacobiano_repeticion/` |
| 27 dic 2026 | Batería de corrección (`bateria.sh`, PR #27): secuencial, OpenMP y CUDA, de `-O0` a `-O3` | 19 casos (de 1 a 1000 variables, de 1 a 12 ecuaciones) × 4 niveles: 1776 resultados comparados, 0 fallos. Con `-ent`, error 0 exacto en CPU y GPU; sin `-ent`, como máximo 1,6·10⁻¹⁵ | `mediciones/2026-12-27_luna/bateria/` |
| 28 dic 2026 | Benchmark CPU frente a GPU (`benchmark.sh`): gradiente S/M/L/XL y Jacobiano J3/J3XL, bloques 32–1024, normal y pinned, `-tras`, `-O0` a `-O3` | La GPU gana a OpenMP con 12 hilos en todos los casos: speedup frente a la secuencial de 10 (S), 126 (M), 163 (L) y 191 (XL), y 140 (J3) y 184 (J3XL), con `cuda_bloque_t` y `-pin`; OpenMP 11,4–12,0. Las copias pesan el 64 % en S y el 10 % en XL. `cuda_hilo` va mucho peor (21 en XL) salvo en el Jacobiano grande (59). `-tras` baja el kernel un 14–21 %; `-pin`, las copias un 28–45 %. `-O0` hace la CPU 3 veces más lenta; `-O1` a `-O3`, iguales | `mediciones/2026-12-28_luna/benchmark/` |

## Versiones

| Versión | Cambios |
| --- | --- |
| v1 | Código inicial: secuencial + 7 versiones OpenMP, gradiente y Jacobiano |
| v2 | Infraestructura de medida: opción `-V`, hilos por defecto 1–12, carga de los hilos internos del anidado, script `medir_version.sh` y este README. El cálculo no cambia |
| v3 | Mejor reparto del trabajo: anidado con una sola región interna por hilo externo (antes, una por variable), collapse con `reduction` sobre el array en lugar de `atomic`, y opción `-ch` para el chunk de la planificación (por defecto igual que v2) |
| v4 | Evaluación en P puntos: opción `-P` (por defecto 1, igual que v3), varios puntos en el fichero, versiones `omp_puntos` y `omp_anidado_pv` (puntos × variables) y script `herramientas/medir_puntos.sh` |
| cuda_v1 | Gradiente en la GPU: `./pp_gpu` (`make gpu`), kernel `cuda_hilo` (un hilo por derivada, `double`), desglose de tiempos (potencias, copias CPU↔GPU, kernel, total), opciones `-b`, `-pin` y `-csvgpu`. `./pp` no cambia |
| cuda_v2 | Segundo kernel en la GPU, `cuda_bloque`: un bloque por derivada, monomios repartidos entre los hilos del bloque y reducción en memoria compartida. Opción `-tras` (exponentes traspuestos, acceso coalescido). `cuda_hilo` y `./pp` no cambian |
| verificación | Opción `-ent` (punto entero, verificación exacta con tolerancia 0), resumen automático de la verificación al final y código de salida 1 si alguna versión falla |
| revisión de memoria | `make revision` (AddressSanitizer y UndefinedBehaviorSanitizer con `-O3`) y `make revision_gpu` (`compute-sanitizer`). `gpu_liberar()` destruye el contexto CUDA al final (`cudaDeviceReset`) para que se puedan comprobar las fugas de la GPU |
| cuda_v3 | Jacobiano en la GPU (apartado 2.1.3): los dos kernels calculan las K·n derivadas de un sistema de K ecuaciones (el gradiente es el caso K = 1); `./pp_gpu jac` ya mide la GPU. `make prueba_gpu` y `make revision_gpu` añaden casos del Jacobiano |
| niveles de optimización | Variable `OPT` en el Makefile (`make OPT=-O0` … `-O3`) para gcc y nvcc, nivel mostrado al empezar, `make prueba_niveles` y `make prueba_niveles_gpu` |
| batería | `herramientas/bateria.sh`: batería de corrección con 19 casos (de 1 a 1000 variables, de 1 a 12 ecuaciones), las tres implementaciones y los cuatro niveles de optimización; se para en el primer fallo |
| benchmark | `herramientas/benchmark.sh`: campaña de rendimiento (gradiente S/M/L/XL y Jacobiano J3/J3XL; OpenMP 1–12 hilos; GPU con bloques 32–1024, normal y pinned, `-tras`; niveles `-O0` a `-O3`), con resumen y CSV |
