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
./pp jac  -f sistema_ejemplo.txt         # Jacobiano de un sistema leído de fichero
./pp jac  -r 100 10 500                  # sistema aleatorio: 10 ecuaciones de 500 monomios
```

| Opción | Significado | Por defecto |
| --- | --- | --- |
| `-p 1,2,4` | Lista de números de hilos | `1,2,4,6,8,12` |
| `-V omp_basico,omp_anidado` | Versiones que se ejecutan (la secuencial siempre se ejecuta) | todas |
| `-R 5` | Repeticiones por medida (se toma la mediana) | 5 |
| `-it 0` | Cálculos por medida (0 = automático, unos 0,3 s en secuencial) | 0 |
| `-d 0.5` | Densidad de exponentes no nulos (modo aleatorio) | 0.5 |
| `-s 1` | Semilla (modo aleatorio) | 1 |
| `-csv f.csv` | Añade los resultados a un CSV | — |
| `-v` | Muestra la carga de cada hilo | — |

Versiones: `omp_basico`, `omp_collapse`, `omp_sections`, `omp_static`,
`omp_dynamic`, `omp_guided` y `omp_anidado` (prueba todos los repartos
externo × interno de cada número de hilos).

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

## Versiones

| Versión | Cambios |
| --- | --- |
| v1 | Código inicial: secuencial + 7 versiones OpenMP, gradiente y Jacobiano |
| v2 | Infraestructura de medida: opción `-V`, hilos por defecto 1–12, carga de los hilos internos del anidado, script `medir_version.sh` y este README. El cálculo no cambia |
