#!/bin/bash
# =====================================================================
#  benchmark.sh  -  Benchmark de RENDIMIENTO: secuencial, OpenMP y CUDA
#                   (apartados 2.1.2 y 2.1.3, campaña de medidas)
#
#  Ejecutar EN EL SERVIDOR, desde la carpeta del proyecto, con el
#  servidor libre y sin cerrar nada a medias (sigue aunque se corte la
#  conexión):
#       nohup ./herramientas/benchmark.sh > benchmark.log 2>&1 &
#       tail -3 benchmark.log             (para ver por dónde va)
#  Prueba corta (casos pequeños, 1 repetición; los tiempos no valen):
#       ./herramientas/benchmark.sh rapido
#
#  Partes:
#   1) Con -O2 (el nivel por defecto), casos S, M, L y XL del gradiente y
#      J3 y J3XL del Jacobiano. En cada caso:
#        a) secuencial, omp_dynamic y omp_collapse con 1 a 12 hilos, y
#           los dos kernels con bloques de 32 a 1024 (memoria normal);
#        b) los dos kernels con memoria pinned (-pin);
#        c) cuda_bloque con los exponentes traspuestos (-tras), normal;
#        d) lo mismo con -tras -pin.
#   2) Niveles -O0, -O1, -O2 y -O3 en los casos M, L y J3: secuencial,
#      omp_dynamic y omp_collapse con 12 hilos, y los dos kernels con
#      bloques 128 y 256.
#  Cada medida es la mediana de 5 repeticiones (-R 5); la GPU se calienta
#  antes de medir cada bloque. Todos los resultados se verifican con la
#  secuencial: si alguno falla, el benchmark se para.
#
#  Genera:
#       resultados/benchmark_<fecha>/         todo
#       resultados_benchmark_<fecha>.tar.gz   lo mismo comprimido
#  Dentro: entorno.txt, resumen.txt, cpu.csv y gpu.csv (parte 1),
#  niveles/cpu_O*.csv y niveles/gpu_O*.csv (parte 2), las salidas,
#  carga.txt, vmstat.txt y gpu_monitor.csv (frecuencia, temperatura y
#  uso de la GPU cada 5 s).
# =====================================================================
set -u
export LC_ALL=C
cd "$(dirname "$0")/.." || exit 1

MODO=${1:-completo}
case "$MODO" in completo|rapido) ;; *) echo "Uso: $0 [rapido]"; exit 1 ;; esac

# ---------------------------------------------------------------------
# Casos:  nombre | modo | función (densidad 0,5 y semilla 1)
#  XL: 1000 variables y 4000 monomios. J3XL: 1000 variables y 3
#  ecuaciones con unos 4000 monomios en total (1334 por ecuación), el
#  mismo tamaño que XL repartido en tres ecuaciones.
# ---------------------------------------------------------------------
if [ "$MODO" = rapido ]; then
    CASOS=("S|grad|-r 20 60" "J3|jac|-r 20 3 30")
    CASOS_NIV=("S" "J3")
    NIVELES=(-O2 -O3)
    HILOS=1,2; BLOQUES=32,256; BLOQUES_NIV=32; REPS=1; IT="-it 1"
else
    CASOS=("S|grad|-r 50 200"   "M|grad|-r 200 1000"   "L|grad|-r 500 4000"
           "XL|grad|-r 1000 4000" "J3|jac|-r 200 3 1000" "J3XL|jac|-r 1000 3 1334")
    CASOS_NIV=("M" "L" "J3")
    NIVELES=(-O0 -O1 -O2 -O3)
    HILOS=1,2,4,6,8,12; BLOQUES=32,64,128,256,512,1024; BLOQUES_NIV=128,256; REPS=5; IT=""
fi
OMP=omp_dynamic,omp_collapse          # las mejores versiones OpenMP (gradiente y Jacobiano)

FECHA=$(date +%Y%m%d_%H%M)
DIR="resultados/benchmark_${FECHA}"
[ "$MODO" = rapido ] && DIR="resultados/benchmark_rapido_${FECHA}"
RES="$DIR/resumen.txt"

# --- 0. Servidor libre y una sola medida a la vez ---------------------
mkdir -p resultados
if ! mkdir resultados/.en_curso 2>/dev/null; then
    echo "ERROR: ya hay una bateria o un benchmark en marcha (resultados/.en_curso)."
    echo "       Si no es asi, borra esa carpeta y vuelve a lanzar."
    exit 1
fi
PID_VMSTAT=""; PID_GPU=""
terminar() {
    [ -n "$PID_VMSTAT" ] && kill "$PID_VMSTAT" 2>/dev/null
    [ -n "$PID_GPU" ] && kill "$PID_GPU" 2>/dev/null
    rmdir resultados/.en_curso 2>/dev/null
}
trap terminar EXIT

if pgrep -x pp >/dev/null || pgrep -x pp_gpu >/dev/null || pgrep -x pp_asan >/dev/null; then
    echo "ERROR: ya hay un ./pp o ./pp_gpu en marcha en el servidor. Espera a que termine."
    exit 1
fi
CARGA=$(cut -d' ' -f1 /proc/loadavg)
if [ "$MODO" = completo ] && awk -v c="$CARGA" 'BEGIN { exit !(c > 1.0) }' && [ "${FORZAR:-0}" != 1 ]; then
    echo "ERROR: carga del servidor $CARGA (> 1): alguien lo esta usando y las medidas no valdrian."
    echo "       Espera a que baje (uptime). Para medir igualmente: FORZAR=1 $0"
    exit 1
fi
if ! command -v nvcc >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "ERROR: hace falta la GPU (nvcc y nvidia-smi). Para medir solo la CPU, usa medir_version.sh."
    exit 1
fi
OTROS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
if [ "$OTROS" -gt 0 ] && [ "$MODO" = completo ] && [ "${FORZAR:-0}" != 1 ]; then
    echo "ERROR: hay $OTROS proceso(s) usando la GPU. Espera a que terminen (nvidia-smi)."
    exit 1
fi

mkdir -p "$DIR/niveles"
{
  echo "### Fecha";          date
  echo "### Modo";           echo "$MODO"
  echo "### Maquina";        hostname; uname -a
  echo "### CPU";            lscpu 2>/dev/null | grep -E '^(Model name|Socket|Core|Thread|CPU\(s\)|CPU max MHz|L3)'
  echo "### Memoria";        free -h 2>/dev/null
  echo "### gcc";            gcc --version | head -1
  echo "### nvcc";           nvcc --version | tail -2
  echo "### GPU";            nvidia-smi --query-gpu=name,driver_version,memory.total,pstate,clocks.max.sm,clocks.max.mem --format=csv
  echo "### Variables OMP";  env | grep '^OMP_' || echo "(ninguna)"
  echo "### Carga al empezar"; uptime
  echo "### Usuarios conectados"; who 2>/dev/null | wc -l
} > "$DIR/entorno.txt"

# Monitores mientras dura la medida: la máquina (vmstat) y la GPU
vmstat -t 5 > "$DIR/vmstat.txt" 2>&1 &
PID_VMSTAT=$!
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.draw \
           --format=csv -l 5 > "$DIR/gpu_monitor.csv" 2>&1 &
PID_GPU=$!

T0=$(date +%s)
echo "== Benchmark ($MODO) | resultados en $DIR | $(date '+%H:%M') =="

# --- una ejecución: $1 fichero de salida, resto = argumentos de ./pp_gpu
ejecutar() {
    local f=$1; shift
    echo "./pp_gpu $*" > "$f"
    ./pp_gpu "$@" >> "$f" 2>&1
    local cod=$?
    if [ $cod -ne 0 ] || ! grep -q 'todos correctos' "$f"; then
        echo "FALLO en $f (codigo $cod): el benchmark se para." | tee -a "$RES"
        tail -5 "$f"
        tar czf "resultados_$(basename "$DIR").tar.gz" "$DIR"
        exit 1
    fi
}

compilar() {   # $1 nivel
    local O=${1#-}
    if ! make pp_gpu OPT="$1" >> "$DIR/compilacion_$O.txt" 2>&1; then
        echo "ERROR: no compila con $1. Mira $DIR/compilacion_$O.txt"; exit 1
    fi
}

# --- 1. Parte 1: -O2, todos los casos ---------------------------------
compilar -O2
ejecutar "$DIR/prueba_enunciado.txt" jac -f sistema_ejemplo.txt -V cuda_hilo,cuda_bloque -b 32 -R 1 -it 10
echo "   comprobado el sistema del enunciado (CPU y GPU)"

for caso in "${CASOS[@]}"; do
    IFS='|' read -r NOM MOD FUN <<< "$caso"
    echo "   parte 1, caso $NOM ($MOD $FUN) ... $(date '+%H:%M'), carga $(cut -d' ' -f1 /proc/loadavg)"
    echo "caso $NOM inicio: $(uptime)" >> "$DIR/carga.txt"
    COMUN="$MOD $FUN -R $REPS $IT -csv $DIR/cpu.csv -csvgpu $DIR/gpu.csv"
    ejecutar "$DIR/salida_${NOM}_a.txt" $COMUN -p $HILOS -V $OMP,cuda_hilo,cuda_bloque -b $BLOQUES
    ejecutar "$DIR/salida_${NOM}_b.txt" $COMUN -V cuda_hilo,cuda_bloque -pin -b $BLOQUES
    ejecutar "$DIR/salida_${NOM}_c.txt" $COMUN -V cuda_bloque -tras -b $BLOQUES
    ejecutar "$DIR/salida_${NOM}_d.txt" $COMUN -V cuda_bloque -tras -pin -b $BLOQUES
    echo "caso $NOM fin:    $(uptime)" >> "$DIR/carga.txt"
done

# --- 2. Parte 2: niveles de optimización -------------------------------
for OPT in "${NIVELES[@]}"; do
    O=${OPT#-}
    compilar "$OPT"
    grep 'Used' "$DIR/compilacion_$O.txt" | sed "s/^/$OPT /" >> "$DIR/niveles/registros.txt"
    for nom in "${CASOS_NIV[@]}"; do
        for caso in "${CASOS[@]}"; do
            IFS='|' read -r NOM MOD FUN <<< "$caso"
            [ "$NOM" = "$nom" ] || continue
            echo "   parte 2, $OPT caso $NOM ... $(date '+%H:%M'), carga $(cut -d' ' -f1 /proc/loadavg)"
            ejecutar "$DIR/niveles/salida_${O}_${NOM}.txt" $MOD $FUN -R $REPS $IT -p 12 \
                     -V $OMP,cuda_hilo,cuda_bloque -b $BLOQUES_NIV \
                     -csv "$DIR/niveles/cpu_$O.csv" -csvgpu "$DIR/niveles/gpu_$O.csv"
        done
    done
done
make pp_gpu OPT=-O2 > /dev/null 2>&1          # deja el nivel por defecto
echo "Carga al terminar: $(uptime)" >> "$DIR/entorno.txt"

# --- 3. Resumen -------------------------------------------------------
# Tiempo de UN cálculo (gradiente o Jacobiano) = tiempo de la medida /
# cálculos por medida. Speedup = secuencial / tiempo (más es mejor).
{
echo "Benchmark ($MODO), $(date '+%Y-%m-%d %H:%M'), $(( ($(date +%s) - T0) / 60 )) min"
echo "Tiempos de UN calculo en ms; speedup frente a la secuencial (mediana de $REPS)."
echo
echo "=== Parte 1 (-O2) ==="
for caso in "${CASOS[@]}"; do
    IFS='|' read -r NOM MOD FUN <<< "$caso"
    echo "--- $NOM: $MOD $FUN"
    # n y ecuaciones del caso, para buscarlo en los CSV
    read -r N K <<< "$(echo "$FUN" | awk '{ if (NF == 4) print $2, $3; else print $2, 1 }')"
    awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k && $6 != "secuencial" {
            if ($11 > best[$6]) { best[$6] = $11; h[$6] = $7 } }
         END { for (v in best) printf "   OpenMP  %-14s %2d hilos    speedup %7.2f\n", v, h[v], best[v] }' \
        "$DIR/cpu.csv" | sort
    awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k {
            key = $6 " " $9
            if (!(key in sp) || $19 > sp[key]) {
                sp[key] = $19; b[key] = $7; t[key] = $17 / $10 * 1000
                kr[key] = $15 / $10 * 1000; cp[key] = ($13 + $14 + $16) / $10 * 1000
                seq = $11 / $10 * 1000 }
         }
         END { printf "   secuencial                         %9.3f ms\n", seq
               for (key in sp) { split(key, a, " ")
                 printf "   GPU     %-14s %-7s bloque %4d: total %9.3f ms (kernel %8.3f, copias %7.3f)  speedup %7.2f\n",
                        a[1], a[2], b[key], t[key], kr[key], cp[key], sp[key] } }' \
        "$DIR/gpu.csv" | sort -k1,1r
    # Tamaño de bloque: tiempo del kernel (ms) de cada kernel, memoria normal
    echo "   kernel (ms) por tamano de bloque, memoria normal:"
    awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k && $9 == "normal" {
            t[$7, $6] = $15 / $10 * 1000; bl[$7] = 1 }
         END { printf "     %6s %12s %12s %14s\n", "bloque", "cuda_hilo", "cuda_bloque", "cuda_bloque_t"
               for (b in bl) printf "     %6d %12.3f %12.3f %14.3f\n", b, t[b, "cuda_hilo"], t[b, "cuda_bloque"], t[b, "cuda_bloque_t"] }' \
        "$DIR/gpu.csv" | sort -n -k1,1
done
echo
echo "=== Parte 2 (niveles de optimizacion, 12 hilos) ==="
for nom in "${CASOS_NIV[@]}"; do
    for caso in "${CASOS[@]}"; do
        IFS='|' read -r NOM MOD FUN <<< "$caso"
        [ "$NOM" = "$nom" ] || continue
        echo "--- $NOM: $MOD $FUN"
        read -r N K <<< "$(echo "$FUN" | awk '{ if (NF == 4) print $2, $3; else print $2, 1 }')"
        for OPT in "${NIVELES[@]}"; do
            O=${OPT#-}
            SEQ=$(awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k { printf "%.3f", $11 / $10 * 1000; exit }' \
                  "$DIR/niveles/gpu_$O.csv")
            OMPB=$(awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k && $7 == 12 && $11 > m { m = $11; v = $6 }
                         END { printf "%s %.2f", v, m }' "$DIR/niveles/cpu_$O.csv")
            GPUB=$(awk -F, -v n="$N" -v k="$K" 'NR > 1 && $2 == n && $3 == k && $19 > m { m = $19; v = $6; b = $7; t = $17 / $10 * 1000 }
                         END { printf "%s b%d %.3f ms (speedup %.2f)", v, b, t, m }' "$DIR/niveles/gpu_$O.csv")
            printf "   %s  secuencial %9s ms | mejor OpenMP: %-20s | mejor GPU: %s\n" "$OPT" "$SEQ" "$OMPB" "$GPUB"
        done
    done
done
echo
echo "Registros por hilo (ptxas):"
cat "$DIR/niveles/registros.txt"
} > "$RES"

cat "$RES"
tar czf "resultados_$(basename "$DIR").tar.gz" "$DIR"
echo "Comprimido en resultados_$(basename "$DIR").tar.gz"
