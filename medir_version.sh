#!/bin/bash
# =====================================================================
#  medir_version.sh  -  Mide UNA versión del código OpenMP (apartado 2.1.1)
#                       con una batería FIJA, para comparar versiones.
#
#  Ejecutar EN EL SERVIDOR, dentro de la carpeta del repo (donde está el Makefile):
#       chmod +x medir_version.sh
#       ./medir_version.sh v1          (máximo 12 hilos)
#       ./medir_version.sh v2 8        (máximo 8 hilos)
#
#  Genera:
#       resultados/<version>_<fecha>/        carpeta con todo
#       resultados_<version>_<fecha>.tar.gz  lo mismo comprimido (para pasarlo)
#
#  IMPORTANTE: no cambies los casos entre versiones, o dejan de ser comparables.
# =====================================================================
set -u
export LC_ALL=C        # puntos decimales y mensajes en formato estandar

VER=${1:?"Indica la version, por ejemplo: ./medir_version.sh v1"}
MAX=${2:-12}                                  # límite del servidor compartido
NUCLEOS=$(nproc)
[ "$MAX" -gt "$NUCLEOS" ] && MAX=$NUCLEOS

FECHA=$(date +%Y%m%d_%H%M)
DIR="resultados/${VER}_${FECHA}"
mkdir -p "$DIR"
CSV="$DIR/tiempos.csv"

# Lista de hilos: 1,2,4,6,8,12 (sin pasar de MAX)
HILOS=""
for h in 1 2 4 6 8 12; do [ "$h" -le "$MAX" ] && HILOS="$HILOS,$h"; done
HILOS=${HILOS#,}

# Casos FIJOS:  nombre  n(variables)  M(monomios)    densidad 0.5, semilla 1
CASOS=("S 50 200" "M 200 1000" "L 500 4000")

echo "== Midiendo $VER | hilos: $HILOS | resultados en $DIR =="

# --- 0. Compilación ---------------------------------------------------
make clean > /dev/null 2>&1
if ! make pp > "$DIR/compilacion.txt" 2>&1; then
    echo "ERROR: no compila. Mira $DIR/compilacion.txt"; exit 1
fi
echo "   compilado (avisos: $(grep -c -i warning "$DIR/compilacion.txt"))"

# --- 1. Entorno: hardware, software y carga ---------------------------
{
  echo "### Fecha";        date
  echo "### Version";      echo "$VER"; git log -1 --format='%h %ad %s' --date=short 2>/dev/null
  echo "### Maquina";      hostname; uname -a
  echo "### Nucleos";      echo "nproc=$NUCLEOS  max_hilos_usados=$MAX"
  echo "### CPU";          lscpu 2>/dev/null
  echo "### Memoria";      free -h 2>/dev/null
  echo "### Compilador";   gcc --version | head -1
  echo "### Variables OMP"; env | grep '^OMP_' || echo "(ninguna)"
  echo "### Carga al empezar"; uptime
  echo "### Usuarios conectados"; who 2>/dev/null | wc -l
} > "$DIR/entorno.txt"

# Monitor de uso de CPU y memoria de TODA la máquina (cada 5 s) mientras
# dura la medida: deja ver si otros alumnos estaban usando los núcleos.
vmstat -t 5 > "$DIR/vmstat.txt" 2>&1 &
PID_VMSTAT=$!

# Medidor de recursos del propio programa: /usr/bin/time -v si existe
if [ -x /usr/bin/time ]; then TIEMPO="/usr/bin/time -v -o"; else TIEMPO=""; fi

# con_recursos FICHERO comando...  -> ejecuta el comando y guarda en FICHERO
# su tiempo, CPU y memoria (con /usr/bin/time, o con el 'time' de bash)
con_recursos() {
    local f=$1; shift
    if [ -n "$TIEMPO" ]; then $TIEMPO "$f" "$@"
    else { time "$@" ; } 2> "$f"; fi
}

# --- 2. Corrección: ejemplo del enunciado ------------------------------
./pp grad -f ejemplo.txt -p 2,4 -R 1 -it 100 > "$DIR/correccion.txt" 2>&1
if grep -q "grad f = (8, 15, 8)" "$DIR/correccion.txt" && ! grep -q FALLO "$DIR/correccion.txt"; then
    echo "   correccion: OK  -> grad f(1,2,3) = (8, 15, 8)"
else
    echo "   correccion: REVISAR $DIR/correccion.txt"
fi

# --- 3. Rendimiento: un caso por tamaño -------------------------------
for caso in "${CASOS[@]}"; do
    read -r NOM N M <<< "$caso"
    echo "   caso $NOM (n=$N, M=$M) ... $(uptime | sed 's/.*load average/carga/')"
    echo "caso $NOM inicio: $(uptime)" >> "$DIR/carga.txt"

    CMD="./pp grad -r $N $M -d 0.5 -s 1 -p $HILOS -R 5 -csv $CSV -v"
    con_recursos "$DIR/recursos_$NOM.txt" $CMD > "$DIR/salida_$NOM.txt" 2>&1

    echo "caso $NOM fin:    $(uptime)" >> "$DIR/carga.txt"
done

# --- 3b. Recursos POR VERSIÓN (solo si ./pp admite -V, desde v2) -------
#     Caso M con el máximo de hilos, una versión cada vez. Incluye también
#     la ejecución secuencial de referencia que ./pp hace siempre.
if ./pp grad -f ejemplo.txt -p 1 -R 1 -it 1 -V omp_basico > /dev/null 2>&1; then
    echo "   recursos por version (caso M, $MAX hilos)"
    for v in omp_basico omp_collapse omp_sections omp_static omp_dynamic omp_guided omp_anidado; do
        con_recursos "$DIR/recursos_$v.txt" \
            ./pp grad -r 200 1000 -d 0.5 -s 1 -p "$MAX" -R 3 -V "$v" > "$DIR/salida_recursos_$v.txt" 2>&1
    done
fi

# --- 4. Contadores hardware (solo si 'perf' está instalado y permitido)
#     Caso M con el máximo de hilos: ciclos, instrucciones, fallos de caché
#     y de predicción de saltos de toda la ejecución.
if command -v perf > /dev/null 2>&1; then
    perf stat -e cycles,instructions,cache-references,cache-misses,branches,branch-misses \
        ./pp grad -r 200 1000 -d 0.5 -s 1 -p "$MAX" -R 3 > /dev/null 2> "$DIR/perf.txt" \
        || echo "(perf no permitido en este servidor)" >> "$DIR/perf.txt"
else
    echo "(perf no instalado)" > "$DIR/perf.txt"
fi

kill "$PID_VMSTAT" 2> /dev/null
echo "Carga al terminar: $(uptime)" >> "$DIR/entorno.txt"

# --- 5. Resumen rápido en pantalla ------------------------------------
FALLOS=$(cat "$DIR"/salida_*.txt | grep -c FALLO)
echo
echo "== Resumen $VER =="
echo "Filas con FALLO de correccion: $FALLOS"
echo "Mejor speedup de cada version (por caso):"
awk -F, 'NR>1 && $6!="secuencial" {
            k=$2" "$6; if ($11>best[k]) {best[k]=$11; conf[k]=$8"x"$9}
         }
         END { for (k in best) printf "   n=%-4s %-13s speedup %6.2f  (%s hilos)\n",
                                     substr(k,1,index(k," ")-1), substr(k,index(k," ")+1), best[k], conf[k] }' \
    "$CSV" | sort -k1,1 -k2,2
echo "Uso de recursos del programa (casos S/M/L completos y, desde v2, cada version):"
for f in "$DIR"/recursos_*.txt; do
    [ -f "$f" ] || continue
    nom=$(basename "$f" .txt | sed 's/recursos_//')
    if grep -q 'Percent of CPU' "$f"; then              # formato de /usr/bin/time -v
        echo "   $nom: tiempo $(grep 'Elapsed' "$f" | awk -F': ' '{print $2}')" \
             "| CPU media $(grep 'Percent of CPU' "$f" | awk -F': ' '{print $2}')" \
             "| memoria max $(grep 'Maximum resident' "$f" | awk -F': ' '{print $2}') KB"
    else                                                # formato del 'time' de bash
        awk -v n="$nom" '/^(real|user|sys)/ { split($2, a, "m"); v[$1] = a[1]*60 + a[2] }
             END { printf "   %s: tiempo %.1f s | CPU media %.0f%% (memoria: instala /usr/bin/time)\n",
                   n, v["real"], 100*(v["user"]+v["sys"])/v["real"] }' "$f"
    fi
done

tar czf "resultados_${VER}_${FECHA}.tar.gz" -C resultados "${VER}_${FECHA}"
echo
echo "Listo. Pasa el fichero resultados_${VER}_${FECHA}.tar.gz (o la carpeta $DIR)."
