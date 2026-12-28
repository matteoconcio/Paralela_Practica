#!/bin/bash
# =====================================================================
#  bateria.sh  -  Batería de CORRECCIÓN: ¿dan secuencial, OpenMP y CUDA
#                 exactamente lo mismo, de pequeño a grande?
#
#  Ejecutar EN EL SERVIDOR, desde la carpeta del proyecto:
#       ./herramientas/bateria.sh              (niveles -O0 -O1 -O2 -O3)
#       ./herramientas/bateria.sh -O2          (solo un nivel)
#       ./herramientas/bateria.sh -O0 -O3      (los que se pidan)
#
#  Para cada nivel de optimización compila ./pp_gpu (o ./pp si no hay
#  GPU) con make OPT=<nivel> y lanza todos los casos. Cada caso tiene
#  dos ejecuciones:
#    A) la secuencial, las versiones OpenMP y los dos kernels de la GPU
#       (bloques 32 y 256, memoria normal);
#    B) solo la GPU, con -tras y -pin y bloque 1024.
#  Un caso está bien si el programa termina con código 0 y escribe
#  "todos correctos". Con -ent se exige error 0 (verificación exacta);
#  en los ejemplos del enunciado se comprueban además los valores.
#  Se PARA en el primer fallo (código de salida 1).
#
#  No mide rendimiento: usa -R 1 -it 1 y los tiempos no valen (eso lo
#  hace herramientas/benchmark.sh).
#
#  Genera:
#       resultados/bateria_<fecha>/        salidas, resumen.txt, entorno.txt
#       resultados_bateria_<fecha>.tar.gz  lo mismo comprimido
# =====================================================================
set -u
export LC_ALL=C
cd "$(dirname "$0")/.." || exit 1

NIVELES=("$@")
[ ${#NIVELES[@]} -eq 0 ] && NIVELES=(-O0 -O1 -O2 -O3)
for o in "${NIVELES[@]}"; do
    case "$o" in -O0|-O1|-O2|-O3) ;; *) echo "Nivel no valido: $o (usa -O0 a -O3)"; exit 1 ;; esac
done

# ---------------------------------------------------------------------
# Casos:  nombre | modo | función | hilos | versiones OpenMP (vacío = todas)
#  - De pequeño a grande: 1 a 1000 variables y 1 a 12 ecuaciones.
#  - Casi todos con -ent (punto ±1: resultado entero, exacto en double).
#  - Hilos 3 (reparto que no es exacto) y 12 (todo el servidor). En los
#    dos casos más grandes, solo 12 hilos y tres versiones OpenMP
#    representativas, para que la batería no tarde demasiado: las demás
#    ya se comprueban en los casos pequeños y medianos.
# ---------------------------------------------------------------------
CASOS=(
  "E1     |grad|-f ejemplo.txt               |3,12|"
  "E2     |jac |-f sistema_ejemplo.txt       |3,12|"
  "G1     |grad|-r 1 5 -ent                  |3,12|"
  "G3     |grad|-r 3 5 -ent                  |3,12|"
  "G10    |grad|-r 10 20 -ent                |3,12|"
  "G50_d09|grad|-r 50 200 -d 0.9 -ent        |3,12|"
  "G50_m3 |grad|-r 50 3 -ent                 |3,12|"
  "G200   |grad|-r 200 1000 -ent             |3,12|"
  "G200_d01|grad|-r 200 1000 -d 0.1 -s 7 -ent|3,12|"
  "G200_r |grad|-r 200 1000                  |3,12|"
  "G500   |grad|-r 500 4000 -ent             |12  |"
  "G1000  |grad|-r 1000 4000 -ent            |12  |omp_basico,omp_collapse,omp_dynamic"
  "J1     |jac |-r 50 1 200 -ent             |3,12|"
  "J3     |jac |-r 10 3 20 -ent              |3,12|"
  "J5_m2  |jac |-r 20 5 2 -ent               |3,12|"
  "J3M    |jac |-r 200 3 1000 -ent           |3,12|"
  "J3M_r  |jac |-r 200 3 1000                |3,12|"
  "J12    |jac |-r 200 12 167 -ent           |12  |"
  "J3XL   |jac |-r 1000 3 1000 -ent          |12  |omp_basico,omp_collapse,omp_dynamic"
)
# Valores conocidos de los ejemplos del enunciado
ESPERADO_E1="grad f = (8, 15, 8)"
ESPERADO_E2="6 3 3 4 27 54 9 24 25"

FECHA=$(date +%Y%m%d_%H%M)
DIR="resultados/bateria_${FECHA}"
RES="$DIR/resumen.txt"

# --- 0. Servidor libre y una sola medida a la vez ---------------------
mkdir -p resultados
if ! mkdir resultados/.en_curso 2>/dev/null; then
    echo "ERROR: ya hay una bateria o un benchmark en marcha (resultados/.en_curso)."
    echo "       Si no es asi, borra esa carpeta y vuelve a lanzar."
    exit 1
fi
trap 'rmdir resultados/.en_curso 2>/dev/null' EXIT

if pgrep -x pp >/dev/null || pgrep -x pp_gpu >/dev/null || pgrep -x pp_asan >/dev/null; then
    echo "ERROR: ya hay un ./pp o ./pp_gpu en marcha en el servidor. Espera a que termine."
    exit 1
fi
CARGA=$(cut -d' ' -f1 /proc/loadavg)
if awk -v c="$CARGA" 'BEGIN { exit !(c > 2.0) }'; then
    echo "AVISO: carga del servidor $CARGA (> 2). La bateria no mide tiempos, asi que sigue,"
    echo "       pero si es para la campaña de medidas, espera a que este libre."
fi

GPU=0
if command -v nvcc >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    GPU=1
    OTROS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
    [ "$OTROS" -gt 0 ] && echo "AVISO: hay $OTROS proceso(s) usando la GPU."
fi

mkdir -p "$DIR"
{
  echo "### Fecha";      date
  echo "### Maquina";    hostname; uname -r
  echo "### Nucleos";    nproc
  echo "### Carga";      uptime
  echo "### gcc";        gcc --version | head -1
  if [ $GPU -eq 1 ]; then
    echo "### nvcc";     nvcc --version | tail -2
    echo "### GPU";      nvidia-smi --query-gpu=name,driver_version,memory.total,pstate --format=csv
  else
    echo "### GPU";      echo "(sin nvcc o sin GPU: solo ./pp)"
  fi
  echo "### Niveles";    echo "${NIVELES[*]}"
} > "$DIR/entorno.txt"

BIN=./pp; [ $GPU -eq 1 ] && BIN=./pp_gpu
echo "== Bateria de correccion | $BIN | niveles: ${NIVELES[*]} | resultados en $DIR =="
echo "Bateria de correccion ($(date '+%Y-%m-%d %H:%M')), $BIN, niveles ${NIVELES[*]}" > "$RES"
[ $GPU -eq 0 ] && echo "SIN GPU: solo secuencial y OpenMP" | tee -a "$RES"

# --- comprobación de una ejecución ------------------------------------
#   $1 fichero de salida, $2 código de salida, $3 caso
#   devuelve 0 si está bien; deja en NRES cuántos resultados se compararon
#   (y en MOTIVO, por qué falla)
comprobar() {
    local f=$1 cod=$2 caso=$3
    NRES=$(grep -o 'Verificacion automatica: [0-9]*' "$f" | grep -o '[0-9]*$')
    MOTIVO=""
    if [ "$cod" -ne 0 ]; then MOTIVO="codigo de salida $cod"; return 1; fi
    if ! grep -q 'todos correctos' "$f"; then MOTIVO="no dice 'todos correctos'"; return 1; fi
    if [ "$caso" = E1 ] && ! grep -qF "$ESPERADO_E1" "$f"; then
        MOTIVO="el gradiente no es el del enunciado ($ESPERADO_E1)"; return 1
    fi
    if [ "$caso" = E2 ]; then
        local j
        j=$(sed -n '/PASO 3/,/Resultado calculado/p' "$f" | grep '^ *\[' | tr -d '[]' | xargs)
        if [ "$j" != "$ESPERADO_E2" ]; then
            MOTIVO="el Jacobiano es [$j], no el del enunciado [$ESPERADO_E2]"; return 1
        fi
    fi
    return 0
}

fallo() {   # $1 nivel, $2 caso, $3 fichero
    echo "FALLO $1 $2: $MOTIVO. Mira $3" | tee -a "$RES"
    tail -5 "$3"
    echo "La bateria se para en el primer fallo." | tee -a "$RES"
    tar czf "resultados_bateria_${FECHA}.tar.gz" "$DIR"
    exit 1
}

T0=$(date +%s)
TOTAL=0
for OPT in "${NIVELES[@]}"; do
    O=${OPT#-}                                   # O0, O1...
    echo "-- $OPT: compilando ..."
    OBJ=pp; [ $GPU -eq 1 ] && OBJ=pp_gpu
    if ! make "$OBJ" OPT="$OPT" > "$DIR/compilacion_$O.txt" 2>&1; then
        echo "ERROR: no compila con $OPT. Mira $DIR/compilacion_$O.txt" | tee -a "$RES"; exit 1
    fi
    grep 'Used' "$DIR/compilacion_$O.txt" | sed "s/^/   $OPT /" >> "$RES"

    for caso in "${CASOS[@]}"; do
        IFS='|' read -r NOM MODO FUN HILOS VERS <<< "$caso"
        NOM=$(echo $NOM); MODO=$(echo $MODO); FUN=$(echo $FUN); HILOS=$(echo $HILOS); VERS=$(echo $VERS)
        t0=$(date +%s)

        # A) secuencial + OpenMP (+ GPU, bloques 32 y 256, memoria normal)
        ARGS="$MODO $FUN -p $HILOS -R 1 -it 1"
        if [ -n "$VERS" ]; then
            [ $GPU -eq 1 ] && VERS="$VERS,cuda_hilo,cuda_bloque"
            ARGS="$ARGS -V $VERS"
        fi
        [ $GPU -eq 1 ] && ARGS="$ARGS -b 32,256"
        FA="$DIR/salida_${O}_${NOM}_A.txt"
        echo "$BIN $ARGS" > "$FA"
        $BIN $ARGS >> "$FA" 2>&1
        comprobar "$FA" $? "$NOM" || fallo "$OPT" "$NOM (A)" "$FA"
        NA=$NRES

        # B) solo la GPU: -tras, -pin y bloque 1024
        NB=0
        if [ $GPU -eq 1 ]; then
            ARGS="$MODO $FUN -V cuda_hilo,cuda_bloque -tras -pin -b 1024 -R 1 -it 1"
            FB="$DIR/salida_${O}_${NOM}_B.txt"
            echo "$BIN $ARGS" > "$FB"
            $BIN $ARGS >> "$FB" 2>&1
            comprobar "$FB" $? "$NOM" || fallo "$OPT" "$NOM (B)" "$FB"
            NB=$NRES
        fi

        TOTAL=$((TOTAL + NA + NB))
        EXACTA=""; case "$FUN" in *-ent*) EXACTA=" exacta" ;; esac
        printf "OK    %s  %-9s %-4s %-30s %3d + %d resultados%s  (%d s)\n" \
               "$OPT" "$NOM" "$MODO" "$FUN" "$NA" "$NB" "$EXACTA" $(( $(date +%s) - t0 )) | tee -a "$RES"
    done
done

# Deja el programa compilado con el nivel por defecto
make "$OBJ" OPT=-O2 > /dev/null 2>&1

MIN=$(( ($(date +%s) - T0) / 60 ))
echo "Todo correcto: ${#CASOS[@]} casos x ${#NIVELES[@]} nivel(es), $TOTAL resultados comparados ($MIN min)." | tee -a "$RES"
tar czf "resultados_bateria_${FECHA}.tar.gz" "$DIR"
echo "Comprimido en resultados_bateria_${FECHA}.tar.gz"
