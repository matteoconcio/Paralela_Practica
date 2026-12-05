#!/bin/bash
# =====================================================================
#  pruebas_omp.sh  -  Batería de pruebas del apartado 2.1.1 (OpenMP)
#  Ejecutar EN EL SERVIDOR DE PRÁCTICAS:
#       chmod +x pruebas_omp.sh
#       ./pruebas_omp.sh            (máximo 12 hilos: núcleos del servidor compartido)
#       ./pruebas_omp.sh 8          (limita a 8 hilos como máximo)
#
#  Genera:
#       info_servidor.txt   -> datos del hardware (para la memoria)
#       resultados_omp.csv  -> todos los tiempos, speedup, eficiencia...
# =====================================================================
set -e

gcc -O2 -fopenmp -Wall -o gradiente gradiente_omp.c -lm

NUCLEOS=$(nproc)
MAX=${1:-12}                                   # límite del servidor compartido
[ $MAX -gt $NUCLEOS ] && MAX=$NUCLEOS          # nunca más que los que hay
SALIDA=resultados_omp.csv

# --- 0. Información del servidor y comprobación de corrección ---------
{
  echo "Fecha: $(date)"; echo "Hostname: $(hostname)"; echo "nproc: $NUCLEOS"
  lscpu 2>/dev/null || true
  echo; gcc --version | head -1
} > info_servidor.txt

# Comprobación rápida: todas las versiones deben salir sin error
./gradiente -n 10 -m 20 -p 50 -t 4 -e 2 -i 2 -r 1

echo "Carga actual del servidor (si es alta, los tiempos saldrán peor):"
uptime

# Lista de hilos: 1, 2, 4, 8, ... hasta MAX (y MAX si no es potencia de 2)
HILOS=""
h=1
while [ $h -le $MAX ]; do HILOS="$HILOS $h"; h=$((h*2)); done
[ $((h/2)) -ne $MAX ] && HILOS="$HILOS $MAX"

# Tamaños de problema:  "N M P"
TAMANOS=("20 40 500" "50 100 2000" "100 200 1000")

./gradiente -H > $SALIDA

# --- 1. ESCALABILIDAD: versiones de un nivel, distinto nº de hilos ----
echo "== 1. Escalabilidad =="
for tam in "${TAMANOS[@]}"; do
  read N M P <<< "$tam"
  for t in $HILOS; do
    echo "   N=$N M=$M P=$P  hilos=$t"
    ./gradiente -n $N -m $M -p $P -t $t -r 3 -v puntos,variables,collapse -C >> $SALIDA
  done
done

# --- 2. PARALELISMO ANIDADO: reparto TE x TI con TE*TI = MAX ----------
echo "== 2. Paralelismo anidado =="
read N M P <<< "50 100 2000"
for te in $(seq 1 $MAX); do
  if [ $((MAX % te)) -eq 0 ]; then
    ti=$((MAX / te))
    echo "   TE=$te x TI=$ti"
    ./gradiente -n $N -m $M -p $P -t $MAX -e $te -i $ti -r 1 -v anidado_pv,anidado_vm -C >> $SALIDA
  fi
done

# --- 3. PLANIFICACIÓN: static / dynamic / guided con MAX hilos --------
echo "== 3. Planificacion =="
for cfg in "static 0" "static 1" "dynamic 1" "dynamic 16" "guided 0"; do
  read S C <<< "$cfg"
  echo "   schedule=$S chunk=$C"
  ./gradiente -n $N -m $M -p $P -t $MAX -s $S -c $C -r 3 -v puntos,variables,collapse -C >> $SALIDA
done

echo
echo "Listo. Resultados en $SALIDA e info del hardware en info_servidor.txt"
(command -v column >/dev/null && column -s, -t < $SALIDA || cat $SALIDA) | head -40
