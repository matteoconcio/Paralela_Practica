#!/bin/bash
# =====================================================================
#  medir_puntos.sh - Mide la evaluación en VARIOS PUNTOS (opción -P,
#  desde v4): reparto de puntos frente a reparto de variables, y el
#  paralelismo anidado puntos x variables frente a variables x monomios.
#
#  Ejecutar EN EL SERVIDOR, dentro de la carpeta del código (Makefile):
#       nohup bash herramientas/medir_puntos.sh > puntos.log 2>&1 &
#       bash herramientas/medir_puntos.sh 8      (máximo 8 hilos)
#
#  Partes:
#   1. Escalabilidad: todas las versiones con 1-12 hilos en los casos
#      S (P = 12 y P = 120) y M (P = 12).
#   2. Anidado con el máximo de hilos, 3 ejecuciones de cada entorno:
#      sin variables OMP_ y con OMP_PLACES=cores OMP_PROC_BIND=spread,close.
#      Casos con puntos (los de la parte 1, los dos anidados) y casos
#      M y L con P = 1 (solo omp_anidado), comparables con anidado_v3.
#
#  Genera resultados/puntos_<fecha>/ (CSV, salidas, resumen.txt) y
#  resultados_puntos_<fecha>.tar.gz con lo mismo.
# =====================================================================
set -u
export LC_ALL=C

MAX=${1:-12}
[ "$MAX" -gt "$(nproc)" ] && MAX=$(nproc)
HILOS=""
for h in 1 2 4 6 8 12; do [ "$h" -le "$MAX" ] && HILOS="$HILOS,$h"; done
HILOS=${HILOS#,}

# Casos:  nombre  n  M  P          (densidad 0.5, semilla 1)
CASOS_P=("S 50 200 12" "S 50 200 120" "M 200 1000 12")
CASOS_1=("M 200 1000 1" "L 500 4000 1")

FECHA=$(date +%Y%m%d_%H%M)
DIR="resultados/puntos_${FECHA}"
mkdir -p "$DIR"
echo "== Medidas con varios puntos | hilos: $HILOS | resultados en $DIR =="

# --- 0. Compilación y comprobación de -P ------------------------------
make clean > /dev/null 2>&1
if ! make pp > "$DIR/compilacion.txt" 2>&1; then
    echo "ERROR: no compila. Mira $DIR/compilacion.txt"; exit 1
fi
if ! ./pp grad -f ejemplo.txt -P 2 -p 1 -R 1 -it 1 > /dev/null 2>&1; then
    echo "ERROR: este ./pp no admite -P (hace falta la v4 o posterior)"; exit 1
fi

{
  echo "### Fecha";            date
  echo "### Maquina";          hostname; uname -a
  echo "### Nucleos";          echo "nproc=$(nproc)  max_hilos_usados=$MAX"
  echo "### Compilador";       gcc --version | head -1
  echo "### Variables OMP";    env | grep '^OMP_' || echo "(ninguna)"
  echo "### Carga al empezar"; uptime
  echo "### Usuarios conectados"; who 2>/dev/null | wc -l
} > "$DIR/entorno.txt"
vmstat -t 5 > "$DIR/vmstat.txt" 2>&1 &
PID_VMSTAT=$!
if [ -x /usr/bin/time ]; then TIEMPO="/usr/bin/time -v -o"; else TIEMPO=""; fi

# --- 1. Escalabilidad con P puntos ------------------------------------
for caso in "${CASOS_P[@]}"; do
    read -r NOM N M P <<< "$caso"
    echo "   escalabilidad $NOM (n=$N, M=$M, P=$P) ... $(uptime | sed 's/.*load average/carga/')"
    echo "$NOM P=$P inicio: $(uptime)" >> "$DIR/carga.txt"
    CMD="./pp grad -r $N $M -P $P -d 0.5 -s 1 -p $HILOS -R 5 -csv $DIR/puntos.csv -v"
    if [ -n "$TIEMPO" ]; then
        $TIEMPO "$DIR/recursos_${NOM}_P$P.txt" $CMD > "$DIR/salida_${NOM}_P$P.txt" 2>&1
    else
        $CMD > "$DIR/salida_${NOM}_P$P.txt" 2>&1
    fi
    echo "$NOM P=$P fin:    $(uptime)" >> "$DIR/carga.txt"
done

# --- 2. Anidado: 3 ejecuciones, sin afinidad y con spread,close -------
anidado() {   # $1 = fichero CSV
    for r in 1 2 3; do
        for caso in "${CASOS_P[@]}"; do
            read -r NOM N M P <<< "$caso"
            ./pp grad -r $N $M -P $P -d 0.5 -s 1 -p $MAX -R 5 \
                -V omp_anidado,omp_anidado_pv -csv "$1" > /dev/null 2>&1
        done
        for caso in "${CASOS_1[@]}"; do
            read -r NOM N M P <<< "$caso"
            ./pp grad -r $N $M -P $P -d 0.5 -s 1 -p $MAX -R 5 \
                -V omp_anidado -csv "$1" > /dev/null 2>&1
        done
    done
}
echo "   anidado sin afinidad (3 ejecuciones) ... $(uptime | sed 's/.*load average/carga/')"
echo "anidado sin afinidad inicio: $(uptime)" >> "$DIR/carga.txt"
anidado "$DIR/anidado.csv"
echo "   anidado spread,close (3 ejecuciones) ... $(uptime | sed 's/.*load average/carga/')"
echo "anidado spread,close inicio: $(uptime)" >> "$DIR/carga.txt"
OMP_PLACES=cores OMP_PROC_BIND=spread,close anidado "$DIR/anidado_spread.csv"
echo "anidado fin: $(uptime)" >> "$DIR/carga.txt"

kill "$PID_VMSTAT" 2> /dev/null
echo "Carga al terminar: $(uptime)" >> "$DIR/entorno.txt"

# --- 3. Resumen --------------------------------------------------------
{
echo "MEDIDAS CON VARIOS PUNTOS - $(date) - $(hostname)"
sed 's/up .*load average:/carga:/' "$DIR/carga.txt" | sed 's/^/  /'

# Escalabilidad: speedup por hilos de cada versión, para cada (n, P)
awk -F, -v MAX="$MAX" '
    NR == 1 { next }
    { k = $2 " " $16; ver = $6; h = $7 + 0; sp = $11
      if (!(k in vista)) { vista[k] = 1; ks[++nk] = k; mon[k] = $4 }
      if ($15 + 0 >= 1e-9) fallos++
      if (ver == "secuencial") { tseq[k] = $10; next }
      if (ver ~ /anidado/) {
          if (h == MAX) anid[k, ver] = anid[k, ver] sprintf(" %sx%s=%.2f", $8, $9, sp)
          next
      }
      if (!(ver in vv)) { vv[ver] = 1; vs[++nv] = ver }
      if (!(h in hh)) { hh[h] = 1; hs[++nh] = h }
      SP[k, ver, h] = sp
    }
    END {
      for (i = 1; i <= nh; i++) for (j = i + 1; j <= nh; j++) if (hs[j] < hs[i]) { t = hs[i]; hs[i] = hs[j]; hs[j] = t }
      for (c = 1; c <= nk; c++) {
          k = ks[c]; split(k, a, " ")
          printf "\nCaso n=%s M=%s P=%s | T secuencial = %s s | speedup por hilos:\n", a[1], mon[k], a[2], tseq[k]
          printf "  %-14s", "version"; for (i = 1; i <= nh; i++) printf " %6s", hs[i]; printf "\n"
          for (q = 1; q <= nv; q++) {
              printf "  %-14s", vs[q]
              for (i = 1; i <= nh; i++) { x = SP[k, vs[q], hs[i]]; if (x == "") printf " %6s", "-"; else printf " %6.2f", x }
              printf "\n"
          }
          printf "  omp_anidado    con %s hilos (ext x int = speedup):%s\n", MAX, anid[k, "omp_anidado"]
          printf "  omp_anidado_pv con %s hilos (ext x int = speedup):%s\n", MAX, anid[k, "omp_anidado_pv"]
      }
      printf "\nFilas con error > 1e-9 (escalabilidad): %d\n", fallos + 0
    }' "$DIR/puntos.csv"

# Anidado: mediana de las 3 ejecuciones (y mínimo-máximo) de cada reparto
for f in anidado anidado_spread; do
    [ -f "$DIR/$f.csv" ] || continue
    echo
    if [ "$f" = anidado ]; then echo "== Anidado sin afinidad, $MAX hilos: mediana (min-max) de 3"
    else echo "== Anidado con OMP_PLACES=cores OMP_PROC_BIND=spread,close, $MAX hilos: mediana (min-max) de 3"; fi
    awk -F, '
        NR == 1 || $6 == "secuencial" { next }
        { k = $2 "|" $16 "|" $6 "|" $8 "x" $9
          if (!(k in nv)) ks[++nk] = k
          v[k, ++nv[k]] = $11
          if ($15 + 0 >= 1e-9) fallos++ }
        END {
          for (c = 1; c <= nk; c++) {
              k = ks[c]; m = nv[k]
              for (i = 1; i <= m; i++) x[i] = v[k, i] + 0
              for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++) if (x[j] < x[i]) { t = x[i]; x[i] = x[j]; x[j] = t }
              split(k, a, "|")
              if (a[1] "|" a[2] "|" a[3] != ant) { printf "  n=%s P=%s %s:\n", a[1], a[2], a[3]; ant = a[1] "|" a[2] "|" a[3] }
              printf "     %-6s %6.2f  (%.2f-%.2f)\n", a[4], x[int((m + 1) / 2)], x[1], x[m]
          }
          printf "  Filas con error > 1e-9: %d\n", fallos + 0
        }' "$DIR/$f.csv"
done
} > "$DIR/resumen.txt"

tar czf "resultados_puntos_${FECHA}.tar.gz" -C resultados "puntos_${FECHA}"
cat "$DIR/resumen.txt"
echo
echo "Listo. Pasa el fichero resultados_puntos_${FECHA}.tar.gz (o la carpeta $DIR)."
