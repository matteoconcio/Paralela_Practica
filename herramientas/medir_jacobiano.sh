#!/bin/bash
# =====================================================================
#  medir_jacobiano.sh - Mide la matriz Jacobiana (apartado 2.1.3) con
#  pocas y con muchas ecuaciones, para ver cuándo basta con repartir
#  el bucle de ecuaciones y cuándo hace falta collapse o el anidado.
#
#  Ejecutar EN EL SERVIDOR, dentro de la carpeta del código (Makefile):
#       nohup bash herramientas/medir_jacobiano.sh > jacobiano.log 2>&1 &
#       bash herramientas/medir_jacobiano.sh 8      (máximo 8 hilos)
#
#  Casos (densidad 0.5, semilla 1). Todos hacen casi el mismo trabajo
#  (n * n * monomios totales, unos 80 millones de productos por
#  Jacobiano); solo cambia cómo se reparte entre ecuaciones:
#       J2    n = 200,   2 ecuaciones de 1000 monomios
#       J4    n = 200,   4 ecuaciones de  500 monomios
#       J12   n = 200,  12 ecuaciones de  167 monomios
#       J120  n =  50, 120 ecuaciones de  267 monomios
#
#  Partes:
#   1. Escalabilidad: versiones de un nivel con 1-12 hilos.
#   2. Anidado (ecuaciones x variables) con el máximo de hilos, todos
#      los repartos, 3 ejecuciones sin variables OMP_ y 3 con
#      OMP_PLACES=cores OMP_PROC_BIND=spread,close.
#
#  Genera resultados/jacobiano_<fecha>/ (CSV, salidas, resumen.txt) y
#  resultados_jacobiano_<fecha>.tar.gz con lo mismo.
# =====================================================================
set -u
export LC_ALL=C

MAX=${1:-12}
[ "$MAX" -gt "$(nproc)" ] && MAX=$(nproc)
HILOS=""
for h in 1 2 4 6 8 12; do [ "$h" -le "$MAX" ] && HILOS="$HILOS,$h"; done
HILOS=${HILOS#,}

# Casos:  nombre  n  ecuaciones  monomios_por_ecuacion
CASOS=("J2 200 2 1000" "J4 200 4 500" "J12 200 12 167" "J120 50 120 267")
UN_NIVEL="omp_basico,omp_collapse,omp_sections,omp_static,omp_dynamic,omp_guided"

FECHA=$(date +%Y%m%d_%H%M)
DIR="resultados/jacobiano_${FECHA}"
mkdir -p "$DIR"
echo "== Medidas del Jacobiano | hilos: $HILOS | resultados en $DIR =="

# --- 0. Compilación y comprobación con el sistema del enunciado -------
make clean > /dev/null 2>&1
if ! make pp > "$DIR/compilacion.txt" 2>&1; then
    echo "ERROR: no compila. Mira $DIR/compilacion.txt"; exit 1
fi
./pp jac -f sistema_ejemplo.txt -p 2,4 -R 1 -it 1000 > "$DIR/prueba_enunciado.txt" 2>&1
if grep -q FALLO "$DIR/prueba_enunciado.txt"; then
    echo "ERROR: el ejemplo del enunciado falla. Mira $DIR/prueba_enunciado.txt"; exit 1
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

# --- 1. Escalabilidad de las versiones de un nivel --------------------
for caso in "${CASOS[@]}"; do
    read -r NOM N K M <<< "$caso"
    echo "   escalabilidad $NOM (n=$N, ecuaciones=$K, monomios/ec=$M) ... $(uptime | sed 's/.*load average/carga/')"
    echo "$NOM inicio: $(uptime)" >> "$DIR/carga.txt"
    CMD="./pp jac -r $N $K $M -d 0.5 -s 1 -p $HILOS -R 5 -V $UN_NIVEL -csv $DIR/jacobiano.csv -v"
    if [ -n "$TIEMPO" ]; then
        $TIEMPO "$DIR/recursos_$NOM.txt" $CMD > "$DIR/salida_$NOM.txt" 2>&1
    else
        $CMD > "$DIR/salida_$NOM.txt" 2>&1
    fi
    echo "$NOM fin:    $(uptime)" >> "$DIR/carga.txt"
done

# --- 2. Anidado: 3 ejecuciones, sin afinidad y con spread,close -------
anidado() {   # $1 = fichero CSV
    for r in 1 2 3; do
        for caso in "${CASOS[@]}"; do
            read -r NOM N K M <<< "$caso"
            ./pp jac -r $N $K $M -d 0.5 -s 1 -p $MAX -R 5 \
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
echo "MEDIDAS DEL JACOBIANO - $(date) - $(hostname)"
sed 's/up .*load average:/carga:/' "$DIR/carga.txt" | sed 's/^/  /'

# Escalabilidad: speedup por hilos y desequilibrio con el máximo de hilos
awk -F, -v MAX="$MAX" '
    NR == 1 { next }
    { k = $2 " " $3; ver = $6; h = $7 + 0
      if (!(k in vista)) { vista[k] = 1; ks[++nk] = k; mon[k] = $4 }
      if ($15 + 0 >= 1e-9) fallos++
      if (ver == "secuencial") { tseq[k] = $10; next }
      if (!(ver in vv)) { vv[ver] = 1; vs[++nv] = ver }
      if (!(h in hh)) { hh[h] = 1; hs[++nh] = h }
      SP[k, ver, h] = $11
      if (h == MAX) DQ[k, ver] = $14
    }
    END {
      for (i = 1; i <= nh; i++) for (j = i + 1; j <= nh; j++) if (hs[j] < hs[i]) { t = hs[i]; hs[i] = hs[j]; hs[j] = t }
      for (c = 1; c <= nk; c++) {
          k = ks[c]; split(k, a, " ")
          printf "\nn=%s ecuaciones=%s monomios=%s | T secuencial = %s s | speedup por hilos:\n", a[1], a[2], mon[k], tseq[k]
          printf "  %-14s", "version"; for (i = 1; i <= nh; i++) printf " %6s", hs[i]; printf "   deseq(%s)\n", MAX
          for (q = 1; q <= nv; q++) {
              printf "  %-14s", vs[q]
              for (i = 1; i <= nh; i++) { x = SP[k, vs[q], hs[i]]; if (x == "") printf " %6s", "-"; else printf " %6.2f", x }
              printf "   %s\n", DQ[k, vs[q]]
          }
      }
      printf "\nFilas con error > 1e-9 (escalabilidad): %d\n", fallos + 0
    }' "$DIR/jacobiano.csv"

# Anidado: mediana de las 3 ejecuciones (y mínimo-máximo) de cada reparto
for f in anidado anidado_spread; do
    [ -f "$DIR/$f.csv" ] || continue
    echo
    if [ "$f" = anidado ]; then echo "== Anidado ecuaciones x variables sin afinidad, $MAX hilos: mediana (min-max) de 3"
    else echo "== Anidado ecuaciones x variables con OMP_PLACES=cores OMP_PROC_BIND=spread,close, $MAX hilos: mediana (min-max) de 3"; fi
    awk -F, '
        NR == 1 || $6 == "secuencial" { next }
        { k = $2 "|" $3 "|" $8 "x" $9
          if (!(k in nv)) ks[++nk] = k
          v[k, ++nv[k]] = $11; d[k] = $14
          if ($15 + 0 >= 1e-9) fallos++ }
        END {
          for (c = 1; c <= nk; c++) {
              k = ks[c]; m = nv[k]
              for (i = 1; i <= m; i++) x[i] = v[k, i] + 0
              for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++) if (x[j] < x[i]) { t = x[i]; x[i] = x[j]; x[j] = t }
              split(k, a, "|")
              if (a[1] "|" a[2] != ant) { printf "  n=%s ecuaciones=%s:\n", a[1], a[2]; ant = a[1] "|" a[2] }
              printf "     %-6s %6.2f  (%.2f-%.2f)  deseq %s\n", a[3], x[int((m + 1) / 2)], x[1], x[m], d[k]
          }
          printf "  Filas con error > 1e-9: %d\n", fallos + 0
        }' "$DIR/$f.csv"
done
} > "$DIR/resumen.txt"

tar czf "resultados_jacobiano_${FECHA}.tar.gz" -C resultados "jacobiano_${FECHA}"
cat "$DIR/resumen.txt"
echo
echo "Listo. Pasa el fichero resultados_jacobiano_${FECHA}.tar.gz (o la carpeta $DIR)."
