#!/bin/bash
# =====================================================================
#  comparar_versiones.sh - Mide dos versiones del código seguidas, con
#  el mismo medir_version.sh, y lo deja todo en un único fichero.
#
#  Cada versión va en su propia carpeta con su código (Makefile, *.c,
#  *.h, ejemplo.txt). Por ejemplo, desde la raíz del repo:
#       mkdir -p ../comparacion/v1 ../comparacion/v2
#       git archive bb49af3 | tar -x -C ../comparacion/v1
#       git archive main    | tar -x -C ../comparacion/v2
#       cd ../comparacion
#       <ruta del repo>/herramientas/comparar_versiones.sh v1 v2
#
#  Sin argumentos usa las carpetas v1 y v2 del directorio actual.
#
#  Al terminar deja en el directorio actual:
#       resultados_comparacion.tar.gz   -> todos los resultados
#       resumen.txt                      -> resumen para copiar si no se
#                                           puede descargar el fichero
# =====================================================================
export LC_ALL=C
MEDIR="$(cd "$(dirname "$0")/.." && pwd)/medir_version.sh"
[ -x "$MEDIR" ] || { echo "ERROR: no encuentro $MEDIR"; exit 1; }
[ $# -eq 0 ] && set -- v1 v2
MAX=12; [ "$MAX" -gt "$(nproc)" ] && MAX=$(nproc)   # nunca mas hilos que nucleos

# --- Comprobaciones previas ------------------------------------------
for c in gcc make tar awk; do
    command -v $c > /dev/null || { echo "ERROR: falta '$c' en el servidor."; exit 1; }
done
for v in "$@"; do
    [ -f "$v/Makefile" ] || { echo "ERROR: '$v' no es una carpeta con codigo (falta Makefile)."; exit 1; }
done
CARGA=$(cut -d' ' -f1 /proc/loadavg)
echo "Carga actual del servidor: $CARGA  (usuarios conectados: $(who | wc -l))"
if awk -v c="$CARGA" 'BEGIN { exit !(c > 2) }'; then
    echo "AVISO: el servidor esta ocupado (carga > 2). Los tiempos saldran peor."
    echo "       Pulsa Ctrl+C para cancelar y probar mas tarde, o espera 10 s para seguir."
    sleep 10
fi
echo "Duracion aproximada: 7-10 minutos por version. No cierres la sesion"
echo "(o lanzalo con: nohup $0 $* > medida.log 2>&1 &)."
echo

# --- Medidas ---------------------------------------------------------
INICIO=$(date +%s)
for v in "$@"; do
    nom=$(basename "$v")
    echo "################  MIDIENDO $nom  ################"
    ( cd "$v" && "$MEDIR" "$nom" "$MAX" ) 2>&1 | tee "$nom.log"
    echo
done
MINUTOS=$(( ($(date +%s) - INICIO) / 60 ))

# --- Resumen compacto -------------------------------------------------
resumir() {   # $1 = carpeta de la version
    local v=$1 nom csv dir
    nom=$(basename "$v")
    csv=$(ls -t "$v"/resultados/"$nom"_*/tiempos.csv 2>/dev/null | head -1)
    echo "==================== $nom ===================="
    if [ -z "$csv" ]; then echo "(sin resultados: mira $nom.log)"; return; fi
    dir=$(dirname "$csv")
    grep -h "correccion:" "$nom.log" | sed 's/^ *//'
    grep -h "inicio\|fin" "$dir/carga.txt" | sed 's/up .*load average:/carga:/' | sed 's/^/  /'
    awk -F, -v MAX="$MAX" '
        NR == 1 { next }
        { n = $2; ver = $6; h = $7 + 0; sp = $11; des = $14; err = $15 + 0
          if (!(n in vista)) { vista[n] = 1; ns[++nn] = n; mon[n] = $4 }
          if (err >= 1e-9) fallos++
          if (ver == "secuencial") { if (!(n in tseq)) tseq[n] = $10; next }
          if (ver == "omp_anidado") {
              if (h == MAX) anid[n] = anid[n] sprintf(" %sx%s=%.2f", $8, $9, sp)
              next
          }
          if (!(ver in vv)) { vv[ver] = 1; vs[++nv] = ver }
          if (!(h in hh)) { hh[h] = 1; hs[++nh] = h }
          SP[n, ver, h] = sp
          if (des > dmax[n]) dmax[n] = des
        }
        END {
          for (i = 1; i <= nh; i++) for (j = i + 1; j <= nh; j++) if (hs[j] < hs[i]) { t = hs[i]; hs[i] = hs[j]; hs[j] = t }
          for (c = 1; c <= nn; c++) {
              n = ns[c]
              printf "\nCaso n=%s M=%s | T secuencial = %s s | speedup por hilos:\n", n, mon[n], tseq[n]
              printf "  %-13s", "version"; for (i = 1; i <= nh; i++) printf " %6s", hs[i]; printf "\n"
              for (k = 1; k <= nv; k++) {
                  printf "  %-13s", vs[k]
                  for (i = 1; i <= nh; i++) { x = SP[n, vs[k], hs[i]]; if (x == "") printf " %6s", "-"; else printf " %6.2f", x }
                  printf "\n"
              }
              printf "  anidado con %s hilos (ext x int = speedup):%s\n", MAX, anid[n]
              printf "  desequilibrio maximo (versiones de 1 nivel): %.2f\n", dmax[n]
          }
          printf "\nFilas con error > 1e-9: %d\n", fallos + 0
        }' "$csv"
    echo
    sed -n '/^Uso de recursos/,/^Listo\./p' "$nom.log" | grep -v '^Listo\.'
    echo
}

{
  echo "RESULTADOS $* - $(date) - $(hostname) - duracion ${MINUTOS} min"
  for v in "$@"; do resumir "$v"; done
} > resumen.txt

# --- Empaquetar todo en un único fichero ------------------------------
rm -rf salida && mkdir salida
for v in "$@"; do
    nom=$(basename "$v")
    cp "$v"/resultados_"$nom"_*.tar.gz "$nom.log" salida/ 2>/dev/null
done
cp resumen.txt salida/
tar czf resultados_comparacion.tar.gz salida

cat resumen.txt
echo
echo "=============================================================="
echo " LISTO. Resultados en:"
echo "    $(pwd)/resultados_comparacion.tar.gz"
echo " Si no puedes descargarlo, copia el resumen de la pantalla."
echo "=============================================================="
