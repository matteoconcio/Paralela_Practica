#!/bin/bash
# =================================================================
#  Batería de experimentos OpenMP - ejecutar EN EL SERVIDOR DE PRÁCTICAS
#  Uso:  chmod +x experimentos.sh && ./experimentos.sh
# =================================================================
set -e
make clean && make

# Hilos a probar: ajustar al nº de núcleos del servidor (ver entorno.txt)
HILOS=1,2,4,6,8
CSV=resultados.csv
rm -f "$CSV"

# ---- 0) Entorno de simulación (para el apartado 5a de la memoria) ----
{ echo "== CPU ==";        lscpu
  echo; echo "== nproc ==";    nproc
  echo; echo "== Memoria =="; free -h
  echo; echo "== Compilador =="; gcc --version | head -1
  echo "Flags: -O2 -fopenmp"; } > entorno.txt

# ---- 1) Validación con los ejemplos del enunciado ----
./pp grad -f ejemplo.txt         -p 2 -R 1 -it 10 | tee validacion_gradiente.txt
./pp jac  -f sistema_ejemplo.txt -p 2 -R 1 -it 10 | tee validacion_jacobiano.txt

# ---- 2) Gradiente: escalabilidad con hilos y con tamaño ----
for N in 50 100 200 400; do
    ./pp grad -r $N $N -p $HILOS -csv "$CSV" | tee "grad_${N}x${N}.txt"
done

# ---- 3) Gradiente: forma del problema (para el estudio de anidado) ----
./pp grad -r 400 50  -p $HILOS -csv "$CSV" | tee grad_400x50.txt   # muchas variables
./pp grad -r 50  400 -p $HILOS -csv "$CSV" | tee grad_50x400.txt   # muchos monomios

# ---- 4) Gradiente: planificación con carga irregular (polinomio disperso) ----
./pp grad -r 200 200 -d 0.1 -p $HILOS -csv "$CSV" -v | tee grad_disperso.txt

# ---- 5) Jacobiano: varios tamaños (n variables, NEQ ecuaciones, K monomios) ----
./pp jac -r 100 10  50  -p $HILOS -csv "$CSV" | tee jac_100_10_50.txt    # pocas ecuaciones
./pp jac -r 100 100 50  -p $HILOS -csv "$CSV" | tee jac_100_100_50.txt
./pp jac -r 200 50  100 -p $HILOS -csv "$CSV" | tee jac_200_50_100.txt

echo "Hecho. Resultados en $CSV y en los .txt"