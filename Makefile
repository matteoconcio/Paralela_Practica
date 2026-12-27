CC     = gcc
CFLAGS = -O2 -fopenmp -Wall -Wextra -std=gnu11
LDLIBS = -lm
OBJ    = main.o sistema.o gradiente.o jacobiano.o

pp: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDLIBS)

%.o: %.c sistema.h
	$(CC) $(CFLAGS) -c $<

# Validación con los ejemplos del enunciado
prueba: pp
	./pp grad -f ejemplo.txt         -p 2,4 -R 1 -it 1000
	./pp jac  -f sistema_ejemplo.txt -p 2,4 -R 1 -it 1000
	./pp grad -r 200 1000   -ent     -p 2,4 -R 1 -it 1
	./pp jac  -r 200 3 1000 -ent     -p 2,4 -R 1 -it 1

# ---------------- GPU con CUDA: make gpu -> ./pp_gpu ----------------
# ./pp_gpu es ./pp más el gradiente en la GPU. ./pp no cambia y no necesita CUDA.
# CUDA_ARCH: sm_75 = compute capability 7.5 (RTX 2080 Ti de luna).
# -Xptxas -v muestra registros y memoria por hilo de cada kernel.
NVCC      = nvcc
CUDA_ARCH = sm_75
NVFLAGS   = -O2 -arch=$(CUDA_ARCH) -Xptxas -v
GPU_OBJ   = main_gpu.o sistema.o gradiente.o jacobiano.o gradiente_cuda.o

gpu: pp_gpu

pp_gpu: $(GPU_OBJ)
	$(NVCC) -arch=$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ $(GPU_OBJ) $(LDLIBS)

main_gpu.o: main.c sistema.h gpu.h
	$(CC) $(CFLAGS) -DUSE_CUDA -c main.c -o $@

gradiente_cuda.o: gradiente_cuda.cu sistema.h gpu.h
	$(NVCC) $(NVFLAGS) -c gradiente_cuda.cu -o $@

# Validación en la GPU con el ejemplo del enunciado y una función aleatoria:
# los dos kernels, y cuda_bloque con los exponentes traspuestos (-tras)
prueba_gpu: pp_gpu
	./pp_gpu grad -f ejemplo.txt   -V cuda_hilo,cuda_bloque       -b 32,64       -R 1 -it 1000
	./pp_gpu grad -r 200 1000      -V cuda_hilo,cuda_bloque       -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000      -V cuda_bloque -tras          -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000      -V cuda_hilo,cuda_bloque -tras -pin -b 128   -R 1 -it 3
	./pp_gpu grad -r 200 1000 -ent -V cuda_hilo,cuda_bloque       -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000 -ent -V cuda_bloque -tras          -b 128         -R 1 -it 3

clean:
	rm -f pp pp_gpu *.o

.PHONY: prueba gpu prueba_gpu clean