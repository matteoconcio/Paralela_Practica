# Nivel de optimización de gcc y nvcc: make OPT=-O3 (o -O0, -O1, -O2).
# El programa muestra al empezar con qué nivel se compiló. Si OPT cambia,
# .opt cambia y todo se recompila solo (no hace falta make clean).
OPT    ?= -O2
CC     = gcc
CFLAGS = $(OPT) -fopenmp -Wall -Wextra -std=gnu11 -DOPT_NIVEL=\"$(OPT)\"
LDLIBS = -lm
OBJ    = main.o sistema.o gradiente.o jacobiano.o

pp: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDLIBS)

%.o: %.c sistema.h .opt
	$(CC) $(CFLAGS) -c $<

# Guarda el OPT de la última compilación; solo se reescribe si cambia.
.opt: FORCE
	@echo '$(OPT)' | cmp -s - $@ || echo '$(OPT)' > $@
FORCE:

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
# OPT se aplica al código de la CPU (-O) y al de la GPU (-Xptxas -O).
NVCC      = nvcc
CUDA_ARCH = sm_75
NVFLAGS   = $(OPT) -arch=$(CUDA_ARCH) -Xptxas -v -Xptxas $(OPT)
GPU_OBJ   = main_gpu.o sistema.o gradiente.o jacobiano.o gradiente_cuda.o

gpu: pp_gpu

pp_gpu: $(GPU_OBJ)
	$(NVCC) -arch=$(CUDA_ARCH) -Xcompiler -fopenmp -o $@ $(GPU_OBJ) $(LDLIBS)

main_gpu.o: main.c sistema.h gpu.h .opt
	$(CC) $(CFLAGS) -DUSE_CUDA -c main.c -o $@

gradiente_cuda.o: gradiente_cuda.cu sistema.h gpu.h .opt
	$(NVCC) $(NVFLAGS) -c gradiente_cuda.cu -o $@

# Validación en la GPU con los ejemplos del enunciado y funciones aleatorias:
# los dos kernels, y cuda_bloque con los exponentes traspuestos (-tras),
# en el gradiente y (desde cuda_v3) en el Jacobiano
prueba_gpu: pp_gpu
	./pp_gpu grad -f ejemplo.txt   -V cuda_hilo,cuda_bloque       -b 32,64       -R 1 -it 1000
	./pp_gpu grad -r 200 1000      -V cuda_hilo,cuda_bloque       -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000      -V cuda_bloque -tras          -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000      -V cuda_hilo,cuda_bloque -tras -pin -b 128   -R 1 -it 3
	./pp_gpu grad -r 200 1000 -ent -V cuda_hilo,cuda_bloque       -b 32,128,1024 -R 1 -it 3
	./pp_gpu grad -r 200 1000 -ent -V cuda_bloque -tras          -b 128         -R 1 -it 3
	./pp_gpu jac  -f sistema_ejemplo.txt -V cuda_hilo,cuda_bloque -b 32,64      -R 1 -it 1000
	./pp_gpu jac  -r 200 3 1000 -ent -V cuda_hilo,cuda_bloque     -b 32,128,1024 -R 1 -it 3
	./pp_gpu jac  -r 200 3 1000 -ent -V cuda_bloque -tras -pin    -b 128         -R 1 -it 3

# ---------------- Revisión de la memoria: make revision ----------------
# pp_asan: ./pp compilado con -O3 y AddressSanitizer + UndefinedBehaviorSanitizer
# (gcc). Avisa de fugas, accesos fuera de un array, memoria usada después de
# liberarla, variables sin inicializar en punteros y comportamiento indefinido.
# Se para en el primer error (código de salida distinto de 0).
ASANFLAGS = -O3 -g -fno-omit-frame-pointer -fopenmp -Wall -Wextra -std=gnu11 \
            -fsanitize=address,undefined -fno-sanitize-recover=all \
            -DOPT_NIVEL='"-O3 con sanitizers"'
ASAN_ENV  = ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
            UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1

pp_asan: main.c sistema.c gradiente.c jacobiano.c sistema.h
	$(CC) $(ASANFLAGS) -o $@ main.c sistema.c gradiente.c jacobiano.c $(LDLIBS)

revision: pp_asan
	$(ASAN_ENV) ./pp_asan grad -f ejemplo.txt         -p 2,4 -R 1 -it 10
	$(ASAN_ENV) ./pp_asan jac  -f sistema_ejemplo.txt -p 2,4 -R 1 -it 10
	$(ASAN_ENV) ./pp_asan grad -r 60 300              -p 2,4 -R 1 -it 1
	$(ASAN_ENV) ./pp_asan jac  -r 40 3 200 -ent       -p 2,4 -R 1 -it 1
	$(ASAN_ENV) ./pp_asan grad -r 40 200 -P 4         -p 2,4 -R 1 -it 1

# compute-sanitizer (NVIDIA) sobre ./pp_gpu, solo los kernels de la GPU y con
# funciones pequeñas (va mucho más lento). Los tiempos no valen.
#  memcheck:  accesos fuera de lo reservado con cudaMalloc y fugas en la GPU
#  racecheck: carreras en la memoria compartida (reducción de cuda_bloque)
#  initcheck: lecturas de memoria de la GPU sin inicializar
#  synccheck: __syncthreads() mal colocados
SANITIZER = compute-sanitizer --error-exitcode 1
GPU_REV   = -V cuda_hilo,cuda_bloque -b 32,128 -R 1 -it 1

revision_gpu: pp_gpu
	$(SANITIZER) --tool memcheck --leak-check full ./pp_gpu grad -f ejemplo.txt $(GPU_REV)
	$(SANITIZER) --tool memcheck --leak-check full ./pp_gpu grad -r 50 200 $(GPU_REV)
	$(SANITIZER) --tool memcheck --leak-check full ./pp_gpu grad -r 50 200 -tras -pin $(GPU_REV)
	$(SANITIZER) --tool racecheck ./pp_gpu grad -r 50 200 $(GPU_REV)
	$(SANITIZER) --tool initcheck ./pp_gpu grad -r 50 200 -tras $(GPU_REV)
	$(SANITIZER) --tool synccheck ./pp_gpu grad -r 50 200 $(GPU_REV)
	$(SANITIZER) --tool memcheck --leak-check full ./pp_gpu jac -r 30 3 100 $(GPU_REV)
	$(SANITIZER) --tool memcheck --leak-check full ./pp_gpu jac -r 30 3 100 -tras -pin $(GPU_REV)
	$(SANITIZER) --tool racecheck ./pp_gpu jac -r 30 3 100 $(GPU_REV)

# make prueba con los cuatro niveles de optimización, uno detrás de otro
prueba_niveles:
	for o in -O0 -O1 -O2 -O3; do $(MAKE) --no-print-directory prueba OPT=$$o || exit 1; done

# lo mismo con make prueba_gpu (./pp_gpu)
prueba_niveles_gpu:
	for o in -O0 -O1 -O2 -O3; do $(MAKE) --no-print-directory prueba_gpu OPT=$$o || exit 1; done

clean:
	rm -f pp pp_gpu pp_asan *.o .opt

.PHONY: prueba gpu prueba_gpu revision revision_gpu prueba_niveles prueba_niveles_gpu clean FORCE