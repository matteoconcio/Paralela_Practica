CC     = gcc
# Optimización del compilador. v4: -O2. v5 (mejora B9): -O3 -march=native.
# Para compilar como la v4 sin tocar el fichero: make OPT=-O2
OPT    = -O3 -march=native
CFLAGS = $(OPT) -fopenmp -Wall -Wextra -std=gnu11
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

clean:
	rm -f pp *.o

.PHONY: prueba clean