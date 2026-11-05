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

clean:
	rm -f pp *.o

.PHONY: prueba clean