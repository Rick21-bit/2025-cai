CC = gcc
CFLAGS = -Wall -O2
TF_CFLAGS = -I/usr/local/include/tensorflow/c
TF_LDFLAGS = -L/usr/local/lib -ltensorflow

TARGET = cai_infer
SRC = src/inference.c

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(TF_CFLAGS) $(SRC) -o $(TARGET) $(TF_LDFLAGS)

clean:
	rm -f $(TARGET) *.o

.PHONY: clean
