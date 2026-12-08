NVCC = nvcc
NVCC_FLAGS = -O3 -std=c++17
TARGET = scale_app
SRC = src/main.cu src/kernel.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
