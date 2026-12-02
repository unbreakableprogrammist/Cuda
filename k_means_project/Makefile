NVCC = nvcc
CXXFLAGS = -O3 -std=c++17 -arch=native
TARGET = KMeans
SRCS = main.cu io.cpp cpu.cpp gpu1.cu gpu2.cu

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) common.h
	$(NVCC) $(CXXFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET) test_cpu out_*.txt *.o