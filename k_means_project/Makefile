NVCC = nvcc
CXXFLAGS = -O3 -std=c++17
TARGET = KMeans
SRCS = main.cu io.cpp cpu.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) common.h
	$(NVCC) $(CXXFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET) test_cpu out_*.txt *.o
