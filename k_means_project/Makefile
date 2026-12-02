NVCC      = nvcc
CXXFLAGS  = -O3 -std=c++17 -arch=native
CPP_FLAGS = -O3 -std=c++17 -Xcompiler -Wall
TARGET    = KMeans

CU_SRCS   = main.cu gpu1.cu gpu2.cu
CPP_SRCS  = io.cpp cpu.cpp
OBJS      = $(CU_SRCS:.cu=.o) $(CPP_SRCS:.cpp=.o)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(CXXFLAGS) $(OBJS) -o $(TARGET)

%.o: %.cu common.h
	$(NVCC) $(CXXFLAGS) -c $< -o $@

%.o: %.cpp common.h
	$(NVCC) $(CPP_FLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) test_cpu out_*.txt *.o
