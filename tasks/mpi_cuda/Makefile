ARCH = sm_60
HOST_COMP = mpicc
CXX = g++
MPICXX = mpicxx
NVCC = nvcc
CXXFLAGS = -O3 -std=c++11 -ffp-contract=off -Wall -Wextra
HEADERS = src/measure.hpp src/domain.hpp src/geometry.hpp

.PHONY: all cpu check_cc35
all: cpu bin/gpu
cpu: bin/seq bin/omp bin/mpi bin/hybrid bin/seq_original bin/compare

bin:
	mkdir -p bin
bin/seq: src/seq.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/omp: src/cpu.cpp $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@
bin/mpi: src/cpu.cpp $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) -Wno-unknown-pragmas -DUSE_MPI $< -o $@
bin/hybrid: src/cpu.cpp $(HEADERS) | bin
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI -fopenmp $< -o $@
bin/seq_original: ../sequential/main_seq.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/compare: src/compare.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@
bin/gpu: src/gpu.cu $(HEADERS) | bin
	$(NVCC) -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) --fmad=false -Xcompiler -ffp-contract=off -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 $< -lstdc++ -lm -o $@
check_cc35: | bin
	$(NVCC) -O3 -std=c++11 -arch=sm_35 -ccbin $(HOST_COMP) --fmad=false -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 -c src/gpu.cu -o bin/cc35-check.o
