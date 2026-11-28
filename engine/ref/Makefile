CXX ?= g++
CXXFLAGS = -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Iinclude
all: build/test_core build/layer_probe build/w4_probe
build/%: tests/%.cpp $(wildcard include/mref/*.hpp) | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/%: tools/%.cpp $(wildcard include/mref/*.hpp) | build
	$(CXX) $(CXXFLAGS) $< -o $@
build: ; mkdir -p build
test: build/test_core ; ./build/test_core
clean: ; rm -rf build
