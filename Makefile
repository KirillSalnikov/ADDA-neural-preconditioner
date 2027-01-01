PYTHON ?= python3
CXX ?= g++
JOBS ?= 4
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 3
export OMP_NUM_THREADS = 3
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: all solver fixed fast test check release-test figures report example
all: solver build/project.so

solver:
	$(MAKE) -C vendor/adda/src -j$(JOBS) seq OPTIONS=NO_GITHASH

fixed: build/project.so
	$(PYTHON) -m tools.build_fixed
	$(MAKE) -C build/fixed/src -j$(JOBS) seq OPTIONS=NO_GITHASH

build:
	mkdir -p $@

build/project.so: npw/project.cpp npw/project.hpp | build
	$(CXX) -O3 -std=c++17 -fopenmp -fPIC -shared -o $@ $<

# Only the optional CPU trace bridge needs the headers and ABI of local PyTorch.
TORCH = $(shell $(PYTHON) -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
ABI = $(shell $(PYTHON) -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
.PHONY: torch-env
build/bridge.so: npw/bridge.cpp torch-env | build
	$(CXX) -O2 -std=c++17 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=$(ABI) \
	    -isystem "$(TORCH)/include" -isystem "$(TORCH)/include/torch/csrc/api/include" \
	    $< -o $@ -L"$(TORCH)/lib" -Wl,-rpath,"$(TORCH)/lib" -Wl,-z,defs -ltorch_cpu -lc10

fast: all build/bridge.so
	$(PYTHON) -m npw.network

test: all
	$(PYTHON) -m pytest -q -m "not slow and not cuda"

release-test: fast fixed
	$(PYTHON) -m pytest -q -m "not cuda"

check:
	$(PYTHON) -m tools.verify_results

figures: check
	$(PYTHON) -m tools.figures --pdf run/figures.pdf

report: check
	$(PYTHON) -m tools.explore

example: all
	$(PYTHON) -m npw compare --shape prism --params 6 1 --grid 24 --n 3 --dpl 15
