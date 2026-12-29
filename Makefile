CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17
PYTHON ?= python3
TARGETS := snulut/_grids.so snulut/_candidates.so snulut/_codec.so snulut/_knapsack.so

.PHONY: all demo check clean
all: $(TARGETS)

snulut/_candidates.so snulut/_knapsack.so: CXXFLAGS += -march=native
snulut/_%.so: snulut/%.cpp
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

demo: all
	OPENBLAS_NUM_THREADS=1 $(PYTHON) demo.py

check: all
	@set -e; for t in tests/test_*.py; do \
		echo "$$t"; \
		OPENBLAS_NUM_THREADS=1 $(PYTHON) -m tests.$$(basename "$$t" .py); \
	done

clean:
	rm -f $(TARGETS)
