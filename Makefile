# GNU make. Use CXX=cl from an x64 Visual Studio developer shell for MSVC.
ifeq ($(OS),Windows_NT)
EXE := .exe
PYTHON ?= python
else
PYTHON ?= python3
endif

BACKEND ?= hybrid
K ?= 6
BUILD := build
PORTABLE := $(BUILD)/fork_search$(EXE)
CPU11 := $(BUILD)/fork_search_11$(EXE)

.PHONY: all cpu11 run-cpu verify-11
all: $(PORTABLE)
cpu11: $(CPU11)
run-cpu: $(PORTABLE)
	$(PYTHON) scripts/run_cpu.py $(K) --cpu "$(PORTABLE)" $(if $(THREADS),--threads $(THREADS))

$(BUILD):
	$(PYTHON) -c "from pathlib import Path; Path('$(BUILD)').mkdir(parents=True, exist_ok=True)"

ifeq ($(filter cl cl.exe,$(notdir $(CXX))),)
CXXFLAGS ?= -O3
$(PORTABLE): src/cpu/fork_search.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -pthread $< $(LDFLAGS) -o $@

$(CPU11): src/cpu/fork_search_11.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -mavx512f -mavx512bw -pthread $< $(LDFLAGS) -o $@
else
CXXFLAGS ?= /O2
$(PORTABLE): src/cpu/fork_search.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/fork_search.obj /Fe$@ $<

$(CPU11): src/cpu/fork_search_11.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /arch:AVX512 /Fo$(BUILD)/fork_search_11.obj /Fe$@ $<
endif

ifneq ($(BACKEND),cuda)
verify-11: $(CPU11)
CPU_ARG := --cpu "$(CPU11)"
endif
verify-11:
	$(PYTHON) scripts/verify_11.py --backend $(BACKEND) $(CPU_ARG) $(if $(THREADS),--threads $(THREADS))
