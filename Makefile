# GNU make. Use CXX=cl from an x64 Visual Studio developer shell for MSVC.
ifeq ($(OS),Windows_NT)
EXE := .exe
PYTHON ?= python
else
PYTHON ?= python3
endif

BACKEND ?= hybrid
BUILD := build
PORTABLE := $(BUILD)/fork_search$(EXE)
CPU11 := $(BUILD)/fork_search_11$(EXE)
CPU12 := $(BUILD)/fork_search_12$(EXE)
CPU13 := $(BUILD)/fork_search_13$(EXE)
SEEDS := $(BUILD)/fork_seeds$(EXE)
MOVES := $(BUILD)/fork_moves$(EXE)
FREE_CELL := $(BUILD)/free_cell$(EXE)
REMOVAL := $(BUILD)/fork_removal$(EXE)
THROUGH ?= 100000000
HOLES ?= 2
TABLE_BITS ?= 23
SECONDS_GPU ?= 60
SAMPLES ?= 50000
SEED ?= 234401
FOLDER ?= checkpoints/repeat13
WINDOW_ARGS = --folder "$(FOLDER)" --cpu "$(CPU13)" $(if $(PRIOR),--prior "$(PRIOR)")
NVRTC_ARG = $(if $(NVRTC),--nvrtc "$(NVRTC)")
WINDOW_RUN = $(PYTHON) scripts/run_free_13_windows.py --run $(WINDOW_ARGS) $(NVRTC_ARG) $(if $(BATCH),--batch $(BATCH))

.PHONY: all cpu11 cpu12 cpu13 run-cpu explore moves free-cell free-cell-300m removal verify-11 verify-12-cpu verify-12-cuda
.PHONY: audit-13 verify-13-cuda verify-13-hybrid progress-13 watch-13
all: $(PORTABLE)
cpu11: $(CPU11)
cpu12: $(CPU12)
cpu13: $(CPU13)
run-cpu: K ?= 6
run-cpu: $(PORTABLE)
	$(PYTHON) scripts/run_cpu.py $(K) --cpu "$(PORTABLE)" $(if $(THREADS),--threads $(THREADS))

explore: K ?= 19
explore: $(SEEDS)
	$(PYTHON) src/cuda/explore.py $(K) --generator "$(SEEDS)" --samples $(SAMPLES) --seconds $(SECONDS_GPU) --seed $(SEED) $(NVRTC_ARG)

moves: K ?= 18
moves: $(MOVES)
	$(MOVES) $(K) $(HOLES) $(TABLE_BITS) $(if $(THREADS),$(THREADS),8)

free-cell:
	$(PYTHON) scripts/free_cell.py

free-cell-300m: $(FREE_CELL)
	$(FREE_CELL) $(THREADS)

removal: $(REMOVAL)
	$(REMOVAL) $(THROUGH)

$(BUILD):
	$(PYTHON) -c "from pathlib import Path; Path('$(BUILD)').mkdir(parents=True, exist_ok=True)"

ifeq ($(filter cl cl.exe,$(notdir $(CXX))),)
CXXFLAGS ?= -O3
$(PORTABLE): src/cpu/fork_search.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -pthread $< $(LDFLAGS) -o $@

$(SEEDS): src/cpu/fork_seeds.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 $< $(LDFLAGS) -o $@

$(MOVES): src/cpu/fork_moves.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -pthread $< $(LDFLAGS) -o $@

$(FREE_CELL): src/cpu/free_cell.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -pthread $< $(LDFLAGS) -o $@

$(REMOVAL): src/cpu/fork_removal.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 $< $(LDFLAGS) -o $@

$(CPU11): src/cpu/fork_search_11.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -mavx512f -mavx512bw -pthread $< $(LDFLAGS) -o $@

$(CPU12): src/cpu/fork_search_12.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -mavx512f -mavx512bw -pthread $< $(LDFLAGS) -o $@

$(CPU13): src/cpu/fork_search_13.cpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -mavx512f -mavx512bw $< $(LDFLAGS) -o $@
else
CXXFLAGS ?= /O2
$(PORTABLE): src/cpu/fork_search.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/fork_search.obj /Fe$@ $<

$(SEEDS): src/cpu/fork_seeds.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/fork_seeds.obj /Fe$@ $<

$(MOVES): src/cpu/fork_moves.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/fork_moves.obj /Fe$@ $<

$(FREE_CELL): src/cpu/free_cell.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/free_cell.obj /Fe$@ $<

$(REMOVAL): src/cpu/fork_removal.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /Fo$(BUILD)/fork_removal.obj /Fe$@ $<

$(CPU11): src/cpu/fork_search_11.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /arch:AVX512 /Fo$(BUILD)/fork_search_11.obj /Fe$@ $<

$(CPU12): src/cpu/fork_search_12.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /arch:AVX512 /Fo$(BUILD)/fork_search_12.obj /Fe$@ $<

$(CPU13): src/cpu/fork_search_13.cpp | $(BUILD)
	$(CXX) /nologo $(CPPFLAGS) $(CXXFLAGS) /std:c++20 /EHsc /arch:AVX512 /Fo$(BUILD)/fork_search_13.obj /Fe$@ $<
endif

ifneq ($(BACKEND),cuda)
verify-11: $(CPU11)
CPU_ARG := --cpu "$(CPU11)"
endif
verify-11:
	$(PYTHON) scripts/verify_11.py --backend $(BACKEND) $(CPU_ARG) $(if $(THREADS),--threads $(THREADS)) $(NVRTC_ARG)

verify-12-cpu: $(CPU12)
	$(PYTHON) scripts/verify_12_cpu.py --cpu "$(CPU12)" $(if $(THREADS),--threads $(THREADS))

verify-12-cuda:
	$(PYTHON) scripts/verify_12_cuda.py $(NVRTC_ARG)

# Use a separate ledger from the original run, which included prior exclusions.
# Repeating the same command resumes the search. Only hybrid runs build cpu13.
audit-13:
	$(PYTHON) scripts/run_free_13_windows.py --audit $(WINDOW_ARGS)

verify-13-cuda:
	$(WINDOW_RUN)

verify-13-hybrid: THREADS ?= 8
verify-13-hybrid: $(CPU13)
	$(WINDOW_RUN) --cpu-workers $(THREADS)

progress-13 watch-13:
	$(PYTHON) scripts/progress_13.py $(WINDOW_ARGS) $(if $(filter watch-13,$@),--watch)
