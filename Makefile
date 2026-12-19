# LGCR — Luma-Guided Chroma Reconstruction (VapourSynth plugin)
#
# VS headers are expected via VSINCLUDE (override for your install).

VSINCLUDE ?= $(HOME)/vapoursynth/lib/python3.14/site-packages/vapoursynth/include

CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -Wall -Wextra
LDFLAGS  ?= -shared
LDLIBS   ?=

MESON ?= meson
HIGHWAY_DIR ?= subprojects/highway-1.3.0
SIMD ?= $(if $(filter aarch64 arm64,$(shell uname -m)),neon,$(if $(filter x86_64,$(shell uname -m)),avx2,scalar))
ifeq ($(SIMD),scalar)
SIMD_FLAGS := -DLGCR_SIMD=0
else
HWY_HEADER := $(HIGHWAY_DIR)/hwy/highway.h
SIMD_FLAGS := -DLGCR_SIMD=1 -isystem $(HIGHWAY_DIR)
ifeq ($(SIMD),avx2)
SIMD_FLAGS += -mavx2 -mfma -mbmi -mbmi2 -mf16c -DHWY_DISABLE_PCLMUL_AES
else ifneq ($(SIMD),neon)
$(error SIMD must be avx2, neon or scalar)
endif
endif

LGCR_ENABLE_CUDA ?= 0
GPU_ARCH ?= native
CUDA_ROOT ?= $(or $(CUDA_PATH),/usr/local/cuda)
CUDA_LDLIBS := -L$(CUDA_ROOT)/lib64 -L$(CUDA_ROOT)/lib -lcudart_static -ldl -lrt -pthread
LGCR_VERSION_MAJOR ?= 2
LGCR_VERSION_MINOR ?= 1

CPPFLAGS += -DLGCR_VERSION_MAJOR=$(LGCR_VERSION_MAJOR) \
	-DLGCR_VERSION_MINOR=$(LGCR_VERSION_MINOR)

ifeq ($(LGCR_ENABLE_CUDA),1)
CUDA_OBJ := src/cuda_bp.o
CPPFLAGS += -DLGCR_ENABLE_CUDA=1 -I$(CUDA_ROOT)/include
LDLIBS += $(CUDA_LDLIBS)
else
CPPFLAGS += -DLGCR_ENABLE_CUDA=0
endif

SRCS    := src/pipeline.cpp src/cuda_backend.cpp src/cuda_v4.cpp src/cuda_temporal.cpp src/workspace.cpp src/maps.cpp src/kernels.cpp src/recon.cpp src/algos.cpp src/algo7.cpp src/degradation.cpp src/bm.cpp src/downsample.cpp src/temporal.cpp src/plugin.cpp
OBJS    := $(SRCS:.cpp=.o)
HDR     := $(wildcard src/*.h)

TARGET  := liblgcr.so
PYTHON  ?= $(HOME)/vapoursynth/bin/python3
BENCHMARK_ARGS ?=
ASAN_FLAGS := -O1 -g -std=c++17 -fPIC -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer
BUILD_CONFIG := .lgcr-build-config
# Compare the legacy algorithms against the PR base, or the last pre-Algo 7
# main snapshot for local, push and release builds.
BASELINE_REF ?= $(or $(PR_BASE_SHA),2f1d63b6119f06a1a03e6c4ce711e629519dbce0)

all: $(TARGET)

subprojects/highway-1.3.0/hwy/highway.h:
	$(MESON) subprojects download highway

src/cuda_bp.o: src/cuda_bp.cu src/cuda_bp.h src/gpu_tables.h src/bp_gain.h src/fit.h src/cuda_v4.h src/cuda_v4.cuh src/cuda_bm.cuh src/fringe_common.h src/fringe_direction.h src/fringe_field.h src/fringe_residual.h src/cuda_moments.cuh src/degradation.h src/cuda_estimate.cuh src/cuda_temporal.h src/cuda_motion.cuh src/cuda_fusion.cuh $(BUILD_CONFIG)
	$(CUDA_ROOT)/bin/nvcc -arch=$(GPU_ARCH) -O3 -std=c++17 --expt-relaxed-constexpr -Xcompiler=-fPIC -c $< -o $@

$(BUILD_CONFIG): FORCE
	@value='cuda=$(LGCR_ENABLE_CUDA);cuda_root=$(CUDA_ROOT);version=$(LGCR_VERSION_MAJOR).$(LGCR_VERSION_MINOR);cxx=$(CXX);cxxflags=$(CXXFLAGS) $(SIMD_FLAGS);gpu_arch=$(GPU_ARCH)'; \
	current="$$(test -f $@ && sed -n '1p' $@)"; \
	if test "$$current" != "$$value"; then printf '%s\n' "$$value" > $@; fi

$(TARGET): $(HWY_HEADER) $(SRCS) $(HDR) $(BUILD_CONFIG) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(SIMD_FLAGS) -I$(VSINCLUDE) $(LDFLAGS) -o $@ $(SRCS) $(CUDA_OBJ) $(LDLIBS)

# Scalar reference build (no AVX2) for correctness cross-checking
liblgcr_scalar.so: $(SRCS) $(HDR) $(BUILD_CONFIG) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) -O3 -std=c++17 -fPIC -Wall -Wextra -DLGCR_SIMD=0 -DLGCR_SUFFIX='"_scalar"' -I$(VSINCLUDE) -shared -o $@ $(SRCS) $(CUDA_OBJ) $(LDLIBS)

liblgcr_asan.so: $(SRCS) $(HDR) $(BUILD_CONFIG) $(CUDA_OBJ)
	$(CXX) $(CPPFLAGS) $(ASAN_FLAGS) -DLGCR_SIMD=0 -I$(VSINCLUDE) -shared -o $@ $(SRCS) $(CUDA_OBJ) $(LDLIBS)

test/test_pipeline: test/test_pipeline.cpp src/pipeline.cpp src/cuda_backend.cpp src/pipeline.h src/cuda_backend.h
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DLGCR_ENABLE_CUDA=0 -Isrc -o $@ test/test_pipeline.cpp src/pipeline.cpp src/cuda_backend.cpp

test/stream: test/stream.cpp
	$(CXX) -O3 -std=c++17 -Wall -Wextra -pthread -o $@ $<

test/test_sparse_workset: $(HWY_HEADER) $(BUILD_CONFIG) test/test_sparse_workset.cpp src/maps.cpp src/kernels.cpp src/workspace.cpp src/lgcr.h src/pipeline.h src/backend.h src/tensor_simd.h src/half_rate.h
	$(CXX) $(CPPFLAGS) $(SIMD_FLAGS) -O2 -std=c++17 -Wall -Wextra \
		-I$(VSINCLUDE) -Isrc -o $@ test/test_sparse_workset.cpp src/maps.cpp src/kernels.cpp src/workspace.cpp

test/test_plane: test/test_plane.cpp src/lgcr.h src/pipeline.h src/backend.h
	$(CXX) $(CPPFLAGS) -DLGCR_SIMD=0 -O2 -std=c++17 -Wall -Wextra \
		-I$(VSINCLUDE) -Isrc -o $@ test/test_plane.cpp

plane-check: test/test_plane
	./test/test_plane

sparse-workset-check: test/test_sparse_workset
	./test/test_sparse_workset

numerical-equivalence-check: $(TARGET) liblgcr_baseline.so
	$(PYTHON) test/test_numerical_equivalence.py

plane-sharing-check: $(TARGET)
	$(PYTHON) test/test_plane_sharing.py

stream: test/stream
	./test/stream --threads 1 --cpu-list 0

.lgcr-baseline-ref: FORCE
	@sha=$$(git rev-parse --verify --quiet '$(BASELINE_REF)^{commit}') || { \
		echo "Fetch the baseline commit $(BASELINE_REF) or specify BASELINE_REF" >&2; exit 1; }; \
	if test "$$sha" != "$$(cat $@ 2>/dev/null)"; then printf '%s\n' "$$sha" > $@; fi

liblgcr_baseline.so: $(HWY_HEADER) test/build_baseline.sh $(BUILD_CONFIG) .lgcr-baseline-ref
	VSINCLUDE=$(VSINCLUDE) CXX=$(CXX) CXXFLAGS='$(CXXFLAGS) $(SIMD_FLAGS)' \
		bash test/build_baseline.sh $@ "$$(cat .lgcr-baseline-ref)"

baseline-plugin: liblgcr_baseline.so

pipeline-check: test/test_pipeline
	./test/test_pipeline

cuda-framework-check:
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DLGCR_ENABLE_CUDA=1 -Isrc \
		-I$(CUDA_ROOT)/include -o test/test_pipeline_cuda test/test_pipeline.cpp \
		src/pipeline.cpp src/cuda_backend.cpp $(CUDA_LDLIBS)
	./test/test_pipeline_cuda

check: $(TARGET) liblgcr_scalar.so pipeline-check plane-check plane-sharing-check sparse-workset-check numerical-equivalence-check
	$(PYTHON) test/test_lgcr.py
	$(PYTHON) test/test_algo6.py
	PYTHONPATH=. $(PYTHON) test/test_algo7.py
	PYTHONPATH=. $(PYTHON) test/test_defaults.py
	$(PYTHON) test/test_regressions.py
	$(PYTHON) test/test_bm.py
	$(PYTHON) test/test_downsample.py
	$(PYTHON) test/test_sharpen.py
	$(PYTHON) test/test_temporal.py
	$(PYTHON) test/test_backend_matrix.py
	$(PYTHON) test/test_concurrency.py
	$(PYTHON) test/battery.py --all --check
	$(PYTHON) -m evaluation.test_protocol
	$(PYTHON) -m evaluation.check_paper

paper-check:
	$(PYTHON) -m evaluation.check_paper

eval-dev: $(TARGET)
	$(PYTHON) -m evaluation.run --tune --write-results

eval-test: $(TARGET)
	$(PYTHON) -m evaluation.run --split test --write-results

eval-ablation: $(TARGET)
	$(PYTHON) -m evaluation.run --split test --ablation --write-results

eval-siting: $(TARGET)
	$(PYTHON) -m evaluation.run --split test --siting-mismatch --write-results

eval-phase: $(TARGET)
	$(PYTHON) -m evaluation.phase_rescue --write-results

eval-kernels: $(TARGET)
	$(PYTHON) -m evaluation.kernel_study --write-results

eval-kernel-confirm: $(TARGET)
	$(PYTHON) -m evaluation.kernel_confirm --write-results

eval-kernel-study: eval-kernels eval-kernel-confirm

eval-wada-confirm: $(TARGET)
	$(PYTHON) -m evaluation.wada_confirm --write-results

eval-corpora:
	$(PYTHON) -m evaluation.coedge --write-results

eval-bm: $(TARGET)
	$(PYTHON) -m evaluation.bm_study --write-results

.PHONY: eval-algo7 eval-algo7-adaptive eval-algo7-blind eval-algo7-gain
eval-algo7: $(TARGET)
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m evaluation.algo7_study
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m evaluation.algo7_bp

eval-algo7-adaptive: $(TARGET)
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m evaluation.algo7_adaptive

eval-algo7-blind: $(TARGET)
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m evaluation.algo7_blind

eval-algo7-gain: $(TARGET)
	OPENBLAS_NUM_THREADS=1 $(PYTHON) -m evaluation.algo7_gain

eval-results: eval-dev eval-test eval-ablation eval-siting eval-phase

benchmark: $(TARGET)
	$(PYTHON) test/benchmark.py $(BENCHMARK_ARGS)

uprofile: $(TARGET) test/stream
	$(PYTHON) test/uprofile_matrix.py $(UPROFILE_ARGS)

# Python loads the C++ runtime with VapourSynth. Make __cxa_throw visible
# when ASan initializes its interceptors, keeping ASan first in the list.
asan-check: private export LD_PRELOAD := $(shell $(CXX) -print-file-name=libasan.so):$(shell $(CXX) -print-file-name=libstdc++.so.6)
asan-check: private export ASAN_OPTIONS := detect_leaks=0
asan-check: private export UBSAN_OPTIONS := halt_on_error=1
asan-check: liblgcr_asan.so
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_regressions.py --asan
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" PYTHONPATH=. $(PYTHON) test/test_algo7.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" PYTHONPATH=. $(PYTHON) test/test_defaults.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_bm.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_downsample.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_sharpen.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_temporal.py
	LGCR_PLUGIN="$(CURDIR)/liblgcr_asan.so" $(PYTHON) test/test_concurrency.py

clean:
	rm -f $(TARGET) liblgcr_scalar.so liblgcr_baseline.so liblgcr_asan.so test/test_pipeline \
		test/test_pipeline_cuda test/test_plane test/test_sparse_workset test/stream $(BUILD_CONFIG) .lgcr-baseline-ref src/*.o

.PHONY: all check pipeline-check plane-check plane-sharing-check sparse-workset-check numerical-equivalence-check cuda-framework-check paper-check asan-check benchmark uprofile stream baseline-plugin eval-dev eval-test eval-ablation eval-siting eval-phase eval-kernels eval-kernel-confirm eval-kernel-study eval-wada-confirm eval-corpora eval-bm eval-results clean FORCE

FORCE:
