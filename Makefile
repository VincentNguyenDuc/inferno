FMT_FILES := $(wildcard src/*.c) $(wildcard src/*.h) \
             $(wildcard src/*.cpp) $(wildcard src/*.hpp) \
             $(wildcard include/*.hpp) $(wildcard tests/*.cpp) \
			 $(wildcard perf/*.cpp)

BUILD_PRESET ?= debug

.PHONY: init clean install-hooks format build run test perf

init:
	$(MAKE) install-hooks

install-hooks:
	git config core.hooksPath .githooks
	@echo "Git hooks installed (.githooks/pre-commit)"

build:
	cmake --preset $(BUILD_PRESET)
	cmake --build --preset $(BUILD_PRESET)

run: build
	./build/$(BUILD_PRESET)/main

perf:
	$(MAKE) build BUILD_PRESET=release
	./build/release/perf

test: build
	ctest --test-dir build/$(BUILD_PRESET) --output-on-failure

clean:
	rm -rf build

format:
	clang-format -i $(FMT_FILES)
