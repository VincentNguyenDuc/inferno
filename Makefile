FMT_FILES := $(wildcard src/*.c) $(wildcard src/*.h) \
             $(wildcard src/*.cpp) $(wildcard src/*.hpp) \
             $(wildcard include/inferno/*.hpp) $(wildcard tests/*.cpp) \
			 $(wildcard perf/*.cpp) \
			 $(wildcard examples/*.cpp)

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

clean:
	rm -rf build

format:
	clang-format -i $(FMT_FILES)
