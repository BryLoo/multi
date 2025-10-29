# Makefile for multithreaded Sobel (CPE 442 Lab 3)
# Usage:
#   make            → build multithread_sobel_mt
#   make run FILE=video.mp4  → run on a video
#   make clean       → remove build outputs

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -pthread
OPENCV   := $(shell pkg-config --cflags --libs opencv4)
TARGET   := multithread_sobel_mt
SRC      := multithread_sobel.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(OPENCV)

run: $(TARGET)
	@echo "Running $(TARGET) on $(FILE)..."
	@export XDG_RUNTIME_DIR=/tmp/xdg-$$UID; \
	mkdir -p "$$XDG_RUNTIME_DIR" && chmod 700 "$$XDG_RUNTIME_DIR"; \
	QT_QPA_PLATFORM=offscreen HEADLESS=1 ./$(TARGET) $(FILE)

clean:
	rm -f $(TARGET) output.mp4 output.avi

.PHONY: all run clean
