# Variables
CXX      = clang++
TARGET   =lincalc 
SRC      = src/main.cpp

# Maximum Performance Flags for Math and Linear Algebra
# -march=native ensures it builds for the specific CPU of whoever runs it
OPTFLAGS = -O3 -ffast-math -march=native
CXXFLAGS = -Wall -Wextra -std=c++20 $(OPTFLAGS)

# Default rule: Compiles AND immediately runs the program
all: $(TARGET)
	@echo "--- Running Program ---"
	./$(TARGET)

# Compile rule
$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

# Clean rule to remove the binary before sharing
clean:
	rm -f $(TARGET)

.PHONY: all clean
