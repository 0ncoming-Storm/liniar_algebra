# Variables
CXX = clang++
CXXFLAGS = -Wall -Wextra -std=c++17
TARGET = my_program
SRC = src/main.cpp

# Default rule to build the target
all:
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

# Clean rule to remove the executable
clean:
	rm -f $(TARGET)

