# Example:
#   make all - makes an optimized release build  (NDEBUG is defined)
#   make     - the same as 'make all'
#   make clean - deletes binaries
#   make debug - makes a debug build  (NDEBUG is not defined)

# Set the default compiler
CC = g++

INCLUDE_DIR = ../include

# Compiler flags for release build
CPPFLAGS = -O3 -march=native --pedantic-errors --std=c++20 -Wall -Wextra -I$(INCLUDE_DIR) -DNDEBUG

# The build targets (i.e. the names of the executables)
TARGET_1 = example-use-heap
TARGET_2 = example-no-heap
TARGET_3 = example-parallel

TESTHELPER = helpers

# Do optimized release build
all: $(TARGET_1) $(TARGET_2) $(TARGET_3)

# Do debug build
debug: CPPFLAGS = -g --pedantic-errors --std=c++20 -Wall -Wextra -I$(INCLUDE_DIR) -DMULTIARENA_DEBUG
debug: $(TARGET_1) $(TARGET_2) $(TARGET_3)

clean:
	rm -f *.o $(TARGET_1) $(TARGET_2) $(TARGET_3)

$(TARGET_1): $(TARGET_1).o $(TESTHELPER).o
	$(CC) -o $(TARGET_1) $(TARGET_1).o $(TESTHELPER).o

$(TARGET_1).o: $(TARGET_1).cc $(INCLUDE_DIR)/*.h
	$(CC) $(CPPFLAGS) -c $(TARGET_1).cc

$(TARGET_2): $(TARGET_2).o $(TESTHELPER).o
	$(CC) -o $(TARGET_2) $(TARGET_2).o $(TESTHELPER).o

$(TARGET_2).o: $(TARGET_2).cc $(INCLUDE_DIR)/*.h
	$(CC) $(CPPFLAGS) -c $(TARGET_2).cc

$(TARGET_3): $(TARGET_3).o $(TESTHELPER).o
	$(CC) -o $(TARGET_3) $(TARGET_3).o $(TESTHELPER).o

$(TARGET_3).o: $(TARGET_3).cc $(INCLUDE_DIR)/*.h
	$(CC) $(CPPFLAGS) -c $(TARGET_3).cc

$(TESTHELPER).o: $(TESTHELPER).cc $(INCLUDE_DIR)/*.h
	$(CC) $(CPPFLAGS) -c $(TESTHELPER).cc
