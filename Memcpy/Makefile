EXAMPLE_DIR ?= $(CURDIR)
ASCEND_DIR  ?= /usr/local/Ascend/ascend-toolkit/latest

# Add MPI compiler
MPICXX ?= mpicxx

FLAG := -std=c++11                          \
        -fdiagnostics-color=always          \
        -Wl,--copy-dt-needed-entries        \
        -g

LIBS = -L$(ASCEND_DIR)/lib64                \
       -lascendcl                           \
       -lhccl

INC = -I$(ASCEND_DIR)/include               \
      -I$(EXAMPLE_DIR)

all:
	mkdir -p $(EXAMPLE_DIR)/bin
	g++ $(FLAG) -o $(EXAMPLE_DIR)/bin/main ${EXAMPLE_DIR}/main.cc ${INC} $(LIBS)
	g++ $(FLAG) -o $(EXAMPLE_DIR)/bin/die2die ${EXAMPLE_DIR}/die2die.cc ${INC} $(LIBS)
	$(MPICXX) $(FLAG) -o $(EXAMPLE_DIR)/bin/die2die_mpi ${EXAMPLE_DIR}/die2die_mpi.cc ${INC} $(LIBS)

.PHONY: clean
clean:
	rm -rf $(EXAMPLE_DIR)/bin