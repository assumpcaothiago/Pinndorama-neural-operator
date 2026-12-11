CC ?= gcc

GSL_CFLAGS ?= $(shell gsl-config --cflags 2>/dev/null || pkg-config --cflags gsl 2>/dev/null)
GSL_LIBS ?= $(shell gsl-config --libs 2>/dev/null || pkg-config --libs gsl 2>/dev/null || echo "-lgsl -lgslcblas")

CFLAGS ?= -std=gnu99 -O3 -g -Wall -Wextra
TP_VENDOR_WARN_FLAGS = -Wno-unused-parameter -Wno-unused-variable -Wno-sign-compare -Wno-unknown-pragmas
CPPFLAGS ?= -I. -ITwoPunctures
override CPPFLAGS += $(GSL_CFLAGS)
LDFLAGS ?=
LDLIBS = $(GSL_LIBS) -lm

OPENMP_FLAG = -fopenmp
COMPILER_SUPPORTS_OPENMP := $(shell echo | $(CC) $(OPENMP_FLAG) -E - >/dev/null 2>&1 && echo YES || echo NO)

ifeq ($(COMPILER_SUPPORTS_OPENMP), YES)
    CFLAGS += $(OPENMP_FLAG)
    LDFLAGS += $(OPENMP_FLAG)
endif

COMMON_HEADERS = \
    BHaH_defines.h \
    TP_binary_format.h \
    TwoPunctures/TwoPunctures.h \
    TwoPunctures/TP_utilities.h

TP_CORE_SRCS = \
    TwoPunctures/TP_CoordTransf.c \
    TwoPunctures/TP_Equations.c \
    TwoPunctures/TP_FuncAndJacobian.c \
    TwoPunctures/TP_Newton.c \
    TwoPunctures/TP_solve.c \
    TwoPunctures/TP_utilities.c

TP_CORE_OBJS = $(TP_CORE_SRCS:.c=.o)

SOLVER_OBJS = $(TP_CORE_OBJS) TP_binary_io.o TP_refine.o TP_target_solve.o solver_main.o
READER_OBJS = $(TP_CORE_OBJS) TP_binary_io.o reader_main.o

all: tp_solver tp_reader

TwoPunctures/%.o: TwoPunctures/%.c $(COMMON_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(TP_VENDOR_WARN_FLAGS) -c $< -o $@

%.o: %.c $(COMMON_HEADERS)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

tp_solver: $(SOLVER_OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

tp_reader: $(READER_OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)

clean:
	$(RM) *.o TwoPunctures/*.o *~ TwoPunctures/*~ tp_solver tp_reader

.PHONY: all clean
