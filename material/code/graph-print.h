// helpers to print one line of text per rank
#pragma once
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define LINE_LEN 512

// appends printf-style text to line, which holds *pos characters - text beyond LINE_LEN is cut off
static inline void append(char *line, int *pos, const char *fmt, ...) {
    if (*pos >= LINE_LEN - 1) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    int n = vsnprintf(line + *pos, LINE_LEN - *pos, fmt, args);
    va_end(args);
    if (n > 0) {
        *pos = *pos + n < LINE_LEN - 1 ? *pos + n : LINE_LEN - 1;
    }
}

// every rank of comm passes one line of text; rank 0 prints all lines in rank order
static inline void print_ordered(MPI_Comm comm, const char *line) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    char buf[LINE_LEN];
    snprintf(buf, LINE_LEN, "%s", line);
    char *all = rank == 0 ? malloc((size_t)size * LINE_LEN) : NULL;
    MPI_Gather(buf, LINE_LEN, MPI_CHAR, all, LINE_LEN, MPI_CHAR, 0, comm);
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            printf("%s\n", all + (size_t)r * LINE_LEN);
        }
        free(all);
    }
}
