// Distributed sparse matrix-vector multiplication with an MPI distributed graph topology,
// after the communication module of SparseBench (https://github.com/RRZE-HPC/SparseBench, src/comm.c).
// Written step by step by the cells of graph-topologies.ipynb.
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "graph-print.h"            // append(), print_ordered()

// the rows startRow ... startRow + nrows - 1 of an N x N sparse matrix in CRS format
typedef struct {
    int N;              // global number of rows and columns
    int startRow;       // global index of the first local row
    int nrows;          // number of local rows
    int nnz;            // number of local nonzeros
    int *rowPtr;        // nrows + 1 entries
    int *col;           // nnz column indices: global before, local after the localization
    double *val;        // nnz values
    int next;           // number of externals, set by the localization
} LocalMatrix;

// everything the halo exchange needs
typedef struct {
    MPI_Comm comm;                              // the distributed graph communicator
    int indegree, outdegree;                    // number of processes we receive from / send to
    int *sources, *recvCounts, *rdispls;        // indegree entries each
    int *destinations, *sendCounts, *sdispls;   // outdegree entries each
    int totalSendCount;                         // number of elements we send in total
    int *elementsToSend;                        // their local indices in x
    double *sendBuffer;
} Halo;

// at least one element: empty arrays are fine, zero-sized allocations or VLAs are not
#define ALLOC(type, n) ((type *)malloc(((n) > 0 ? (size_t)(n) : 1) * sizeof(type)))

static inline int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

// ---- the test matrix --------------------------------------------------------------------
#define MAX_ROW 9       // maximum number of nonzeros per row

// Row i of a 5-point stencil on a grid of width nx with N points: diag on the diagonal, -1 for
// the neighbors. Returns the number of nonzeros and stores them in cols and vals.
static inline int stencil_entries(int i, int N, int nx, double diag, int *cols, double *vals) {
    int n = 0;
    cols[n] = i;      vals[n++] = diag;
    if (i % nx > 0)                   { cols[n] = i - 1;  vals[n++] = -1.0; }
    if (i % nx < nx - 1 && i + 1 < N) { cols[n] = i + 1;  vals[n++] = -1.0; }
    if (i >= nx)                      { cols[n] = i - nx; vals[n++] = -1.0; }
    if (i + nx < N)                   { cols[n] = i + nx; vals[n++] = -1.0; }
    return n;
}

// Row i of the test matrix: the 5-point stencil with diagonal 8, plus couplings to rows far
// away - one in every 10th row, and four in every row of the first quarter, which is therefore
// denser.
static inline int row_entries(int i, int N, int nx, int *cols, double *vals) {
    int n = stencil_entries(i, N, nx, 8.0, cols, vals);
    int far = i < N / 4 ? 4 : (i % 10 == 0 ? 1 : 0);
    for (int k = 1; k <= far; ++k) {
        cols[n] = (int)((i + (long)k * N / 3 + 7 * k) % N);
        vals[n++] = 0.5;
    }
    return n;
}

// ---- generating the own rows ------------------------------------------------------------
// any matrix that can be computed row by row: fn stores the nonzeros of the global row i in
// cols and vals and returns their number; ctx passes additional data to fn
typedef int (*RowFn)(int i, int N, int nx, int *cols, double *vals, const void *ctx);

// every process generates its own rows, with global column indices
static inline void generate_matrix_from(LocalMatrix *A, int N, int nx, int startRow, int nrows,
                                        RowFn fn, const void *ctx) {
    int cols[MAX_ROW];
    double vals[MAX_ROW];
    A->N = N;
    A->startRow = startRow;
    A->nrows = nrows;
    A->next = 0;
    A->rowPtr = ALLOC(int, nrows + 1);
    A->rowPtr[0] = 0;
    for (int i = 0; i < nrows; ++i) {
        A->rowPtr[i + 1] = A->rowPtr[i] + fn(startRow + i, N, nx, cols, vals, ctx);
    }
    A->nnz = A->rowPtr[nrows];
    A->col = ALLOC(int, A->nnz);
    A->val = ALLOC(double, A->nnz);
    for (int i = 0; i < nrows; ++i) {
        fn(startRow + i, N, nx, A->col + A->rowPtr[i], A->val + A->rowPtr[i], ctx);
    }
}

static inline int test_matrix_row(int i, int N, int nx, int *cols, double *vals, const void *ctx) {
    (void)ctx;
    return row_entries(i, N, nx, cols, vals);
}

// the own rows of the test matrix
static inline void generate_matrix(LocalMatrix *A, int N, int nx, int startRow, int nrows) {
    generate_matrix_from(A, N, nx, startRow, nrows, test_matrix_row, NULL);
}

static inline void free_matrix(LocalMatrix *A) {
    free(A->rowPtr);
    free(A->col);
    free(A->val);
}

// ---- the serial SpMV kernel: y = A x with local column indices ---------------------------
static inline void spmv(const LocalMatrix *A, const double *x, double *y) {
    for (int i = 0; i < A->nrows; ++i) {
        double tmp = 0.0;
        for (int k = A->rowPtr[i]; k < A->rowPtr[i + 1]; ++k) {
            tmp += A->val[k] * x[A->col[k]];
        }
        y[i] = tmp;
    }
}

// ---- step 1: the sorted list of the distinct global column indices that are not local ----
static inline int identify_externals(const LocalMatrix *A, int **ext) {
    const int lo = A->startRow, hi = A->startRow + A->nrows;
    int *list = ALLOC(int, A->nnz), count = 0;
    for (int k = 0; k < A->nnz; ++k) {
        if (A->col[k] < lo || A->col[k] >= hi) {
            list[count++] = A->col[k];
        }
    }

    qsort(list, count, sizeof(int), cmp_int);
    int next = 0;
    for (int k = 0; k < count; ++k) {           // remove duplicates
        if (next == 0 || list[k] != list[next - 1]) {
            list[next++] = list[k];
        }
    }

    *ext = list;
    return next;
}

// ---- step 2a: the owner of each external, and the number of externals needed from each process
static inline int find_owners(const LocalMatrix *A, const int *ext, int next, MPI_Comm comm,
                              int *owner, int *recvFrom) {
    int size;
    MPI_Comm_size(comm, &size);
    int *firstRow = ALLOC(int, size);
    MPI_Allgather(&A->startRow, 1, MPI_INT, firstRow, 1, MPI_INT, comm);

    for (int r = 0; r < size; ++r) {
        recvFrom[r] = 0;
    }
    int sourceCount = 0;
    for (int e = 0; e < next; ++e) {
        // binary search for the last process whose first row is <= ext[e] (not an exact match: no bsearch())
        int lo = 0, hi = size - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (firstRow[mid] <= ext[e]) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        owner[e] = lo;
        if (recvFrom[lo]++ == 0) {
            ++sourceCount;                      // a new process to receive from
        }
    }
    free(firstRow);
    return sourceCount;
}

// ---- step 2b: the graph from the incoming edges, weighted with the message sizes ----------
static inline void setup_topology(Halo *h, const int *recvFrom, int sourceCount, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int *sources = ALLOC(int, sourceCount), *degrees = ALLOC(int, sourceCount);
    int *destinations = ALLOC(int, sourceCount), *weights = ALLOC(int, sourceCount);
    int n = 0;
    for (int r = 0; r < size; ++r) {
        if (recvFrom[r] > 0) {
            sources[n]      = r;                // the edge r -> rank ...
            degrees[n]      = 1;
            destinations[n] = rank;
            weights[n++]    = recvFrom[r];      // ... carries recvFrom[r] elements
        }
    }
    MPI_Dist_graph_create(comm, sourceCount, sources, degrees, destinations, weights,
                          MPI_INFO_NULL, 0, &h->comm);          // reorder = 0: keep the ranks
    free(sources);
    free(degrees);
    free(destinations);
    free(weights);

    // both directions: the weights of the outgoing edges are the numbers of elements to send
    int weighted;
    MPI_Dist_graph_neighbors_count(h->comm, &h->indegree, &h->outdegree, &weighted);
    h->sources      = ALLOC(int, h->indegree);
    h->recvCounts   = ALLOC(int, h->indegree);
    h->destinations = ALLOC(int, h->outdegree);
    h->sendCounts   = ALLOC(int, h->outdegree);
    MPI_Dist_graph_neighbors(h->comm, h->indegree, h->sources, h->recvCounts,
                             h->outdegree, h->destinations, h->sendCounts);
}

// ---- step 3: externals in the order of sources, column indices made local -----------------
static inline void localize(LocalMatrix *A, const int *ext, int next, const int *owner,
                            Halo *h, int *extReordered) {
    int size;
    MPI_Comm_size(h->comm, &size);
    int *bucket = ALLOC(int, size), *offset = ALLOC(int, h->indegree), *extLocal = ALLOC(int, next);
    h->rdispls = ALLOC(int, h->indegree);

    // sources[] holds ranks in h->comm, owner[] ranks in comm: the same, since reorder = 0
    int sum = 0;
    for (int s = 0; s < h->indegree; ++s) {
        bucket[h->sources[s]] = s;              // the block of process sources[s] ...
        h->rdispls[s] = offset[s] = sum;        // ... starts at x[nrows + rdispls[s]]
        sum += h->recvCounts[s];
    }
    for (int e = 0; e < next; ++e) {
        int pos = offset[bucket[owner[e]]]++;
        extLocal[e]       = A->nrows + pos;     // the local index of external e
        extReordered[pos] = ext[e];             // the global index of the pos-th external
    }

    // global -> local column indices
    for (int k = 0; k < A->nnz; ++k) {
        int c = A->col[k];
        if (c >= A->startRow && c < A->startRow + A->nrows) {
            A->col[k] = c - A->startRow;
        } else {
            const int *found = bsearch(&c, ext, next, sizeof(int), cmp_int);
            A->col[k] = extLocal[found - ext];
        }
    }
    A->next = next;
    free(bucket);
    free(offset);
    free(extLocal);
}

// ---- step 4: which own elements does every destination need? -------------------------------
static inline void build_send_lists(Halo *h, const int *extReordered, int startRow) {
    h->sdispls = ALLOC(int, h->outdegree);
    h->totalSendCount = 0;
    for (int d = 0; d < h->outdegree; ++d) {
        h->sdispls[d] = h->totalSendCount;
        h->totalSendCount += h->sendCounts[d];
    }
    h->elementsToSend = ALLOC(int, h->totalSendCount);
    h->sendBuffer     = ALLOC(double, h->totalSendCount);

    // against the direction of the edges: receive from the destinations, send to the sources
    MPI_Request *requests = ALLOC(MPI_Request, h->outdegree + h->indegree);
    for (int d = 0; d < h->outdegree; ++d) {
        MPI_Irecv(h->elementsToSend + h->sdispls[d], h->sendCounts[d], MPI_INT,
                  h->destinations[d], 0, h->comm, &requests[d]);
    }
    for (int s = 0; s < h->indegree; ++s) {
        MPI_Isend(extReordered + h->rdispls[s], h->recvCounts[s], MPI_INT,
                  h->sources[s], 0, h->comm, &requests[h->outdegree + s]);
    }
    MPI_Waitall(h->outdegree + h->indegree, requests, MPI_STATUSES_IGNORE);
    free(requests);

    for (int k = 0; k < h->totalSendCount; ++k) {
        h->elementsToSend[k] -= startRow;       // global -> local
    }
}

// ---- all steps ----------------------------------------------------------------------------
static inline void setup_halo(LocalMatrix *A, MPI_Comm comm, Halo *h) {
    int size;
    MPI_Comm_size(comm, &size);
    int *ext, *recvFrom = ALLOC(int, size);

    int next = identify_externals(A, &ext);                                 // step 1
    int *owner = ALLOC(int, next), *extReordered = ALLOC(int, next);
    int sourceCount = find_owners(A, ext, next, comm, owner, recvFrom);     // step 2
    setup_topology(h, recvFrom, sourceCount, comm);
    localize(A, ext, next, owner, h, extReordered);                         // step 3
    build_send_lists(h, extReordered, A->startRow);                         // step 4

    free(ext);
    free(recvFrom);
    free(owner);
    free(extReordered);
}

// ---- the halo exchange before every SpMV ---------------------------------------------------
static inline void halo_exchange(Halo *h, int nrows, double *x) {
    for (int k = 0; k < h->totalSendCount; ++k) {
        h->sendBuffer[k] = x[h->elementsToSend[k]];
    }
    MPI_Neighbor_alltoallv(h->sendBuffer, h->sendCounts, h->sdispls, MPI_DOUBLE,
                           x + nrows, h->recvCounts, h->rdispls, MPI_DOUBLE, h->comm);
}

static inline void free_halo(Halo *h) {
    free(h->sources);
    free(h->recvCounts);
    free(h->rdispls);
    free(h->destinations);
    free(h->sendCounts);
    free(h->sdispls);
    free(h->elementsToSend);
    free(h->sendBuffer);
    MPI_Comm_free(&h->comm);
}

// ---- helpers for the tests -----------------------------------------------------------------
// prints the rows, nonzeros and externals of every process and its part of the communication graph
static inline void print_halo(const LocalMatrix *A, const Halo *h, MPI_Comm comm) {
    int rank;
    MPI_Comm_rank(comm, &rank);
    char line[LINE_LEN];
    int pos = 0;
    append(line, &pos, "rank %d: rows [%4d, %4d), %5d nnz, %3d externals | from", rank,
           A->startRow, A->startRow + A->nrows, A->nnz, A->next);
    for (int s = 0; s < h->indegree; ++s) {
        append(line, &pos, " %d(%d)", h->sources[s], h->recvCounts[s]);
    }
    append(line, &pos, " | to");
    for (int d = 0; d < h->outdegree; ++d) {
        append(line, &pos, " %d(%d)", h->destinations[d], h->sendCounts[d]);
    }
    print_ordered(comm, line);
}

// the maximum error of y = A x over all processes for x_j = j, where fn and ctx define the matrix
static inline double check_spmv_from(const LocalMatrix *A, int nx, const double *y, MPI_Comm comm,
                                     RowFn fn, const void *ctx) {
    double maxerr = 0.0;
    for (int i = 0; i < A->nrows; ++i) {
        int cols[MAX_ROW];
        double vals[MAX_ROW], ref = 0.0;
        int n = fn(A->startRow + i, A->N, nx, cols, vals, ctx);
        for (int k = 0; k < n; ++k) {
            ref += vals[k] * cols[k];               // x_j = j
        }
        double err = y[i] > ref ? y[i] - ref : ref - y[i];
        if (err > maxerr) {
            maxerr = err;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &maxerr, 1, MPI_DOUBLE, MPI_MAX, comm);
    return maxerr;
}

// the same for the test matrix with grid width nx
static inline double check_spmv(const LocalMatrix *A, int nx, const double *y, MPI_Comm comm) {
    return check_spmv_from(A, nx, y, comm, test_matrix_row, NULL);
}

// a summary of the communication graph over all processes, printed by rank 0: the number of
// messages, the communication volume (elements received), the largest number of neighbors,
// and the load imbalance of the nonzeros
static inline void halo_stats(const LocalMatrix *A, const Halo *h, MPI_Comm comm, const char *label) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    long sum[3] = { h->indegree, A->next, A->nnz };
    long max[3] = { h->indegree > h->outdegree ? h->indegree : h->outdegree, A->next, A->nnz };
    MPI_Allreduce(MPI_IN_PLACE, sum, 3, MPI_LONG, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, max, 3, MPI_LONG, MPI_MAX, comm);
    if (rank == 0) {
        printf("%-24s %4ld messages, max. %2ld neighbors | volume %6ld, max. %5ld per process | "
               "nnz max/avg %.2f\n", label, sum[0], max[0], sum[1], max[1],
               (double)max[2] * size / (double)sum[2]);
    }
}
