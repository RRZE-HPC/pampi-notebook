// A 2D solver for the incompressible Navier-Stokes equations (Griebel, Dornseifer, Neunhoeffer),
// MPI-parallel with a 1D domain decomposition in j.
// Written step by step by the cells of cfd-solver.ipynb.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>

enum { NOSLIP = 1, SLIP, OUTFLOW };             // boundary conditions
enum { LEFT = 0, RIGHT, BOTTOM, TOP };          // sides of the domain

typedef struct {
    char problem[16];                           // "dcavity" or "canal"
    int bc[4];                                  // boundary condition on each side
    double re, gx, gy;                          // Reynolds number, body forces
    int imax, jmax;                             // global number of cells
    double xlength, ylength, dx, dy;            // domain size, cell size
    double te, dt, dtBound, tau;                // final time, time step, stability bound, safety factor
    double gamma;                               // upwind factor of the donor-cell scheme
    double omega, eps, res;                     // SOR: relaxation, tolerance, last residual
    int itermax;
    int rank, size;                             // the 1D domain decomposition in j:
    int jmaxLocal, jstart;                      // own rows, rows of the ranks below
    int bottom, top;                            // neighbors, or MPI_PROC_NULL at the domain boundary
    double *u, *v, *p, *rhs, *f, *g;            // fields with ghost layers: (imax + 2) x (jmaxLocal + 2)
} Solver;

// access to the fields; the functions define the local variables imax, u, v, ...
#define IDX(i, j) ((j) * (imax + 2) + (i))
#define U(i, j)   u[IDX(i, j)]
#define V(i, j)   v[IDX(i, j)]
#define P(i, j)   p[IDX(i, j)]
#define F(i, j)   f[IDX(i, j)]
#define G(i, j)   g[IDX(i, j)]
#define RHS(i, j) rhs[IDX(i, j)]

static inline void init_solver(Solver *s, const char *problem, double xlength, double ylength,
                               int imax, int jmax, double re, double te) {
    memset(s, 0, sizeof(*s));
    snprintf(s->problem, sizeof(s->problem), "%s", problem);
    s->xlength = xlength;
    s->ylength = ylength;
    s->imax    = imax;
    s->jmax    = jmax;
    s->dx      = xlength / imax;
    s->dy      = ylength / jmax;
    s->re      = re;
    s->te      = te;
    s->dt      = 0.02;
    s->tau     = 0.5;
    s->gamma   = 0.9;
    s->omega   = 1.7;
    s->eps     = 1e-3;
    s->itermax = 1000;
    s->dtBound = 0.5 * re / (1.0 / (s->dx * s->dx) + 1.0 / (s->dy * s->dy));

    double uinit = 0.0;
    if (strcmp(problem, "canal") == 0) {        // channel: inflow left, outflow right
        s->bc[LEFT] = s->bc[RIGHT] = OUTFLOW;
        s->bc[BOTTOM] = s->bc[TOP] = NOSLIP;
        uinit = 1.0;
    } else {                                    // lid-driven cavity: walls everywhere, the lid on top
        s->bc[LEFT] = s->bc[RIGHT] = s->bc[BOTTOM] = s->bc[TOP] = NOSLIP;
    }

    // 1D domain decomposition in j
    MPI_Comm_rank(MPI_COMM_WORLD, &s->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &s->size);
    s->jmaxLocal = jmax / s->size + (s->rank < jmax % s->size ? 1 : 0);
    s->jstart    = s->rank * (jmax / s->size) + (s->rank < jmax % s->size ? s->rank : jmax % s->size);
    s->bottom    = s->rank > 0 ? s->rank - 1 : MPI_PROC_NULL;
    s->top       = s->rank < s->size - 1 ? s->rank + 1 : MPI_PROC_NULL;

    size_t n = (size_t)(imax + 2) * (s->jmaxLocal + 2);
    s->u   = calloc(n, sizeof(double));
    s->v   = calloc(n, sizeof(double));
    s->p   = calloc(n, sizeof(double));
    s->rhs = calloc(n, sizeof(double));
    s->f   = calloc(n, sizeof(double));
    s->g   = calloc(n, sizeof(double));
    for (size_t k = 0; k < n; ++k)
        s->u[k] = uinit;
}

static inline void free_solver(Solver *s) {
    free(s->u);
    free(s->v);
    free(s->p);
    free(s->rhs);
    free(s->f);
    free(s->g);
}

// ---- communication ------------------------------------------------------------------------------

// is this side of the local block a boundary of the whole domain?
static inline int is_boundary(const Solver *s, int side) {
    if (side == BOTTOM)
        return s->bottom == MPI_PROC_NULL;
    if (side == TOP)
        return s->top == MPI_PROC_NULL;
    return 1;                                   // left and right: every rank, the decomposition is in j
}

// exchange: both ghost rows from the neighbors (rows are contiguous, including the ghost columns)
static inline void comm_exchange(const Solver *s, double *grid) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    MPI_Sendrecv(&grid[IDX(0, jmaxLocal)], imax + 2, MPI_DOUBLE, s->top, 0,
                 &grid[IDX(0, 0)], imax + 2, MPI_DOUBLE, s->bottom, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(&grid[IDX(0, 1)], imax + 2, MPI_DOUBLE, s->bottom, 1,
                 &grid[IDX(0, jmaxLocal + 1)], imax + 2, MPI_DOUBLE, s->top, 1, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
}

// shift: only the bottom ghost row, from the bottom neighbor (for G in the right-hand side)
static inline void comm_shift(const Solver *s, double *grid) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    MPI_Sendrecv(&grid[IDX(0, jmaxLocal)], imax + 2, MPI_DOUBLE, s->top, 2,
                 &grid[IDX(0, 0)], imax + 2, MPI_DOUBLE, s->bottom, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

// global reductions: MPI_MAX for the time step, MPI_SUM for the residual
static inline void comm_reduce(double *value, MPI_Op op) {
    MPI_Allreduce(MPI_IN_PLACE, value, 1, MPI_DOUBLE, op, MPI_COMM_WORLD);
}

// ---- boundary conditions ------------------------------------------------------------------------
static inline void set_boundary_conditions(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *u = s->u, *v = s->v;

    // left and right: on every rank, for the own rows
    for (int j = 1; j <= jmaxLocal; ++j) {
        switch (s->bc[LEFT]) {                  // u lies on the wall, v is mirrored
        case NOSLIP:  U(0, j) = 0.0;     V(0, j) = -V(1, j); break;
        case SLIP:    U(0, j) = 0.0;     V(0, j) =  V(1, j); break;
        case OUTFLOW: U(0, j) = U(1, j); V(0, j) =  V(1, j); break;
        }
        switch (s->bc[RIGHT]) {
        case NOSLIP:  U(imax, j) = 0.0;          V(imax + 1, j) = -V(imax, j); break;
        case SLIP:    U(imax, j) = 0.0;          V(imax + 1, j) =  V(imax, j); break;
        case OUTFLOW: U(imax, j) = U(imax - 1, j); V(imax + 1, j) =  V(imax, j); break;
        }
    }
    // bottom and top: only on the ranks at the domain boundary
    if (is_boundary(s, BOTTOM))
        for (int i = 1; i <= imax; ++i) {
            switch (s->bc[BOTTOM]) {
            case NOSLIP:  V(i, 0) = 0.0;     U(i, 0) = -U(i, 1); break;
            case SLIP:    V(i, 0) = 0.0;     U(i, 0) =  U(i, 1); break;
            case OUTFLOW: V(i, 0) = V(i, 1); U(i, 0) =  U(i, 1); break;
            }
        }
    if (is_boundary(s, TOP))
        for (int i = 1; i <= imax; ++i) {
            switch (s->bc[TOP]) {
            case NOSLIP:  V(i, jmaxLocal) = 0.0;                U(i, jmaxLocal + 1) = -U(i, jmaxLocal); break;
            case SLIP:    V(i, jmaxLocal) = 0.0;                U(i, jmaxLocal + 1) =  U(i, jmaxLocal); break;
            case OUTFLOW: V(i, jmaxLocal) = V(i, jmaxLocal - 1); U(i, jmaxLocal + 1) =  U(i, jmaxLocal); break;
            }
        }
}

// problem-specific conditions: the moving lid, or the parabolic inflow of the channel
static inline void set_special_boundary_condition(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *u = s->u;
    if (strcmp(s->problem, "dcavity") == 0) {
        if (is_boundary(s, TOP))
            for (int i = 1; i < imax; ++i)
                U(i, jmaxLocal + 1) = 2.0 - U(i, jmaxLocal);    // u = 1 on the lid, by averaging
    } else if (strcmp(s->problem, "canal") == 0) {
        for (int j = 1; j <= jmaxLocal; ++j) {
            double y = (s->jstart + j - 0.5) * s->dy;           // global y of the local row j
            U(0, j) = y * (s->ylength - y) * 4.0 / (s->ylength * s->ylength);
        }
    }
}

// ---- F, G and the right-hand side of the pressure equation --------------------------------------
static inline void compute_fg(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *u = s->u, *v = s->v, *f = s->f, *g = s->g;
    const double gamma = s->gamma, dt = s->dt, ire = 1.0 / s->re, idx = 1.0 / s->dx, idy = 1.0 / s->dy;

    comm_exchange(s, u);                        // the stencil needs u and v of the neighbor rows
    comm_exchange(s, v);

    for (int j = 1; j <= jmaxLocal; ++j) {
        for (int i = 1; i <= imax; ++i) {
            // convective terms: central differences blended with the donor-cell (upwind) scheme
            double du2dx = idx * 0.25 * ((U(i, j) + U(i + 1, j)) * (U(i, j) + U(i + 1, j)) -
                                         (U(i, j) + U(i - 1, j)) * (U(i, j) + U(i - 1, j))) +
                           gamma * idx * 0.25 * (fabs(U(i, j) + U(i + 1, j)) * (U(i, j) - U(i + 1, j)) +
                                                 fabs(U(i, j) + U(i - 1, j)) * (U(i, j) - U(i - 1, j)));
            double duvdy = idy * 0.25 * ((V(i, j) + V(i + 1, j)) * (U(i, j) + U(i, j + 1)) -
                                         (V(i, j - 1) + V(i + 1, j - 1)) * (U(i, j) + U(i, j - 1))) +
                           gamma * idy * 0.25 * (fabs(V(i, j) + V(i + 1, j)) * (U(i, j) - U(i, j + 1)) +
                                                 fabs(V(i, j - 1) + V(i + 1, j - 1)) * (U(i, j) - U(i, j - 1)));
            // diffusive terms: central differences
            double du2dx2 = idx * idx * (U(i + 1, j) - 2.0 * U(i, j) + U(i - 1, j));
            double du2dy2 = idy * idy * (U(i, j + 1) - 2.0 * U(i, j) + U(i, j - 1));
            F(i, j) = U(i, j) + dt * (ire * (du2dx2 + du2dy2) - du2dx - duvdy + s->gx);

            double duvdx = idx * 0.25 * ((U(i, j) + U(i, j + 1)) * (V(i, j) + V(i + 1, j)) -
                                         (U(i - 1, j) + U(i - 1, j + 1)) * (V(i, j) + V(i - 1, j))) +
                           gamma * idx * 0.25 * (fabs(U(i, j) + U(i, j + 1)) * (V(i, j) - V(i + 1, j)) +
                                                 fabs(U(i - 1, j) + U(i - 1, j + 1)) * (V(i, j) - V(i - 1, j)));
            double dv2dy = idy * 0.25 * ((V(i, j) + V(i, j + 1)) * (V(i, j) + V(i, j + 1)) -
                                         (V(i, j) + V(i, j - 1)) * (V(i, j) + V(i, j - 1))) +
                           gamma * idy * 0.25 * (fabs(V(i, j) + V(i, j + 1)) * (V(i, j) - V(i, j + 1)) +
                                                 fabs(V(i, j) + V(i, j - 1)) * (V(i, j) - V(i, j - 1)));
            double dv2dx2 = idx * idx * (V(i + 1, j) - 2.0 * V(i, j) + V(i - 1, j));
            double dv2dy2 = idy * idy * (V(i, j + 1) - 2.0 * V(i, j) + V(i, j - 1));
            G(i, j) = V(i, j) + dt * (ire * (dv2dx2 + dv2dy2) - duvdx - dv2dy + s->gy);
        }
    }
    // F and G on the boundary: the velocities themselves
    for (int j = 1; j <= jmaxLocal; ++j) {
        F(0, j)    = U(0, j);
        F(imax, j) = U(imax, j);
    }
    if (is_boundary(s, BOTTOM))
        for (int i = 1; i <= imax; ++i) G(i, 0) = V(i, 0);
    if (is_boundary(s, TOP))
        for (int i = 1; i <= imax; ++i) G(i, jmaxLocal) = V(i, jmaxLocal);
}

static inline void compute_rhs(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *f = s->f, *g = s->g, *rhs = s->rhs;
    const double idx = 1.0 / s->dx, idy = 1.0 / s->dy, idt = 1.0 / s->dt;

    comm_shift(s, g);                           // G(i, j - 1) of the first row belongs to the bottom neighbor

    for (int j = 1; j <= jmaxLocal; ++j)
        for (int i = 1; i <= imax; ++i)
            RHS(i, j) = idt * ((F(i, j) - F(i - 1, j)) * idx + (G(i, j) - G(i, j - 1)) * idy);
}

// ---- pressure: red-black SOR --------------------------------------------------------------------
static inline int solve_pressure(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *p = s->p, *rhs = s->rhs;
    const double dx2 = s->dx * s->dx, dy2 = s->dy * s->dy, idx2 = 1.0 / dx2, idy2 = 1.0 / dy2;
    const double factor = s->omega * 0.5 * dx2 * dy2 / (dx2 + dy2), epssq = s->eps * s->eps;

    int it = 0;
    double res = 1.0;
    while (res >= epssq && it < s->itermax) {
        res = 0.0;                              // reset in every iteration, or the old residual is carried along
        for (int pass = 0; pass < 2; ++pass) {
            comm_exchange(s, p);                // before each color: the other color of the neighbors
            for (int j = 1; j <= jmaxLocal; ++j) {
                // the color depends on the global row index jstart + j
                for (int i = 1 + (s->jstart + j + 1 + pass) % 2; i <= imax; i += 2) {
                    double r = RHS(i, j) - ((P(i + 1, j) - 2.0 * P(i, j) + P(i - 1, j)) * idx2 +
                                            (P(i, j + 1) - 2.0 * P(i, j) + P(i, j - 1)) * idy2);
                    P(i, j) -= factor * r;
                    res += r * r;
                }
            }
        }
        // homogeneous Neumann conditions, only at the domain boundary
        if (is_boundary(s, BOTTOM))
            for (int i = 1; i <= imax; ++i) P(i, 0) = P(i, 1);
        if (is_boundary(s, TOP))
            for (int i = 1; i <= imax; ++i) P(i, jmaxLocal + 1) = P(i, jmaxLocal);
        for (int j = 1; j <= jmaxLocal; ++j) {
            P(0, j)        = P(1, j);
            P(imax + 1, j) = P(imax, j);
        }
        comm_reduce(&res, MPI_SUM);
        res /= (double)s->imax * s->jmax;
        ++it;
    }
    s->res = res;
    return it;
}

// ---- new velocities and the time step -----------------------------------------------------------
static inline void adapt_uv(Solver *s) {
    const int imax = s->imax, jmaxLocal = s->jmaxLocal;
    double *u = s->u, *v = s->v, *p = s->p, *f = s->f, *g = s->g;
    const double fx = s->dt / s->dx, fy = s->dt / s->dy;

#ifndef SKIP_P_EXCHANGE                         // for Exercise 3: compile with -DSKIP_P_EXCHANGE
    comm_exchange(s, p);                        // P(i, j + 1) of the last row: the black points changed after
                                                // the last exchange in the solver (easy to forget)
#endif
    for (int j = 1; j <= jmaxLocal; ++j)
        for (int i = 1; i <= imax; ++i) {
            U(i, j) = F(i, j) - (P(i + 1, j) - P(i, j)) * fx;
            V(i, j) = G(i, j) - (P(i, j + 1) - P(i, j)) * fy;
        }
}

// max |m| over the points the sequential code scans: the own rows, and the boundary rows at the
// bottom and top of the domain - the ghost rows from the neighbors are outdated after adapt_uv()
static inline double max_abs(const Solver *s, const double *m) {
    const int first = is_boundary(s, BOTTOM) ? 0 : 1;
    const int last  = is_boundary(s, TOP) ? s->jmaxLocal + 1 : s->jmaxLocal;
    const size_t rowlen = (size_t)s->imax + 2;
    double maxval = 0.0;
    for (size_t k = first * rowlen; k < (last + 1) * rowlen; ++k)
        if (fabs(m[k]) > maxval)
            maxval = fabs(m[k]);
    comm_reduce(&maxval, MPI_MAX);              // the time step must be the same on all ranks
    return maxval;
}

static inline void compute_timestep(Solver *s) {
    double dt = s->dtBound;
    const double umax = max_abs(s, s->u), vmax = max_abs(s, s->v);
    if (umax > 0.0 && s->dx / umax < dt)
        dt = s->dx / umax;
    if (vmax > 0.0 && s->dy / vmax < dt)
        dt = s->dy / vmax;
    s->dt = s->tau * dt;
}

// ---- output: collect the fields on rank 0 and write u, v, p at the cell centers ----------------
static inline void write_result(const Solver *s, const char *filename) {
    const int imax = s->imax, jmax = s->jmax;
    const int rowlen = imax + 2;

    // every rank sends its own rows - the lowest and the highest rank also the boundary row
    const int first = is_boundary(s, BOTTOM) ? 0 : 1;
    const int last  = is_boundary(s, TOP) ? s->jmaxLocal + 1 : s->jmaxLocal;
    const int count = (last - first + 1) * rowlen;
    int *counts = NULL, *displs = NULL;
    double *ug = NULL, *vg = NULL, *pg = NULL;
    if (s->rank == 0) {
        counts = malloc(s->size * sizeof(int));
        displs = malloc(s->size * sizeof(int));
        size_t n = (size_t)rowlen * (jmax + 2);
        ug = malloc(n * sizeof(double));
        vg = malloc(n * sizeof(double));
        pg = malloc(n * sizeof(double));
    }
    MPI_Gather(&count, 1, MPI_INT, counts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (s->rank == 0) {
        displs[0] = 0;
        for (int r = 1; r < s->size; ++r)
            displs[r] = displs[r - 1] + counts[r - 1];
    }
    double *fields[3] = { s->u, s->v, s->p }, *global[3] = { ug, vg, pg };
    for (int k = 0; k < 3; ++k)
        MPI_Gatherv(fields[k] + first * rowlen, count, MPI_DOUBLE, global[k], counts, displs,
                    MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (s->rank == 0) {
        // binary file: imax, jmax (int), then u, v, p at the cell centers, row by row (double)
        FILE *fp = fopen(filename, "wb");
        if (fp == NULL) {
            perror(filename);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int dims[2] = { imax, jmax };
        fwrite(dims, sizeof(int), 2, fp);
        double *row = malloc(imax * sizeof(double));
        for (int k = 0; k < 3; ++k)
            for (int j = 1; j <= jmax; ++j) {
                for (int i = 1; i <= imax; ++i) {
                    if (k == 0)
                        row[i - 1] = 0.5 * (ug[j * rowlen + i - 1] + ug[j * rowlen + i]);   // u: average in x
                    else if (k == 1)
                        row[i - 1] = 0.5 * (vg[(j - 1) * rowlen + i] + vg[j * rowlen + i]); // v: average in y
                    else
                        row[i - 1] = pg[j * rowlen + i];
                }
                fwrite(row, sizeof(double), imax, fp);
            }
        fclose(fp);
        free(row);
        free(counts);
        free(displs);
        free(ug);
        free(vg);
        free(pg);
    }
}
