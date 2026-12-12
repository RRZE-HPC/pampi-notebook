#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>
#include <cfd-solver.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // command line: [output file [imax jmax [Re [final time]]]]
    const char *filename = argc > 1 ? argv[1] : "data/cfd-dcavity.dat";
    const int imax  = argc > 3 ? atoi(argv[2]) : 64;
    const int jmax  = argc > 3 ? atoi(argv[3]) : 64;
    const double re = argc > 4 ? atof(argv[4]) : 100.0;
    const double te = argc > 5 ? atof(argv[5]) : 10.0;

    Solver s;
    init_solver(&s, "dcavity", 1.0, 1.0, imax, jmax, re, te);   // lid-driven cavity in the unit square
    if (rank == 0)
        printf("cavity %d x %d, Re = %g, until t = %g, %d processes\n", imax, jmax, re, te, size);

    double t = 0.0, t0 = MPI_Wtime();
    int nsteps = 0;
    long iterations = 0;
    while (t < s.te) {
        compute_timestep(&s);
        set_boundary_conditions(&s);
        set_special_boundary_condition(&s);
        compute_fg(&s);
        compute_rhs(&s);
        iterations += solve_pressure(&s);
        adapt_uv(&s);
        t += s.dt;
        ++nsteps;
        if (rank == 0 && nsteps % 1000 == 0)
            printf("step %5d: t = %6.3f, dt = %.5f, residual %.2e\n", nsteps, t, s.dt, sqrt(s.res));
    }
    if (rank == 0)
        printf("%d time steps, %ld pressure iterations, %.2f s\n", nsteps, iterations, MPI_Wtime() - t0);

    write_result(&s, filename);
    free_solver(&s);

    MPI_Finalize();
    return 0;
}
