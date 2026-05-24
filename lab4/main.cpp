#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <mpi.h>

const double X0 = -1.0;
const double Y0 = -1.0;
const double Z0 = -1.0;

const double DX = 2.0;
const double DY = 2.0;
const double DZ = 2.0;

const double A = 1e5;

const double EPS = 1e-8;
const int NX = 200;
const int NY = 200;
const int NZ = 200;

inline double phi_exact(double x, double y, double z) {
    return x * x + y * y + z * z;
}

inline double rho(double x, double y, double z) {
    return 6.0 - A * phi_exact(x, y, z);
}

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);

    int rank;
    int size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

        double hx = DX / (NX - 1);
        double hy = DY / (NY - 1);
        double hz = DZ / (NZ - 1);

    double inv_hx2 = 1.0 / (hx * hx);
    double inv_hy2 = 1.0 / (hy * hy);
    double inv_hz2 = 1.0 / (hz * hz);

    double denom = 2.0 * inv_hx2 + 2.0 * inv_hy2 + 2.0 * inv_hz2 + A;

    int inner_layers = NZ - 2;
    int base_layers = inner_layers / size;
    int remainder = inner_layers % size;

    int local_layers = base_layers + (rank < remainder ? 1 : 0);
    int start_k = 1 + rank * base_layers + std::min(rank, remainder);
    int local_nz = local_layers + 2;

    size_t layer_size = (size_t)NX * NY;
    std::vector<double> phi(local_nz * layer_size,0.0);
    std::vector<double> next_phi(local_nz * layer_size,0.0);
    std::vector<double> rhs(local_nz * layer_size,0.0);
    auto idx = [&](int k, int j, int i) {return (size_t)k * layer_size + j * NX + i;};

    double start_time = MPI_Wtime();

    for (int k = 0; k < local_nz; ++k) {
        int global_k = start_k - 1 + k;
        double z = Z0 + global_k * hz;
        for (int j = 0; j < NY; ++j) {
            double y = Y0 + j * hy;
            for (int i = 0; i < NX; ++i) {
                double x = X0 + i * hx;
                rhs[idx(k, j, i)] = rho(x, y, z);
                bool boundary = (i == 0) || (i == NX - 1) ||(j == 0) ||(j == NY - 1) ||(global_k == 0) || (global_k == NZ - 1);

                if (boundary) {
                    double value = phi_exact(x, y, z);
                    phi[idx(k, j, i)] = value;
                    next_phi[idx(k, j, i)] = value;
                }
            }
        }
    }

    auto compute_layer = [&](int k) {
        double max_diff = 0.0;
        for (int j = 1; j < NY - 1; ++j) {
            for (int i = 1; i < NX - 1; ++i) {
                size_t p = idx(k, j, i);
                double value = ((phi[idx(k, j, i + 1)] + phi[idx(k, j, i - 1)]) * inv_hx2 + (phi[idx(k, j + 1, i)] + phi[idx(k, j - 1, i)]) * inv_hy2 + (phi[idx(k + 1, j, i)] + phi[idx(k - 1, j, i)]) * inv_hz2 - rhs[p]) / denom;
                next_phi[p] = value;
                max_diff = std::max( max_diff, std::abs(value - phi[p]));
            }
        }
        return max_diff;
    };

    double global_diff = EPS + 1.0;
    int iterations = 0;
    while (global_diff > EPS) {
        double local_diff = 0.0;
        MPI_Request requests[4];
        int request_count = 0;
        if (local_layers > 0) {
            local_diff = std::max(local_diff,compute_layer(1));
            if (local_layers > 1) {
                local_diff = std::max(local_diff, compute_layer(local_nz - 2));
            }
        }

        if (rank > 0) {
            MPI_Irecv(phi.data(),layer_size,MPI_DOUBLE,rank - 1,0,MPI_COMM_WORLD,&requests[request_count++]);
            MPI_Isend(next_phi.data() + layer_size,layer_size,MPI_DOUBLE,rank - 1,1,MPI_COMM_WORLD,&requests[request_count++]);
        }
        if (rank < size - 1) {
            MPI_Irecv(phi.data() + (local_nz - 1) * layer_size,layer_size, MPI_DOUBLE, rank + 1,1, MPI_COMM_WORLD, &requests[request_count++]);
            MPI_Isend(next_phi.data() + (local_nz - 2) * layer_size, layer_size, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &requests[request_count++]);
        }

        for (int k = 2; k < local_nz - 2; ++k) {
            local_diff = std::max(local_diff,compute_layer(k));
        }

        if (request_count > 0) {
            MPI_Waitall(request_count,requests, MPI_STATUSES_IGNORE);
        }

        MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        phi.swap(next_phi);
        iterations++;
    }

    double end_time = MPI_Wtime();
    double local_error = 0.0;

    for (int k = 1; k < local_nz - 1; ++k) {
        int global_k = start_k - 1 + k;
        double z = Z0 + global_k * hz;

        for (int j = 0; j < NY; ++j) {
            double y = Y0 + j * hy;

            for (int i = 0; i < NX; ++i) {
                double x = X0 + i * hx;
                double exact = phi_exact(x, y, z);
                local_error = std::max( local_error,std::abs(phi[idx(k, j, i)] - exact));
            }
        }
    }

    double global_error = 0.0;

    MPI_Reduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {

        std::cout << "\n===== RESULT =====\n";
        std::cout << "Grid: " << NX << "x" << NY << "x" << NZ << "\n";

        std::cout << "MPI processes: " << size << "\n";

        std::cout << "Iterations: " << iterations << "\n";

        std::cout << "Execution time: " << std::fixed << std::setprecision(4) << (end_time - start_time) << " sec\n";

        std::cout << "Max error: " << std::scientific << global_error << "\n";

        if (global_error < 1e-6) {
            std::cout << "Verification: SUCCESS\n";
        }
        else {
            std::cout << "Verification: FAILURE\n";
        }
    }
    MPI_Finalize();
    return 0;
}