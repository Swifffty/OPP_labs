#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <omp.h>

int main() {
    const int N = 27000;
    const double eps = 1e-5;
    const double tau = 0.00001;

    std::vector<double> A(N * N);
    std::vector<double> b(N, (double)N + 1.0);
    std::vector<double> x(N, 0.0);
    std::vector<double> r(N);

    double norm_b = 0.0;
    double norm_r_sq = 0.0;
    double current_rel_residual = 1.0;
    int iteration = 0;

    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = (i == j) ? 2.0 : 1.0;
        }
    }

    #pragma omp parallel for reduction(+:norm_b)
    for (int i = 0; i < N; ++i) {
        norm_b += b[i] * b[i];
    }
    norm_b = std::sqrt(norm_b);

    double start_time = omp_get_wtime();

    #pragma omp parallel shared(A, b, x, r, norm_b, norm_r_sq, current_rel_residual, iteration)
    {
        while (true) {
            #pragma omp for
            for (int i = 0; i < N; ++i) {
                double sum = 0.0;
                for (int j = 0; j < N; ++j) {
                    sum += A[i * N + j] * x[j];
                }
                r[i] = sum;
            }

            #pragma omp single
            {
                norm_r_sq = 0.0;
            }

            #pragma omp for reduction(+:norm_r_sq)
            for (int i = 0; i < N; ++i) {
                r[i] -= b[i];
                x[i] = x[i] - tau * r[i];
                norm_r_sq += r[i] * r[i];
            }

            #pragma omp single
            {
                current_rel_residual = std::sqrt(norm_r_sq) / norm_b;
                iteration++;

                if (iteration % 1000 == 0) {
                    std::cout << "Iteration: " << iteration << ", Error: " << current_rel_residual << std::endl;
                }
            }

            #pragma omp barrier
            if (current_rel_residual <= eps || iteration > 100000 || std::isnan(current_rel_residual)) {
                break;
            }
        }
    }

    double end_time = omp_get_wtime();

    std::cout << "Time: " << end_time - start_time << std::endl;

    double max_error_from_expected = 0.0;
    #pragma omp parallel for reduction(max:max_error_from_expected)
    for (int i = 0; i < N; ++i) {
        double diff = std::abs(x[i] - 1.0);
        if (diff > max_error_from_expected) {
            max_error_from_expected = diff;
        }
    }

    std::cout << "Max diff: " << max_error_from_expected << std::endl;

    if (max_error_from_expected < 0.1) {
        std::cout << "SUCCESS" << std::endl;
    } else {
        std::cout << "FAILED" << std::endl;
    }

    return 0;
}