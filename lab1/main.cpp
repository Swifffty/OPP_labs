#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <chrono>

double vector_norm(const std::vector<double>& v) {
    double sum = 0.0;
    for (double x : v) {
        sum += x * x;
    }
    return std::sqrt(sum);
}

void matrix_vector_mult(int N, const std::vector<double>& A, const std::vector<double>& x, std::vector<double>& res) {
    for (int i = 0; i < N; ++i) {
        res[i] = 0.0;
        for (int j = 0; j < N; ++j) {
            res[i] += A[i * N + j] * x[j];
        }
    }
}

int main() {
    const int N = 27000;
    const double eps = 1e-5;
    const double tau = 0.00001;

    std::vector<double> A(N * N);
    std::vector<double> b(N, (double)N + 1.0);
    std::vector<double> x(N, 0.0);
    std::vector<double> r(N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = (i == j) ? 2.0 : 1.0;
        }
    }

    double norm_b = vector_norm(b);
    double current_rel_residual = 1.0;
    int iteration = 0;

    auto start_time = std::chrono::high_resolution_clock::now();

    while (current_rel_residual > eps) {
        matrix_vector_mult(N, A, x, r);
        for (int i = 0; i < N; ++i) {
            r[i] -= b[i];
        }

        for (int i = 0; i < N; ++i) {
            x[i] = x[i] - tau * r[i];
        }

        current_rel_residual = vector_norm(r) / norm_b;
        iteration++;

        if (iteration % 1000 == 0) {
            std::cout << "Iteration: " << iteration << ", Error: " << current_rel_residual << std::endl;
        }

        if (std::isnan(current_rel_residual) || iteration > 100000) break;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end_time - start_time;

    std::cout << "Solved in " << iteration << " iterations." << std::endl;
    std::cout << "Execution time: " << std::fixed << std::setprecision(4) << duration.count() << " seconds." << std::endl;

    double max_error_from_expected = 0.0;
    for (int i = 0; i < N; ++i) {
        double diff = std::abs(x[i] - 1.0);
        if (diff > max_error_from_expected) {
            max_error_from_expected = diff;
        }
    }

    std::cout << "Max deviation from expected solution (all 1.0): " << max_error_from_expected << std::endl;

    if (max_error_from_expected < 0.1) {
        std::cout << "SUCCESS: Solution matches expected vector." << std::endl;
    } else {
        std::cout << "FAILED: Solution is too far from expected vector." << std::endl;
    }

    return 0;
}