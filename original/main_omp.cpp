#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <omp.h>

using namespace std;

struct Point { double x, y; };

static double polygonArea(const vector<Point>& poly) {
    double area = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        size_t j = (i + 1) % poly.size();
        area += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return 0.5 * fabs(area);
}

static vector<Point> clipPolygon(const vector<Point>& poly, int edge, double val) {
    vector<Point> out;
    if (poly.empty()) return out;
    auto inside = [&](const Point& p) {
        if (edge == 0) return p.x >= val;
        if (edge == 1) return p.x <= val;
        if (edge == 2) return p.y >= val;
        return p.y <= val;
    };
    auto intersect = [&](const Point& a, const Point& b) {
        Point p;
        if (edge == 0 || edge == 1) {
            double t = (val - a.x) / (b.x - a.x);
            p.x = val; p.y = a.y + t * (b.y - a.y);
        } else {
            double t = (val - a.y) / (b.y - a.y);
            p.y = val; p.x = a.x + t * (b.x - a.x);
        }
        return p;
    };
    for (size_t i = 0; i < poly.size(); ++i) {
        Point cur = poly[i];
        Point prev = poly[(i + poly.size() - 1) % poly.size()];
        bool curIn = inside(cur), prevIn = inside(prev);
        if (curIn) {
            if (!prevIn) out.push_back(intersect(prev, cur));
            out.push_back(cur);
        } else if (prevIn) {
            out.push_back(intersect(prev, cur));
        }
    }
    return out;
}

static double areaIntersection(double x0, double x1, double y0, double y1) {
    vector<Point> poly = {{-3, 0}, {3, 0}, {2, 3}, {-2, 3}};
    poly = clipPolygon(poly, 0, x0);
    poly = clipPolygon(poly, 1, x1);
    poly = clipPolygon(poly, 2, y0);
    poly = clipPolygon(poly, 3, y1);
    return polygonArea(poly);
}

int main(int argc, char** argv) {
    int M = 80, N = 80;
    int nthreads = 1;
    if (argc >= 2) nthreads = atoi(argv[1]);
    if (argc >= 4) { M = atoi(argv[2]); N = atoi(argv[3]); }
    omp_set_num_threads(nthreads);

    const double A1 = -4.0, B1 = 4.0;
    const double A2 = -1.0, B2 = 4.0;
    const double h1 = (B1 - A1) / M;
    const double h2 = (B2 - A2) / N;
    const double hmax = max(h1, h2);
    const double eps = hmax * hmax;
    const double inv_eps2 = 1.0 / (eps * eps);

    const int nunk = (M - 1) * (N - 1);
    vector<double> w(nunk, 0.0), r(nunk), z(nunk), p(nunk), Ap(nunk);
    vector<double> B(nunk), D(nunk), Q(nunk), F(nunk);

    double t_pre_start = omp_get_wtime();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i < M; ++i) {
        for (int j = 1; j < N; ++j) {
            int idx = (i - 1) * (N - 1) + (j - 1);
            double xi = A1 + i * h1;
            double yj = A2 + j * h2;
            double x0 = xi - 0.5 * h1, x1 = xi + 0.5 * h1;
            double y0 = yj - 0.5 * h2, y1 = yj + 0.5 * h2;
            double S = areaIntersection(x0, x1, y0, y1);
            double cellArea = h1 * h2;

            // ===== sanity-check =====
            if (S < -1e-12 || S > cellArea + 1e-12) {
                std::cerr << "BUG: S out of range: S=" << S
                          << " cellArea=" << cellArea
                          << " i=" << i << " j=" << j << std::endl;
            }
            if (S < 1e-12 && Q[idx] > 1e-12) {
                std::cerr << "BUG: D-cell with Q>0  i=" << i << " j=" << j << std::endl;
            }
            if (S > cellArea - 1e-12 && Q[idx] > 1e-12 && Q[idx] < inv_eps2 - 1e-12) {
                std::cerr << "BUG: D-hat cell with reduced Q  i=" << i
                          << " j=" << j << std::endl;
            }
            // ========================

            Q[idx] = (cellArea - S) / cellArea * inv_eps2;
            F[idx] = S / cellArea * 1.0;

            double v0ij = sin(xi + yj);
            double Bij = F[idx] + Q[idx] * v0ij;
            if (i == 1)   Bij += sin(A1 + yj) / (h1 * h1);
            if (i == M-1) Bij += sin(B1 + yj) / (h1 * h1);
            if (j == 1)   Bij += sin(xi + A2) / (h2 * h2);
            if (j == N-1) Bij += sin(xi + B2) / (h2 * h2);
            B[idx] = Bij;

            D[idx] = 2.0 / (h1 * h1) + 2.0 / (h2 * h2) + Q[idx];
        }
    }
    double t_pre_end = omp_get_wtime();

    double normB2 = 0.0;
    #pragma omp parallel for reduction(+:normB2)
    for (int k = 0; k < nunk; ++k) normB2 += B[k] * B[k];
    const double normB = sqrt(normB2);
    const double tol = 1e-8;
    const int maxiter = 10000;

    int repeats = (M <= 100 && N <= 100) ? 100 : 10;
    double t_solve_total = 0.0;
    int iter = 0;

    for (int rep = 0; rep < repeats; ++rep) {
        #pragma omp parallel for
        for (int k = 0; k < nunk; ++k) {
            w[k] = 0.0;
            r[k] = B[k];
            z[k] = r[k] / D[k];
            p[k] = z[k];
        }
        double rz_old = 0.0;
        #pragma omp parallel for reduction(+:rz_old)
        for (int k = 0; k < nunk; ++k) rz_old += r[k] * z[k];

        iter = 0;
        double t0 = omp_get_wtime();

        while (iter < maxiter) {
            #pragma omp parallel for collapse(2) schedule(static)
            for (int i = 1; i < M; ++i) {
                for (int j = 1; j < N; ++j) {
                    int idx = (i - 1) * (N - 1) + (j - 1);
                    double val = (2.0/(h1*h1) + 2.0/(h2*h2) + Q[idx]) * p[idx];
                    if (i > 1)   val -= p[(i - 2)*(N - 1) + (j - 1)] / (h1*h1);
                    if (i < M-1) val -= p[i*(N - 1) + (j - 1)]     / (h1*h1);
                    if (j > 1)   val -= p[(i - 1)*(N - 1) + (j - 2)] / (h2*h2);
                    if (j < N-1) val -= p[(i - 1)*(N - 1) + j]     / (h2*h2);
                    Ap[idx] = val;
                }
            }

            double pAp = 0.0;
            #pragma omp parallel for reduction(+:pAp)
            for (int k = 0; k < nunk; ++k) pAp += p[k] * Ap[k];
            if (pAp <= 0.0) break;

            const double alpha = rz_old / pAp;

            double normr2 = 0.0;
            #pragma omp parallel for reduction(+:normr2)
            for (int k = 0; k < nunk; ++k) {
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                normr2 += r[k] * r[k];
            }
            ++iter;
            if (sqrt(normr2) / normB < tol) break;

            double rz_new = 0.0;
            #pragma omp parallel for reduction(+:rz_new)
            for (int k = 0; k < nunk; ++k) {
                z[k] = r[k] / D[k];
                rz_new += r[k] * z[k];
            }

            const double beta = rz_new / rz_old;
            #pragma omp parallel for
            for (int k = 0; k < nunk; ++k) p[k] = z[k] + beta * p[k];

            rz_old = rz_new;
        }

        t_solve_total += omp_get_wtime() - t0;
    }

    double t_solve = t_solve_total / repeats;
    double t_pre = t_pre_end - t_pre_start;

    string fname = "sol_" + to_string(M) + "_" + to_string(N)
                 + "_t" + to_string(nthreads) + ".txt";
    {
        ofstream out(fname);
        out << M << " " << N << "\n";
        for (int i = 0; i <= M; ++i) {
            double xi = A1 + i * h1;
            for (int j = 0; j <= N; ++j) {
                double yj = A2 + j * h2;
                double val;
                if (i == 0 || i == M || j == 0 || j == N)
                    val = sin(xi + yj);
                else
                    val = w[(i - 1) * (N - 1) + (j - 1)];
                out << xi << " " << yj << " " << val << "\n";
            }
        }
    }

    cout << "threads=" << nthreads
         << "  M=" << M << " N=" << N
         << "  iter=" << iter
         << "  t_pre=" << fixed << setprecision(4) << t_pre  << " s"
         << "  t_solve=" << t_solve << " s"
         << "  t_total=" << (t_pre + t_solve) << " s"
         << endl;

    return 0;
}
