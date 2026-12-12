#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <cstdlib>
#include <algorithm>
using namespace std;

struct Point { double x, y; };

static double polyArea(const vector<Point>& p) {
    double a = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        size_t j = (i + 1) % p.size();
        a += p[i].x * p[j].y - p[j].x * p[i].y;
    }
    return 0.5 * fabs(a);
}

static vector<Point> clipPoly(const vector<Point>& poly, int edge, double val) {
    vector<Point> out;
    if (poly.empty()) return out;
    for (size_t i = 0; i < poly.size(); ++i) {
        Point cur = poly[i];
        Point prev = poly[(i + poly.size() - 1) % poly.size()];
        auto inside = [&](const Point& p) {
            if (edge == 0) return p.x >= val;
            if (edge == 1) return p.x <= val;
            if (edge == 2) return p.y >= val;
            return p.y <= val;
        };
        auto isect = [&](const Point& a, const Point& b) {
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
        bool ci = inside(cur), pi = inside(prev);
        if (ci) {
            if (!pi) out.push_back(isect(prev, cur));
            out.push_back(cur);
        } else if (pi) {
            out.push_back(isect(prev, cur));
        }
    }
    return out;
}

static double areaIntersection(double x0, double x1, double y0, double y1) {
    vector<Point> poly = {{-3, 0}, {3, 0}, {2, 3}, {-2, 3}};
    poly = clipPoly(poly, 0, x0);
    poly = clipPoly(poly, 1, x1);
    poly = clipPoly(poly, 2, y0);
    poly = clipPoly(poly, 3, y1);
    return polyArea(poly);
}

static vector<int> distribute(int n, int k) {
    vector<int> s(k);
    for (int i = 0; i < k; ++i) s[i] = ((i + 1) * n) / k - (i * n) / k;
    return s;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Аргументы: M N [nthreads]
    int M = 80, N = 80, nthreads = 4;
    if (argc >= 3) { M = atoi(argv[1]); N = atoi(argv[2]); }
    if (argc >= 4) { nthreads = atoi(argv[3]); }
    omp_set_num_threads(nthreads);
    omp_set_dynamic(0);

    // ---- Декомпозиция (та же логика, что в MPI-версии) ----
    int best_px = 1, best_py = size;
    double best_score = 1e18;
    for (int d = 1; d <= size; ++d) {
        if (size % d) continue;
        int cpy = size / d;
        vector<int> sx = distribute(M - 1, d);
        vector<int> sy = distribute(N - 1, cpy);
        double rmin = 1e18, rmax = 0.0;
        for (size_t a = 0; a < sx.size(); ++a)
            for (size_t b = 0; b < sy.size(); ++b) {
                double rr = (double)sx[a] / sy[b];
                if (rr < rmin) rmin = rr;
                if (rr > rmax) rmax = rr;
            }
        if (rmin >= 0.5 - 1e-9 && rmax <= 2.0 + 1e-9) {
            double sc = fabs(log(((double)(M-1)/d) / ((double)(N-1)/cpy)));
            if (sc < best_score) { best_score = sc; best_px = d; best_py = cpy; }
        }
    }
    int px = best_px, py = best_py;

    int dims[2] = {py, px};
    int periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int coords[2];
    MPI_Cart_coords(cart, rank, 2, coords);
    int py_idx = coords[0], px_idx = coords[1];

    int left_r, right_r, bot_r, top_r;
    MPI_Cart_shift(cart, 1, 1, &left_r,  &right_r);
    MPI_Cart_shift(cart, 0, 1, &bot_r,   &top_r);

    vector<int> Mx = distribute(M - 1, px);
    vector<int> Ny = distribute(N - 1, py);
    int mx_local = Mx[px_idx];
    int my_local = Ny[py_idx];

    int Ix0 = 0;
    for (int k = 0; k < px_idx; ++k) Ix0 += Mx[k];
    int Iy0 = 0;
    for (int k = 0; k < py_idx; ++k) Iy0 += Ny[k];
    int i_start = 1 + Ix0;
    int j_start = 1 + Iy0;

    int lx = mx_local + 2;
    int ly = my_local + 2;
    int tot = lx * ly;

    vector<double> w(tot, 0.0), r(tot, 0.0), z(tot, 0.0), p(tot, 0.0), Ap(tot, 0.0);
    vector<double> B(tot, 0.0), D(tot, 0.0), Qv(tot, 0.0);

    const double A1 = -4.0, B1 = 4.0, A2 = -1.0, B2 = 4.0;
    const double h1 = (B1 - A1) / M;
    const double h2 = (B2 - A2) / N;
    const double hmax = max(h1, h2);
    const double eps = hmax * hmax;
    const double inv_eps2 = 1.0 / (eps * eps);
    const double h1sq = h1 * h1;
    const double h2sq = h2 * h2;

    double t_pre0 = MPI_Wtime();
    #pragma omp parallel for collapse(2) schedule(static)
    for (int li = 1; li <= mx_local; ++li) {
        for (int lj = 1; lj <= my_local; ++lj) {
            int i = i_start + li - 1;
            int j = j_start + lj - 1;
            double xi = A1 + i * h1;
            double yj = A2 + j * h2;
            double S = areaIntersection(xi - 0.5*h1, xi + 0.5*h1,
                                        yj - 0.5*h2, yj + 0.5*h2);
            double ca = h1 * h2;
            int c = li * ly + lj;
            Qv[c] = (ca - S) / ca * inv_eps2;
            double Fij = S / ca;
            double v0ij = sin(xi + yj);
            double Bi = Fij + Qv[c] * v0ij;
            if (i == 1)   Bi += sin(A1 + yj) / h1sq;
            if (i == M-1) Bi += sin(B1 + yj) / h1sq;
            if (j == 1)   Bi += sin(xi + A2) / h2sq;
            if (j == N-1) Bi += sin(xi + B2) / h2sq;
            B[c] = Bi;
            D[c] = 2.0 / h1sq + 2.0 / h2sq + Qv[c];
        }
    }
    double t_pre = MPI_Wtime() - t_pre0;

    double Bloc2 = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:Bloc2) schedule(static)
    for (int li = 1; li <= mx_local; ++li)
        for (int lj = 1; lj <= my_local; ++lj) {
            int c = li * ly + lj;
            Bloc2 += B[c] * B[c];
        }
    double Bglob2;
    MPI_Allreduce(&Bloc2, &Bglob2, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double normB = sqrt(Bglob2);
    const double tol = 1e-8;
    const int maxiter = 10000;

    int maxHalo = max(mx_local, my_local);
    vector<double> hsend(maxHalo), hrecv(maxHalo);

    auto matvec = [&]() {
        // ===== MPI-обмен гало: только главная нить =====
        MPI_Status st;
        if (px_idx > 0) {
            MPI_Sendrecv(&p[1 * ly + 1], my_local, MPI_DOUBLE, left_r, 11,
                         &p[0 * ly + 1], my_local, MPI_DOUBLE, left_r, 11,
                         cart, &st);
        } else {
            for (int lj = 1; lj <= my_local; ++lj) p[0 * ly + lj] = 0.0;
        }
        if (px_idx < px - 1) {
            MPI_Sendrecv(&p[mx_local * ly + 1], my_local, MPI_DOUBLE, right_r, 11,
                         &p[(mx_local + 1) * ly + 1], my_local, MPI_DOUBLE, right_r, 11,
                         cart, &st);
        } else {
            for (int lj = 1; lj <= my_local; ++lj) p[(mx_local + 1) * ly + lj] = 0.0;
        }
        if (py_idx > 0) {
            for (int li = 1; li <= mx_local; ++li) hsend[li - 1] = p[li * ly + 1];
            MPI_Sendrecv(hsend.data(), mx_local, MPI_DOUBLE, bot_r, 13,
                         hrecv.data(), mx_local, MPI_DOUBLE, bot_r, 13,
                         cart, &st);
            for (int li = 1; li <= mx_local; ++li) p[li * ly + 0] = hrecv[li - 1];
        } else {
            for (int li = 1; li <= mx_local; ++li) p[li * ly + 0] = 0.0;
        }
        if (py_idx < py - 1) {
            for (int li = 1; li <= mx_local; ++li) hsend[li - 1] = p[li * ly + my_local];
            MPI_Sendrecv(hsend.data(), mx_local, MPI_DOUBLE, top_r, 13,
                         hrecv.data(), mx_local, MPI_DOUBLE, top_r, 13,
                         cart, &st);
            for (int li = 1; li <= mx_local; ++li) p[li * ly + (my_local + 1)] = hrecv[li - 1];
        } else {
            for (int li = 1; li <= mx_local; ++li) p[li * ly + (my_local + 1)] = 0.0;
        }

        // ===== Локальный stencil: параллельно =====
        #pragma omp parallel for collapse(2) schedule(static)
        for (int li = 1; li <= mx_local; ++li)
            for (int lj = 1; lj <= my_local; ++lj) {
                int c = li * ly + lj;
                Ap[c] = (2.0/h1sq + 2.0/h2sq + Qv[c]) * p[c]
                      - p[(li - 1) * ly + lj] / h1sq
                      - p[(li + 1) * ly + lj] / h1sq
                      - p[li * ly + (lj - 1)] / h2sq
                      - p[li * ly + (lj + 1)] / h2sq;
            }
    };

    // ===== Инициализация =====
    #pragma omp parallel for collapse(2) schedule(static)
    for (int li = 1; li <= mx_local; ++li)
        for (int lj = 1; lj <= my_local; ++lj) {
            int c = li * ly + lj;
            r[c] = B[c];
            z[c] = r[c] / D[c];
            p[c] = z[c];
        }
    double rz_loc = 0.0;
    #pragma omp parallel for collapse(2) reduction(+:rz_loc) schedule(static)
    for (int li = 1; li <= mx_local; ++li)
        for (int lj = 1; lj <= my_local; ++lj) {
            int c = li * ly + lj;
            rz_loc += r[c] * z[c];
        }
    double rz_glob;
    MPI_Allreduce(&rz_loc, &rz_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    int iter = 0;
    double t_solve0 = MPI_Wtime();
    while (iter < maxiter) {
        matvec();

        double pAp_loc = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:pAp_loc) schedule(static)
        for (int li = 1; li <= mx_local; ++li)
            for (int lj = 1; lj <= my_local; ++lj) {
                int c = li * ly + lj;
                pAp_loc += p[c] * Ap[c];
            }
        double pAp_glob;
        MPI_Allreduce(&pAp_loc, &pAp_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (pAp_glob <= 0) break;
        double alpha = rz_glob / pAp_glob;

        double nr2_loc = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:nr2_loc) schedule(static)
        for (int li = 1; li <= mx_local; ++li)
            for (int lj = 1; lj <= my_local; ++lj) {
                int c = li * ly + lj;
                w[c] += alpha * p[c];
                r[c] -= alpha * Ap[c];
                nr2_loc += r[c] * r[c];
            }
        ++iter;
        double nr2_glob;
        MPI_Allreduce(&nr2_loc, &nr2_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (sqrt(nr2_glob) / normB < tol) break;

        double rzn_loc = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:rzn_loc) schedule(static)
        for (int li = 1; li <= mx_local; ++li)
            for (int lj = 1; lj <= my_local; ++lj) {
                int c = li * ly + lj;
                z[c] = r[c] / D[c];
                rzn_loc += r[c] * z[c];
            }
        double rzn_glob;
        MPI_Allreduce(&rzn_loc, &rzn_glob, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double beta = rzn_glob / rz_glob;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int li = 1; li <= mx_local; ++li)
            for (int lj = 1; lj <= my_local; ++lj) {
                int c = li * ly + lj;
                p[c] = z[c] + beta * p[c];
            }
        rz_glob = rzn_glob;
    }
    double t_solve = MPI_Wtime() - t_solve0;

    double t_pre_max, t_solve_max;
    MPI_Reduce(&t_pre,   &t_pre_max,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_solve, &t_solve_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "MPI+OMP  procs=" << size
             << "  omp_threads=" << nthreads
             << "  grid=" << px << "x" << py
             << "  M=" << M << " N=" << N
             << "  iter=" << iter
             << "  t_pre=" << fixed << setprecision(4) << t_pre_max << " s"
             << "  t_solve=" << t_solve_max << " s"
             << "  t_total=" << (t_pre_max + t_solve_max) << " s"
             << endl;
    }
    MPI_Finalize();
    return 0;
}
