#pragma once
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <cmath>
#include <string>
#include <iostream>
#include <stdexcept>

inline double wall_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double env_double(const char* key, double fallback) {
    const char* s = std::getenv(key);
    if (!s) return fallback;
    char* end = 0;
    double v = std::strtod(s, &end);
    if (!end || *end || !std::isfinite(v) || v <= 0) throw std::runtime_error(std::string("Invalid ")+key);
    return v;
}
inline int env_int(const char* key, int fallback) {
    return static_cast<int>(env_double(key, fallback));
}
enum Phase { INIT, COEFF, CG_INIT, STENCIL, DOT, UPDATE, PRECOND, DIRECTION,
             PACK, UNPACK, H2D, D2H, HALO, ALLREDUCE, SOLVE, VERIFY, OUTPUT,
             CLEANUP, FINALIZE, TOTAL, PHASE_COUNT };
static const char* phase_names[PHASE_COUNT] = {
    "init","coeff","cg_init","stencil","dot","update","precond","direction",
    "pack","unpack","h2d","d2h","halo","allreduce","solve","verify","output",
    "cleanup","finalize","total"};
struct Measures {
    double t[PHASE_COUNT];
    Measures() { for (int i=0;i<PHASE_COUNT;++i) t[i]=0; }
};
struct ScopeTime {
    double start; double& total;
    ScopeTime(double& v): start(wall_now()), total(v) {}
    ~ScopeTime() { total += wall_now()-start; }
};
inline std::string result_prefix() {
    const char* p=std::getenv("OUT_PREFIX");
    return p ? p : "result";
}
inline void write_result(const char* version,int rank,int size,int threads,int M,int N,
                         int it,double tol,double residual,const Measures& m,bool ok,
                         double sumw=0,double normw=0) {
    std::string path=result_prefix()+".rank"+std::to_string(rank)+".json";
    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("Cannot write "+path);
    out << std::setprecision(17) << "{\"version\":\"" << version << "\",\"rank\":" << rank
        << ",\"procs\":" << size << ",\"threads\":" << threads << ",\"M\":" << M << ",\"N\":" << N
        << ",\"iterations\":" << it << ",\"tol\":" << tol
        << ",\"residual\":" << (std::isfinite(residual)?residual:-1)
        << ",\"ok\":" << (ok?"true":"false") << ",\"sum_w\":" << (std::isfinite(sumw)?sumw:0) << ",\"norm_w\":" << (std::isfinite(normw)?normw:0);
    for (int i=0;i<PHASE_COUNT;++i) out << ",\"t_" << phase_names[i] << "\":" << m.t[i];
    out << "}\n";
    std::cout << "RESULT " << version << " rank=" << rank << " grid=" << M << "x" << N
              << " iter=" << it << " residual=" << std::scientific << residual
              << " ok=" << ok << " file=" << path << std::endl;
}
