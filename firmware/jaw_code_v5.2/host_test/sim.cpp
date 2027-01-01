// Host simulation of the jaw firmware's position loop. The firmware source is compiled as it is
// (v4 or v5: chosen by the include path, see run.sh) and runs against a simulated robot:
// six actuators (speed follows the PWM above a friction threshold, first-order response), six
// potentiometers read through a 10-bit ADC with noise, and a PC sending "set position" lines.
// The motor model is an ASSUMPTION (its numbers are swept), so the results show how the loops
// compare and how robust the new one is, not what the robot will do.
#include "Arduino.h"
#include "SD.h"
#include "Config.h"
#include <vector>
#include <random>
#include <chrono>
#include <unistd.h>
#include <fcntl.h>
SerialStub Serial; SDStub SD;

struct Params { double km = 0.24, us = 20, uc = 15, tau = 0.02, noise = 0.8, load = 0; int potMin = 48, potMax = 406; unsigned seed = 1; } P;
static double g_t = 0, g_tPlant = 0;            // ms
static double g_x[6], g_v[6]; static int g_pwm[6], g_a[6], g_b[6];
static std::map<int, int> g_mux; static std::mt19937 g_rng; static unsigned long g_calls = 0;
static uint64_t g_hash = 1469598103934665603ULL; static bool g_hashOn = false;
static void h(uint64_t v) { g_hash ^= v; g_hash *= 1099511628211ULL; }
static double u_of(int i) { if (g_a[i] == LOW && g_b[i] == HIGH) return g_pwm[i]; if (g_a[i] == HIGH && g_b[i] == LOW) return -g_pwm[i]; return 0; }
static void plant_to(double t) {
    const double h_ms = 0.25;
    while (g_tPlant + h_ms <= t) {
        for (int i = 0; i < 6; i++) {
            double u = u_of(i) - P.load, a = std::fabs(u), s = u >= 0 ? 1 : -1, vt = 0;
            bool rest = std::fabs(g_v[i]) < 0.05;
            if (a > (rest ? P.us : P.uc)) vt = s * P.km * (a - P.uc);
            g_v[i] += (vt - g_v[i]) * (h_ms / 1000.0) / P.tau;
            if (vt == 0 && std::fabs(g_v[i]) < 0.05) g_v[i] = 0;
            g_x[i] += g_v[i] * h_ms / 1000.0;
            if (g_x[i] < ACTUATOR_MIN_LENGTH) { g_x[i] = ACTUATOR_MIN_LENGTH; g_v[i] = 0; }
            if (g_x[i] > ACTUATOR_MAX_LENGTH) { g_x[i] = ACTUATOR_MAX_LENGTH; g_v[i] = 0; }
        }
        g_tPlant += h_ms;
    }
}
unsigned long sim_millis() { if (++g_calls > 1000) { g_calls = 0; g_t += 1.0; plant_to(g_t); } return (unsigned long)g_t; }
void sim_mux_channel(int s0, int ch) { g_mux[s0] = ch; }
int sim_analog_read(int pin) {
    if (pin != POT_MUX_SIG) return 20;                                 // load cells: constant, no force
    int i = g_mux[POT_MUX_S0]; plant_to(g_t);
    double raw = (g_x[i] - ACTUATOR_MIN_LENGTH) / (ACTUATOR_MAX_LENGTH - ACTUATOR_MIN_LENGTH) * (P.potMax - P.potMin) + P.potMin;
    raw += std::normal_distribution<double>(0, P.noise)(g_rng);
    return (int)constrain(std::lround(raw), 0L, 1023L);
}
static int idx(const int* pins, int pin) { for (int i = 0; i < 6; i++) if (pins[i] == pin) return i; return -1; }
void sim_analog_write(int pin, int v) { int i = idx(ACT_PWM_PINS, pin); if (i >= 0) { plant_to(g_t); g_pwm[i] = v; if (g_hashOn) { h((uint64_t)g_t); h(pin); h(v); } } }
void sim_digital_write(int pin, int v) { int i = idx(ACT_A_PINS, pin); if (i >= 0) { plant_to(g_t); g_a[i] = v; if (g_hashOn) { h(pin); h(v); } }
                                         i = idx(ACT_B_PINS, pin); if (i >= 0) { plant_to(g_t); g_b[i] = v; if (g_hashOn) { h(pin); h(v); } } }

#include "Kinematics.cpp"
#include "MotorDriver.cpp"
#include "Actuator.cpp"
#include "StewartPlatform.cpp"
#include "LoadCell3axis.cpp"
#include "ForceSensing.cpp"
#include "Trajectory.cpp"
#include "RobotController.cpp"
#include "main.ino"

static void tick() { g_calls = 0; loop(); g_t += 1.0; plant_to(g_t); }      // one firmware loop per ms
static void run_ms(double ms) { double e = g_t + ms; while (g_t < e) tick(); }
static void send(const std::string& s) { Serial.in.push_back(s); }
static Kinematics K;
static void ik(double x, double y, double z, float L[6]) { Pose p = {(float)x, (float)y, (float)z, 0, 0, 0}; K.inverse(p, L, true); }
static void boot() {
    g_rng.seed(P.seed); g_t = g_tPlant = 0; g_calls = 0; Serial.out.clear(); Serial.in.clear(); SD.files.clear();
    for (int i = 0; i < 6; i++) { g_x[i] = ACTUATOR_MIN_LENGTH + 20; g_v[i] = 0; g_pwm[i] = 0; g_a[i] = g_b[i] = LOW;
        SD.files[std::string(SD_ROOT) + "cal_act" + std::to_string(i) + ".txt"] = std::to_string(P.potMin) + "\n" + std::to_string(P.potMax) + "\n"; }
    SD.files[std::string(SD_ROOT) + "test_trajectory.csv"] = "x,y,z,roll,pitch,yaw\n0,0,0,0,0,0\n0,0,1,0,0,0\n0,0,0,0,0,0\n0,0,1,0,0,0\n";
    K.setRotationCenter(ROTATION_CENTER_X, ROTATION_CENTER_Y, ROTATION_CENTER_Z);
    setup(); robotController = robotController;   // (the global was built before main(); setup() started it)
}
struct Opt { int friction = 0, ff = 0, filter = 0, report = 0; double ffGain = -1, fric = -1; int dec = 2; };
static void apply(const Opt& o) {
    send("config:reset=1"); send("config:friction=" + std::to_string(o.friction)); send("config:ff=" + std::to_string(o.ff));
    send("config:filter=" + std::to_string(o.filter)); send("config:report=" + std::to_string(o.report));
    if (o.ffGain >= 0) send("config:ff_gain=" + std::to_string(o.ffGain)); if (o.fric >= 0) send("config:fric_pwm=" + std::to_string(o.fric));
    if (getenv("ERRON")) { send(std::string("config:err_on=") + getenv("ERRON")); send(std::string("config:err_off=") + getenv("ERROFF")); }
    if (getenv("FFG") && o.ff) send(std::string("config:ff_gain=") + getenv("FFG"));
}
static std::string pos_cmd(double x, double y, double z, int dec) { char b[80]; std::snprintf(b, sizeof b, "set position:%.*f,%.*f,%.*f", dec, x, dec, y, dec, z); return b; }
const double X0 = 0, Y0 = 14, Z0c = 386;                   // a pose used in the robot runs
static void to_start(const Opt& o) { send("stop"); send("admittance"); apply(o); send(pos_cmd(X0, Y0, Z0c, 2)); run_ms(6000); }

// chewing-like vertical cycle: 12.7 mm stroke, period T, with the asymmetry of two harmonics
static double zc(double t, double T) { double w = 2 * M_PI * t / T; return Z0c + 6.35 * (1 - std::cos(w)) + 1.2 * std::sin(2 * w); }
struct Track { double lag_ms, rms, rms_shift, peak; };
static Track tracking(const Opt& o, double T = 3.75, double dur = 12000, double cmd_dt = 25.5) {
    boot(); to_start(o);
    std::vector<std::array<double, 6>> X, D; double t0 = g_t, next = g_t;
    while (g_t - t0 < dur) {
        if (g_t >= next) { send(pos_cmd(X0 + 0.8 * std::sin(2 * M_PI * (g_t - t0) / 1000 / T), Y0, zc((g_t - t0) / 1000, T), o.dec)); next += cmd_dt; }
        tick();
        float L[6]; ik(X0 + 0.8 * std::sin(2 * M_PI * (g_t - t0) / 1000 / T), Y0, zc((g_t - t0) / 1000, T), L);
        std::array<double, 6> x, d; for (int i = 0; i < 6; i++) { x[i] = g_x[i]; d[i] = L[i]; } X.push_back(x); D.push_back(d);
    }
    int n = X.size(), skip = (int)(T * 1000); Track r{0, 0, 1e9, 0};
    for (int k = skip; k < n; k++) for (int i = 0; i < 6; i++) { double e = D[k][i] - X[k][i]; r.rms += e * e; r.peak = std::max(r.peak, std::fabs(e)); }
    r.rms = std::sqrt(r.rms / (6.0 * (n - skip)));
    for (int s = 0; s <= 450; s += 2) { double q = 0; for (int k = skip; k < n; k++) for (int i = 0; i < 6; i++) { double e = D[k - s][i] - X[k][i]; q += e * e; }
        q = std::sqrt(q / (6.0 * (n - skip))); if (q < r.rms_shift) { r.rms_shift = q; r.lag_ms = s; } }
    return r;
}
struct Stair { double mean_err, max_err, dead_mm, pp_rest; int reversals; int clicks; };
static Stair staircase(const Opt& o) {
    boot(); to_start(o);
    std::vector<double> zs; for (int i = 1; i <= 10; i++) zs.push_back(Z0c + 0.1 * i); for (int i = 1; i <= 25; i++) zs.push_back(Z0c + 1.0 - 0.1 * i);
    Stair r{0, 0, -1, 0, 0, 0}; int cnt = 0; double xTop[6] = {0}; double prev_u[6] = {0};
    for (size_t s = 0; s < zs.size(); s++) {
        send(pos_cmd(X0, Y0, zs[s], 2)); run_ms(700);
        float L[6]; ik(X0, Y0, zs[s], L); double lo[6], hi[6], last_u[6] = {0}; for (int i = 0; i < 6; i++) lo[i] = hi[i] = g_x[i];
        for (int k = 0; k < 300; k++) { tick(); for (int i = 0; i < 6; i++) { lo[i] = std::min(lo[i], g_x[i]); hi[i] = std::max(hi[i], g_x[i]);
            double u = u_of(i); if (u != 0 && last_u[i] != 0 && (u > 0) != (last_u[i] > 0)) r.reversals++; if (u != 0) last_u[i] = u;
            if (std::fabs(u - prev_u[i]) >= 15) r.clicks++; prev_u[i] = u; } }
        for (int i = 0; i < 6; i++) { double e = std::fabs(L[i] - g_x[i]); r.mean_err += e; r.max_err = std::max(r.max_err, e); cnt++; r.pp_rest = std::max(r.pp_rest, hi[i] - lo[i]); }
        if (s == 9) for (int i = 0; i < 6; i++) xTop[i] = g_x[i];
        if (s > 9 && r.dead_mm < 0) { double mv = 0; for (int i = 0; i < 6; i++) mv = std::max(mv, std::fabs(g_x[i] - xTop[i])); if (mv > 0.03) r.dead_mm = 0.1 * (s - 9); }
    }
    r.mean_err /= cnt; return r;
}
static double step_overshoot(const Opt& o, double step) {
    boot(); to_start(o); float L0[6], L1[6]; ik(X0, Y0, Z0c, L0); ik(X0, Y0, Z0c + step, L1);
    send(pos_cmd(X0, Y0, Z0c + step, 2)); double over = 0;
    for (int k = 0; k < 4000; k++) { tick(); for (int i = 0; i < 6; i++) { double sgn = L1[i] > L0[i] ? 1 : -1; over = std::max(over, sgn * (g_x[i] - L1[i])); } }
    return over;
}
static void report_check() {
    Opt o; o.friction = o.ff = o.filter = 1; o.report = 2; boot(); to_start(o); Serial.out.clear();
    double t0 = g_t, next = g_t, err = 0, emax = 0; int n = 0; size_t seen = 0;
    while (g_t - t0 < 8000) { if (g_t >= next) { send(pos_cmd(X0, Y0, zc((g_t - t0) / 1000, 3.75), 2)); next += 25.5; } tick();
        size_t p = Serial.out.find("Pos - L: ", seen);
        if (p != std::string::npos && Serial.out.find('\n', p) != std::string::npos) { double l[6]; const char* c = Serial.out.c_str() + p + 9;
            if (std::sscanf(c, "%lf, %lf, %lf, %lf, %lf, %lf", &l[0], &l[1], &l[2], &l[3], &l[4], &l[5]) == 6)
                for (int i = 0; i < 6; i++) { double e = std::fabs(l[i] - g_x[i]); err += e; emax = std::max(emax, e); n++; }
            seen = Serial.out.find('\n', p) + 1; } }
    size_t a = Serial.out.find("Pos - L: "); std::string line = Serial.out.substr(a, Serial.out.find('\n', a) - a);
    std::printf("report: %d values, reported minus true length: mean |error| %.3f mm, max %.3f mm (moving at up to ~11 mm/s)\n", n, err / n, emax);
    std::printf("report line (%zu bytes at 50 Hz = %.1f kB/s): %s\n", line.size() + 1, (line.size() + 1) * 50 / 1000.0, line.c_str());
}
int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "hash") {            // same script on v4 and on v5 with every option off: do the motors get the same commands?
        P.seed = 7; boot(); g_hashOn = true; send("stop"); send("admittance"); send(pos_cmd(X0, Y0, Z0c, 1)); run_ms(4000);
        double t0 = g_t, next = g_t; while (g_t - t0 < 15000) { if (g_t >= next) { send(pos_cmd(0.8 * std::sin((g_t - t0) / 600), Y0, zc((g_t - t0) / 1000, 3.75), 1)); next += 25.5; } tick(); }
        send(pos_cmd(X0, Y0, Z0c + 5, 1)); run_ms(2000); send("hello_baseline_test"); send("set position:abc"); send("stop"); run_ms(500);
        std::string text; size_t a = 0; while (a < Serial.out.size()) { size_t e = Serial.out.find('\n', a); std::string l = Serial.out.substr(a, e - a); if (l.rfind("Config:", 0) != 0) text += l + "\n"; a = e + 1; }
        for (char c : text) h((unsigned char)c);
        std::printf("%016llx motor writes + serial text (%zu bytes of text)\n", (unsigned long long)g_hash, text.size()); return 0;
    }
    if (mode == "config") {          // the option commands and their replies
        boot(); Serial.out.clear();
        for (const char* c : {"config?", "config:friction=1", "config:ff=1", "config:ff_gain=4.5", "config:ff_gain=99", "config:report=2", "config:err_off=0.5",
                              "config:bogus=1", "config:friction=yes", "config", "config:reset=1", "hello_baseline_test"}) { send(c); run_ms(3); }
        size_t a = 0; while (a < Serial.out.size()) { size_t e = Serial.out.find('\n', a); std::string l = Serial.out.substr(a, e - a); if (l.find("Force") == std::string::npos) std::printf("   %s\n", l.c_str()); a = e + 1; }
        return 0;
    }
    if (mode == "serve") {           // a stand-in Teensy in real time: commands on stdin, serial output on stdout (fake_teensy.py)
        if (argc > 6) { P.km = atof(argv[2]); P.us = atof(argv[3]); P.uc = atof(argv[4]); P.noise = atof(argv[5]); P.load = atof(argv[6]); }
        boot(); fcntl(0, F_SETFL, fcntl(0, F_GETFL) | O_NONBLOCK); std::string buf; char c[4096];
        auto w0 = std::chrono::steady_clock::now(); double s0 = g_t;
        while (true) {
            ssize_t n = read(0, c, sizeof c); if (n == 0) break;
            if (n > 0) { buf.append(c, n); size_t e; while ((e = buf.find('\n')) != std::string::npos) { send(buf.substr(0, e)); buf.erase(0, e + 1); } }
            tick();
            if (!Serial.out.empty()) { fwrite(Serial.out.data(), 1, Serial.out.size(), stdout); fflush(stdout); Serial.out.clear(); }
            while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() < g_t - s0) usleep(200);
        }
        return 0;
    }
    if (mode == "kick") {            // a 0.9 mm step down of the command inside a rising stream (start of the probe, run 180746)
        Opt o; o.ff = o.filter = 1; o.ffGain = 8; P.km = 0.118; boot(); to_start(o); double t0 = g_t, next = g_t, z = Z0c, worst = 0, umin = 0; bool stepped = false;
        while (g_t - t0 < 3000) { double s = (g_t - t0) / 1000;
            if (g_t >= next) { z = s < 1.0 ? Z0c + 18 * s * 0.3 : (stepped ? z + 0.02 : z - 0.9); if (s >= 1.0) stepped = true; send(pos_cmd(X0, Y0, z, 1)); next += 25.5; }
            tick(); float L[6]; ik(X0, Y0, z, L);
            if (s > 1.0) for (int i = 0; i < 6; i++) { worst = std::max(worst, L[i] - g_x[i]); umin = std::min(umin, u_of(i)); } }
        std::printf("step inside a stream: largest undershoot below the new target %.2f mm, most negative PWM %.0f\n", worst, umin); return 0;
    }
    if (mode == "report") { report_check(); return 0; }
    if (mode == "sweep") {           // how much do the results depend on the assumed motor? all off against all three (default settings)
        std::printf("   mm/s per PWM | friction start/moving | ADC noise | load PWM || v4: lag ms, mean error, dead travel || v5 all three: lag ms, track rms, mean error, dead travel, PWM reversals at rest, overshoot 5 mm\n");
        int bad = 0, n = 0;
        for (double km : {0.12, 0.24, 0.36}) for (auto fr : {std::pair<double, double>{10, 6}, {20, 15}, {35, 28}}) for (double nz : {0.3, 0.8, 1.5}) for (double ld : {0.0, 12.0}) {
            P.km = km; P.us = fr.first; P.uc = fr.second; P.noise = nz; P.load = ld;
            Opt a, b; b.friction = b.ff = b.filter = 1;
            Track ta = tracking(a, 3.75, 9000); Stair sa = staircase(a); Track tb = tracking(b, 3.75, 9000); Stair sb = staircase(b); double ov = step_overshoot(b, 5.0);
            bool worse = sb.reversals > 20 || ov > 0.5 || tb.rms > ta.rms || sb.mean_err > sa.mean_err; bad += worse; n++;
            std::printf("   %12.2f | %10.0f / %-8.0f | %9.1f | %8.0f || %6.0f %8.2f %8.1f || %6.0f %8.2f %8.2f %8.1f %6d %8.2f %s\n", km, fr.first, fr.second, nz, ld,
                        ta.lag_ms, sa.mean_err, sa.dead_mm, tb.lag_ms, tb.rms, sb.mean_err, sb.dead_mm, sb.reversals, ov, worse ? "  <-- check" : "");
        }
        std::printf("   %d of %d motor models flagged (more than 20 PWM reversals at rest, overshoot above 0.5 mm, or worse than v4)\n", bad, n); return 0;
    }
    // mode "compare" [km us uc noise load]: the options one by one on one motor model
    if (argc > 6) { P.km = atof(argv[2]); P.us = atof(argv[3]); P.uc = atof(argv[4]); P.noise = atof(argv[5]); P.load = atof(argv[6]); }
    struct Case { const char* name; Opt o; }; std::vector<Case> cases;
    { Opt o; cases.push_back({"all off (= v4)        ", o}); }
    { Opt o; o.friction = 1; cases.push_back({"friction              ", o}); }
    { Opt o; o.friction = 1; o.filter = 1; cases.push_back({"friction + fast filter", o}); }
    { Opt o; o.ff = 1; cases.push_back({"feed-forward          ", o}); }
    { Opt o; o.friction = o.ff = o.filter = 1; cases.push_back({"all three             ", o}); }
    { Opt o; o.friction = o.ff = o.filter = 1; o.ffGain = 1.0 / P.km; cases.push_back({"all three, ff matched ", o}); }
    if (getenv("DEC")) for (auto& c : cases) c.o.dec = atoi(getenv("DEC"));     // decimals of the PC's "set position" lines (default 2)
    std::printf("motor model: %.2f mm/s per PWM, friction %.0f (start) / %.0f (moving) PWM, ADC noise %.1f steps, load %.0f PWM\n", P.km, P.us, P.uc, P.noise, P.load);
    std::printf("   %-22s | lag ms | track rms / peak mm | stairs: mean / max error mm | dead travel mm | rest p-p mm | PWM reversals at rest | overshoot 5 mm step\n", "options");
    for (auto& c : cases) { Track t = tracking(c.o); Stair s = staircase(c.o); double ov = step_overshoot(c.o, 5.0);
        std::printf("   %s | %6.0f | %9.2f / %5.2f   | %11.2f / %5.2f          | %14.1f | %11.2f | %21d | %10.2f | power steps >= 15 PWM at rest: %d\n", c.name, t.lag_ms, t.rms, t.peak, s.mean_err, s.max_err, s.dead_mm, s.pp_rest, s.reversals, ov, s.clicks); }
    return 0;
}
