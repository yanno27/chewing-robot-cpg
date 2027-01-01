// Host stand-in for the Arduino / Teensy API: just enough to compile the firmware on a PC and
// run it against a simulated robot (../sim.cpp). NOT used on the Teensy.
#pragma once
#include <string>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <algorithm>
#include <deque>
#include <map>
using std::min; using std::max; using std::abs;
#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define DEG_TO_RAD 0.017453292519943295f
#define RAD_TO_DEG 57.29577951308232f
#define BUILTIN_SDCARD 254
#define constrain(amt, low, high) ((amt) < (low) ? (low) : ((amt) > (high) ? (high) : (amt)))
template <class T> T map(T x, long a, long b, long c, long d) { return (x - a) * (d - c) / (b - a) + c; }
inline bool isDigit(char c) { return std::isdigit((unsigned char)c); }

// hooks implemented by the simulator
unsigned long sim_millis(); int sim_analog_read(int pin); void sim_analog_write(int pin, int v);
void sim_digital_write(int pin, int v);
inline unsigned long millis() { return sim_millis(); }
inline void delay(unsigned long ms) { unsigned long t = sim_millis(); while (sim_millis() - t < ms) {} }
inline void pinMode(int, int) {}
inline void digitalWrite(int pin, int v) { sim_digital_write(pin, v); }
inline int analogRead(int pin) { return sim_analog_read(pin); }
inline void analogWrite(int pin, int v) { sim_analog_write(pin, v); }
inline void analogWriteFrequency(int, int) {}

class String {
public:
    std::string s;
    String() {} String(const char* c) : s(c ? c : "") {} String(const std::string& x) : s(x) {}
    String(int v) : s(std::to_string(v)) {} String(unsigned long v) : s(std::to_string(v)) {}
    void trim() { size_t a = s.find_first_not_of(" \t\r\n"); if (a == std::string::npos) { s.clear(); return; }
                  size_t b = s.find_last_not_of(" \t\r\n"); s = s.substr(a, b - a + 1); }
    void toLowerCase() { for (auto& c : s) c = std::tolower((unsigned char)c); }
    bool equalsIgnoreCase(const String& o) const { if (s.size() != o.s.size()) return false;
        for (size_t i = 0; i < s.size(); i++) if (std::tolower((unsigned char)s[i]) != std::tolower((unsigned char)o.s[i])) return false; return true; }
    bool startsWith(const String& o) const { return s.compare(0, o.s.size(), o.s) == 0; }
    bool endsWith(const String& o) const { return s.size() >= o.s.size() && s.compare(s.size() - o.s.size(), o.s.size(), o.s) == 0; }
    String substring(int a) const { return a >= (int)s.size() ? String() : String(s.substr(a)); }
    String substring(int a, int b) const { if (a < 0) a = 0; if (b > (int)s.size()) b = s.size(); return a >= b ? String() : String(s.substr(a, b - a)); }
    const char* c_str() const { return s.c_str(); }
    long toInt() const { return std::atol(s.c_str()); }
    float toFloat() const { return (float)std::atof(s.c_str()); }
    int indexOf(char c, int from = 0) const { size_t p = s.find(c, from); return p == std::string::npos ? -1 : (int)p; }
    unsigned length() const { return s.size(); }
    char operator[](int i) const { return s[i]; }
    String operator+(const String& o) const { return String(s + o.s); }
    String& operator+=(const String& o) { s += o.s; return *this; }
    bool operator==(const String& o) const { return s == o.s; }
    bool operator!=(const String& o) const { return s != o.s; }
};

inline String operator+(const char* a, const String& b) { return String(std::string(a) + b.s); }

struct SerialStub {
    std::string out; std::deque<std::string> in;
    void begin(long) {}
    int available() { return in.empty() ? 0 : 1; }
    String readStringUntil(char) { std::string v = in.front(); in.pop_front(); return String(v); }
    void print(const char* v) { out += v; } void print(const String& v) { out += v.s; } void print(char v) { out += v; }
    void print(int v) { out += std::to_string(v); } void print(unsigned int v) { out += std::to_string(v); }
    void print(long v) { out += std::to_string(v); } void print(unsigned long v) { out += std::to_string(v); }
    void print(double v, int digits = 2) { char b[40]; std::snprintf(b, sizeof b, "%.*f", digits, v); out += b; }
    template <class T> void println(T v) { print(v); out += "\n"; }
    void println(double v, int digits) { print(v, digits); out += "\n"; }
    void println() { out += "\n"; }
};
extern SerialStub Serial;
