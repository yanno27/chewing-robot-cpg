#pragma once
#include "Arduino.h"
#define FILE_READ 0
#define FILE_WRITE 1
struct File {
    bool ok = false; std::string data, nm; size_t pos = 0; std::string* sink = nullptr;
    operator bool() const { return ok; }
    int available() { return ok && pos < data.size(); }
    String readStringUntil(char c) { size_t e = data.find(c, pos); std::string v = data.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
                                     pos = e == std::string::npos ? data.size() : e + 1; return String(v); }
    void println(int v) { if (sink) *sink += std::to_string(v) + "\n"; }
    void close() {} bool isDirectory() { return false; } File openNextFile() { return File(); } const char* name() { return nm.c_str(); }
};
struct SDStub {
    std::map<std::string, std::string> files;
    bool begin(int) { return true; }
    bool exists(const char* p) { return files.count(p) > 0; }
    bool remove(const char* p) { return files.erase(p) > 0; }
    File open(const char* p, int mode = FILE_READ) { File f; if (mode == FILE_WRITE) { f.ok = true; f.sink = &files[p]; return f; }
        auto it = files.find(p); if (it == files.end()) return f; f.ok = true; f.data = it->second; f.nm = p; return f; }
};
extern SDStub SD;
