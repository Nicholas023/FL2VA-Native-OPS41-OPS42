// Shared safetensors header reader extracted from the already-verified h3_probe.cu.
// Provides TensorInfo/TensorRecord, strict JsonParser, and readU64LE for h3_stream_w4.cu.
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct TensorRecord {
    std::string component;
    std::string name;
    std::string dtype;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
    fs::path file;
    uint64_t payloadOffset = 0;
};

struct JsonParser {
    const std::string& s;
    size_t p = 0;
    explicit JsonParser(const std::string& text) : s(text) {}

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("JSON parse error at byte " + std::to_string(p) + ": " + what);
    }
    void ws() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
    }
    char peek() {
        ws();
        if (p >= s.size()) fail("unexpected end");
        return s[p];
    }
    void expect(char c) {
        if (peek() != c) fail(std::string("expected '") + c + "'");
        ++p;
    }
    static void appendUtf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    uint32_t hex4() {
        if (p + 4 > s.size()) fail("short unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[p++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad unicode escape");
        }
        return v;
    }
    std::string parseString() {
        expect('"');
        std::string out;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (p >= s.size()) fail("short escape");
            char e = s[p++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p + 2 > s.size() || s[p] != '\\' || s[p + 1] != 'u') fail("unpaired surrogate");
                        p += 2;
                        uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    uint64_t parseUInt() {
        ws();
        if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) fail("expected unsigned integer");
        uint64_t v = 0;
        while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
            uint64_t d = static_cast<uint64_t>(s[p++] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) fail("integer overflow");
            v = v * 10 + d;
        }
        return v;
    }
    void skipValue(int depth = 0) {
        if (depth > 64) fail("nesting too deep");
        char c = peek();
        if (c == '"') { (void)parseString(); return; }
        if (c == '{') {
            ++p;
            if (peek() == '}') { ++p; return; }
            for (;;) {
                (void)parseString();
                expect(':');
                skipValue(depth + 1);
                if (peek() == ',') { ++p; continue; }
                expect('}');
                return;
            }
        }
        if (c == '[') {
            ++p;
            if (peek() == ']') { ++p; return; }
            for (;;) {
                skipValue(depth + 1);
                if (peek() == ',') { ++p; continue; }
                expect(']');
                return;
            }
        }
        // primitive: number / true / false / null
        while (p < s.size()) {
            char d = s[p];
            if (d == ',' || d == '}' || d == ']' || d == ' ' || d == '\n' || d == '\r' || d == '\t') break;
            ++p;
        }
        if (p == 0) fail("empty value");
    }
    void parseShape(std::vector<uint64_t>& shape) {
        expect('[');
        shape.clear();
        if (peek() == ']') { ++p; return; }
        for (;;) {
            shape.push_back(parseUInt());
            if (peek() == ',') { ++p; continue; }
            expect(']');
            return;
        }
    }
    void parseOffsets(uint64_t& begin, uint64_t& end) {
        expect('[');
        begin = parseUInt();
        expect(',');
        end = parseUInt();
        expect(']');
    }
    void parseTensor(TensorInfo& t) {
        expect('{');
        bool haveDtype = false, haveShape = false, haveOffsets = false;
        if (peek() == '}') fail("empty tensor entry");
        for (;;) {
            std::string key = parseString();
            expect(':');
            if (key == "dtype") {
                if (haveDtype) fail("duplicate tensor field: dtype");
                t.dtype = parseString(); haveDtype = true;
            } else if (key == "shape") {
                if (haveShape) fail("duplicate tensor field: shape");
                parseShape(t.shape); haveShape = true;
            } else if (key == "data_offsets") {
                if (haveOffsets) fail("duplicate tensor field: data_offsets");
                parseOffsets(t.begin, t.end); haveOffsets = true;
            } else {
                fail("unexpected tensor field: " + key);
            }
            if (peek() == ',') { ++p; continue; }
            expect('}');
            break;
        }
        if (!haveDtype || !haveShape || !haveOffsets) fail("tensor entry missing required field");
    }
    void parseHeader(std::vector<TensorInfo>& out) {
        expect('{');
        if (peek() == '}') fail("empty header");
        std::set<std::string> seen;
        for (;;) {
            std::string key = parseString();
            expect(':');
            // JSON names in a safetensors header must be unique. This also prevents two
            // same-named tensors from hiding behind disjoint, individually in-range intervals.
            if (!seen.insert(key).second) fail("duplicate header member/tensor name: " + key);
            if (key == "__metadata__") {
                skipValue();
            } else {
                TensorInfo t;
                t.name = key;
                parseTensor(t);
                out.push_back(std::move(t));
            }
            if (peek() == ',') { ++p; continue; }
            expect('}');
            break;
        }
        ws();
        if (p != s.size()) fail("trailing bytes after JSON object");
    }
};

static uint64_t readU64LE(std::ifstream& in) {
    unsigned char b[8];
    in.read(reinterpret_cast<char*>(b), 8);
    if (in.gcount() != 8) throw std::runtime_error("cannot read 8-byte header length");
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
    return v;
}
