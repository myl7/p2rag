// The document store: plaintext packing, AES-128-GCM rows, and the corpus
// readers.

#include "store.h"

#include <openssl/evp.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prng.h"

namespace p2rag {

bool DocPack(const std::string &id, const std::string &text, uint32_t len, bool truncate,
    std::vector<uint8_t> *out, bool *truncated) {
    *truncated = false;
    size_t text_len = text.size();
    const size_t total = kDocHeaderBytes + id.size() + text_len;
    if (total > len) {
        if (!truncate) return false;
        if (kDocHeaderBytes + id.size() >= len) return false;
        text_len = len - kDocHeaderBytes - id.size();
        *truncated = true;
    }
    out->assign(len, 0);
    const uint32_t total32 = (uint32_t)(kDocHeaderBytes + id.size() + text_len);
    memcpy(out->data(), &total32, 4);
    const uint32_t id_len = (uint32_t)id.size();
    memcpy(out->data() + 4, &id_len, 4);
    if (!id.empty()) memcpy(out->data() + 8, id.data(), id.size());
    if (text_len > 0) memcpy(out->data() + 8 + id.size(), text.data(), text_len);
    return true;
}

bool DocUnpack(const uint8_t *pt, uint32_t len, std::string *id, std::string *text) {
    if (len < kDocHeaderBytes) return false;
    uint32_t total, id_len;
    memcpy(&total, pt, 4);
    memcpy(&id_len, pt + 4, 4);
    if (total > len || id_len > total - kDocHeaderBytes) return false;
    const size_t text_len = total - kDocHeaderBytes - id_len;
    id->assign((const char *)pt + 8, id_len);
    text->assign((const char *)pt + 8 + id_len, text_len);
    return true;
}

namespace {

// 96-bit nonce derived from the document index: little-endian j, then
// four zero bytes.
void NonceOf(uint64_t j, uint8_t nonce[12]) {
    memset(nonce, 0, 12);
    memcpy(nonce, &j, 8);
}

bool GcmOne(bool encrypt, const uint8_t key[16], uint64_t j, const uint8_t *in, uint32_t len,
    uint8_t *out) {
    uint8_t nonce[12];
    NonceOf(j, nonce);
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (ctx == nullptr) return false;
    bool ok = false;
    uint8_t *ct = encrypt ? out : nullptr;
    uint8_t *pt = encrypt ? nullptr : out;
    const uint8_t *tag = encrypt ? nullptr : in + len;
    do {
        if (EVP_CipherInit_ex(ctx, EVP_aes_128_gcm(), nullptr, nullptr, nullptr, encrypt ? 1 : 0) !=
            1)
            break;
        if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, NULL) != 1) break;
        if (EVP_CipherInit_ex(ctx, nullptr, nullptr, key, nonce, encrypt ? 1 : 0) != 1) break;
        int outl = 0;
        if (EVP_CipherUpdate(ctx, out, &outl, in, (int)len) != 1 || (uint32_t)outl != len) break;
        if (encrypt) {
            if (EVP_CipherFinal_ex(ctx, out + len, &outl) != 1 || outl != 0) break;
            if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, out + len) != 1) break;
        } else {
            if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, (void *)tag) != 1) break;
            if (EVP_CipherFinal_ex(ctx, out + len, &outl) != 1) break;
        }
        ok = true;
    } while (false);
    EVP_CIPHER_CTX_free(ctx);
    return ok;
}

}  // namespace

void GcmEncrypt(const uint8_t key[16], uint64_t j, const uint8_t *pt, uint32_t len, uint8_t *ct) {
    if (!GcmOne(true, key, j, pt, len, ct)) {
        fprintf(stderr, "gcm encrypt of document %llu failed\n", (unsigned long long)j);
        exit(1);
    }
}

bool GcmDecrypt(const uint8_t key[16], uint64_t j, const uint8_t *ct, uint32_t len, uint8_t *pt) {
    return GcmOne(false, key, j, ct, len, pt);
}

bool LoadFloatMatrix(const std::string &path, std::vector<float> *out, uint32_t *n, uint32_t *m) {
    FILE *f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    uint8_t magic[8];
    if (fread(magic, 1, 8, f) != 8) {
        fprintf(stderr, "%s: short read\n", path.c_str());
        fclose(f);
        return false;
    }
    if (memcmp(magic, "P2RF", 4) == 0) {
        // The 8 magic bytes already contain the first header word: N is
        // at offset 4; m follows on disk.
        uint32_t m32;
        if (fread(&m32, 4, 1, f) != 1) {
            fprintf(stderr, "%s: short raw header\n", path.c_str());
            fclose(f);
            return false;
        }
        memcpy(n, magic + 4, 4);
        *m = m32;
    } else if (memcmp(magic, "\x93NUMPY", 6) == 0) {
        const uint8_t ver_major = magic[6], ver_minor = magic[7];
        size_t hdr_len = 0;
        if (ver_major == 1) {
            uint8_t l2[2];
            if (fread(l2, 1, 2, f) != 2) {
                fprintf(stderr, "%s: short npy header length\n", path.c_str());
                fclose(f);
                return false;
            }
            hdr_len = (size_t)l2[0] | ((size_t)l2[1] << 8);
        } else {
            uint8_t l4[4];
            if (fread(l4, 1, 4, f) != 4) {
                fprintf(stderr, "%s: short npy header length\n", path.c_str());
                fclose(f);
                return false;
            }
            memcpy(&hdr_len, l4, 4);
        }
        (void)ver_minor;
        std::string hdr(hdr_len, '\0');
        if (hdr_len > 0 && fread(hdr.data(), 1, hdr_len, f) != hdr_len) {
            fprintf(stderr, "%s: short npy header\n", path.c_str());
            fclose(f);
            return false;
        }
        if (hdr.find("'<f4'") == std::string::npos && hdr.find("\"<f4\"") == std::string::npos) {
            fprintf(stderr, "%s: npy dtype must be '<f4'\n", path.c_str());
            fclose(f);
            return false;
        }
        if (hdr.find("'fortran_order': True") != std::string::npos) {
            fprintf(stderr, "%s: fortran-order npy not supported\n", path.c_str());
            fclose(f);
            return false;
        }
        const size_t sp = hdr.find("'shape'");
        if (sp == std::string::npos) {
            fprintf(stderr, "%s: npy header has no shape\n", path.c_str());
            fclose(f);
            return false;
        }
        long long nn = 0, mm = 0;
        if (sscanf(hdr.c_str() + sp, "'shape': (%lld, %lld)", &nn, &mm) < 2) {
            if (sscanf(hdr.c_str() + sp, "'shape':(%lld,%lld)", &nn, &mm) < 2) {
                fprintf(stderr, "%s: cannot parse npy shape\n", path.c_str());
                fclose(f);
                return false;
            }
        }
        if (nn <= 0 || mm <= 0) {
            fprintf(stderr, "%s: bad npy shape\n", path.c_str());
            fclose(f);
            return false;
        }
        *n = (uint32_t)nn;
        *m = (uint32_t)mm;
    } else {
        fprintf(stderr, "%s: not a P2RF raw or .npy file\n", path.c_str());
        fclose(f);
        return false;
    }
    out->resize((size_t)*n * *m);
    if (fread(out->data(), 4, out->size(), f) != out->size()) {
        fprintf(stderr, "%s: short data\n", path.c_str());
        fclose(f);
        return false;
    }
    fclose(f);
    return true;
}

namespace {

// Skips whitespace, returns the position of the next non-space character.
size_t SkipSpace(const std::string &s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) i++;
    return i;
}

// Parses a JSON string literal at s[*i] == '"'. Handles the standard
// two-character escapes and \uXXXX (encoded as UTF-8).
bool ParseJsonString(const std::string &s, size_t *i, std::string *out) {
    if (*i >= s.size() || s[*i] != '"') return false;
    (*i)++;
    out->clear();
    while (*i < s.size() && s[*i] != '"') {
        char c = s[*i];
        if (c != '\\') {
            *out += c;
            (*i)++;
            continue;
        }
        (*i)++;
        if (*i >= s.size()) return false;
        char e = s[*i];
        (*i)++;
        switch (e) {
            case '"': *out += '"'; break;
            case '\\': *out += '\\'; break;
            case '/': *out += '/'; break;
            case 'b': *out += '\b'; break;
            case 'f': *out += '\f'; break;
            case 'n': *out += '\n'; break;
            case 'r': *out += '\r'; break;
            case 't': *out += '\t'; break;
            case 'u': {
                if (*i + 4 > s.size()) return false;
                unsigned cp = 0;
                for (int k = 0; k < 4; k++) {
                    char h = s[*i + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                    else return false;
                }
                *i += 4;
                if (cp < 0x80) {
                    *out += (char)cp;
                } else if (cp < 0x800) {
                    *out += (char)(0xC0 | (cp >> 6));
                    *out += (char)(0x80 | (cp & 0x3F));
                } else {
                    *out += (char)(0xE0 | (cp >> 12));
                    *out += (char)(0x80 | ((cp >> 6) & 0x3F));
                    *out += (char)(0x80 | (cp & 0x3F));
                }
                break;
            }
            default: return false;
        }
    }
    if (*i >= s.size()) return false;
    (*i)++;  // closing quote
    return true;
}

// Reads the value of "key" as a string (for text) or a literal
// (number/string, for id).
bool ParseFieldValue(const std::string &s, const char *key, bool want_literal, std::string *out) {
    std::string pat = "\"" + std::string(key) + "\"";
    size_t i = SkipSpace(s, s.find(pat));
    if (i == std::string::npos) return false;
    i = SkipSpace(s, i + pat.size());
    if (i >= s.size() || s[i] != ':') return false;
    i = SkipSpace(s, i + 1);
    if (i >= s.size()) return false;
    if (s[i] == '"') return ParseJsonString(s, &i, out);
    if (!want_literal) return false;
    // A bare literal: copy up to the next ',' or '}'.
    size_t end = i;
    while (end < s.size() && s[end] != ',' && s[end] != '}') end++;
    while (end > i && (s[end - 1] == ' ' || s[end - 1] == '\r')) end--;
    if (end == i) return false;
    out->assign(s, i, end - i);
    return true;
}

}  // namespace

bool ParseJsonlDoc(const std::string &line, JsonlDoc *doc) {
    return ParseFieldValue(line, "id", true, &doc->id) &&
        ParseFieldValue(line, "text", false, &doc->text);
}

bool JsonFieldString(const std::string &line, const char *key, std::string *out) {
    return ParseFieldValue(line, key, false, out);
}

bool JsonFieldLiteral(const std::string &line, const char *key, std::string *out) {
    return ParseFieldValue(line, key, true, out);
}

std::string JsonEscape(const std::string &s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else out += c;
        }
    }
    return out;
}

void GenSyntheticText(const uint8_t seed[16], uint32_t len, std::string *out) {
    std::vector<uint8_t> raw(len);
    if (len > 0) PrfStream(seed).Bytes(0, len, raw.data());
    out->resize(len);
    for (uint32_t i = 0; i < len; i++) (*out)[i] = (char)('a' + raw[i] % 26);
}

}  // namespace p2rag
