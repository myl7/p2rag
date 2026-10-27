// The document store: per-document AES-128-GCM ciphertexts under the
// document key K_j, and the readers the data owner and the tests share.
//
// Plaintext of document j (public length L bytes):
//   [u32 total][u32 id_len][id bytes][text bytes][zero padding]
// where total = 8 + id_len + text_len and total <= L. The ciphertext is
// AES-128-GCM under K_j with the 96-bit nonce derived from j; its length
// is L + 16 (the GCM tag). Re-encrypting a document after an update must
// draw a fresh K_j: the nonce is public and fixed per index, so reusing a
// key across two plaintexts would leak their XOR prefix.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace p2rag {

// Plaintext length of a document entry.
constexpr size_t kDocHeaderBytes = 8;
// One stored ciphertext row.
inline size_t StoreRowBytes(uint32_t doc_len) {
    return (size_t)doc_len + 16;
}

// Packs id and text into the L-byte plaintext. Returns false when
// 8 + id.size() + text.size() > len. With truncate, the text is cut to
// fit and *truncated is set.
bool DocPack(const std::string &id, const std::string &text, uint32_t len, bool truncate,
    std::vector<uint8_t> *out, bool *truncated);

// Unpacks a plaintext; returns false on a malformed header or truncated
// fields.
bool DocUnpack(const uint8_t *pt, uint32_t len, std::string *id, std::string *text);

// Encrypts/decrypts one row. key: 16 bytes (K_j). The nonce is derived
// from j. ct must hold L + 16 bytes; pt holds L bytes. Decrypt returns
// false on a tag mismatch.
void GcmEncrypt(const uint8_t key[16], uint64_t j, const uint8_t *pt, uint32_t len, uint8_t *ct);
bool GcmDecrypt(const uint8_t key[16], uint64_t j, const uint8_t *ct, uint32_t len, uint8_t *pt);

// Reads a float32 matrix, row-major N x m. Two formats are recognized:
// .npy (version 1-3, '<f4', no fortran order) and a raw layout with the
// 12-byte header 'P2RF' || N (u32 LE) || m (u32 LE). Returns false with a
// message on stderr.
bool LoadFloatMatrix(const std::string &path, std::vector<float> *out, uint32_t *n, uint32_t *m);

// One document line of the owner's JSONL input: {"id": ..., "text": ...}.
// id may be a JSON string or number (kept as its literal bytes); text must
// be a string. Returns false on a malformed line.
struct JsonlDoc {
    std::string id;
    std::string text;
};
bool ParseJsonlDoc(const std::string &line, JsonlDoc *doc);

// Escapes s into a JSON string literal (without the surrounding quotes).
std::string JsonEscape(const std::string &s);

// Reads one field of a flat JSON object line: the value as a decoded
// string (JsonFieldString, value must be a string) or as the raw literal
// bytes (JsonFieldLiteral, number or string). False when the field is
// missing or malformed.
bool JsonFieldString(const std::string &line, const char *key, std::string *out);
bool JsonFieldLiteral(const std::string &line, const char *key, std::string *out);

// Deterministic random text of exactly len printable bytes (synthetic
// corpora for the performance runs).
void GenSyntheticText(const uint8_t seed[16], uint32_t len, std::string *out);

}  // namespace p2rag
