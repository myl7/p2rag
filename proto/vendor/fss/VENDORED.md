# Vendored fss

Upstream: myl7/fss, tag v1.3.0, commit 5c5605fa864504cca2babd8c3db0a39f6c3cc648.
License: Apache-2.0 (`LICENSE.txt`, copied unchanged).
Only `include/` is vendored.

## Local changes

`include/fss/dcf.cuh`:

- `Dcf::PackKey()` writes a key in a compact layout, and `Dcf::EvalCompact()` evaluates it directly.
  The standard key stores 32 B per level: a 16 B seed correction word and a 16 B v correction word.
  The compact layout stores the v correction word in the group's width (4 B for `Uint<uint32_t>`), keeps the tr bits in a separate bit array, and omits the last level's seed correction word, which is always zero.
  For a 54-bit input domain and `Uint<uint32_t>`, a key shrinks from 1776 B to 1107 B.
- `Dcf::Eval()` now runs through `EvalWith()`, which is templated on how correction words are read, so both layouts share one evaluation loop.
- `detail::DcfValBytes` gives the stored v width per group.

All other files are unchanged from v1.3.0.
