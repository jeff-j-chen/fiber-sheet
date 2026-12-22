# Unpacking `p9b_bundle.tar.gz.enc`

This branch stores the sealed PHerc0009B unwrapping tools, agent guide (`README_P9B.md`), and 7 finalized Exact-PSD-SLIM `tifxyz` sheets (`p9b_k-03` .. `p9b_k+03`) inside `p9b_bundle.tar.gz.enc` (OpenSSL AES-256-CBC with PBKDF2, 600,000 iterations).

To unpack:

```bash
openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 \
  -in p9b/p9b_bundle.tar.gz.enc \
  | tar -xzf -
```

Enter the archive password when prompted (or pass `-pass env:P9B_PASS` after exporting `P9B_PASS`). This extracts `p9b_bundle/` containing `README_P9B.md`, `tools/`, and `sheets_pm3_perfect/`.
