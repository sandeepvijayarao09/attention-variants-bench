| variant | impl | compile | T | fwd+bwd ms (median) | activation MiB | KV cache KiB (fp16, 1 seq) |
|---|---|---|---:|---:|---:|---:|
| mha | naive | no | 256 | 43.9 | 278 | 1024 |
| mha | sdpa | no | 256 | 40.3 | 278 | 1024 |
| gqa | naive | no | 256 | 43.7 | 278 | 256 |
| gqa | sdpa | no | 256 | 42.8 | 278 | 256 |
| swa | naive | no | 256 | 41.1 | 278 | 256 |
| swa | sdpa | no | 256 | 47.5 | 278 | 256 |
| swa | chunked | no | 256 | 39.0 | 262 | 256 |
| mha | sdpa | yes | 256 | 38.0 | 196 | 1024 |
| swa | chunked | yes | 256 | 37.5 | 180 | 256 |
| mha | naive | no | 512 | 99.6 | 685 | 2048 |
| mha | sdpa | no | 512 | 91.5 | 684 | 2048 |
| gqa | naive | no | 512 | 99.2 | 685 | 512 |
| gqa | sdpa | no | 512 | 93.5 | 684 | 512 |
| swa | naive | no | 512 | 93.6 | 685 | 256 |
| swa | sdpa | no | 512 | 89.9 | 684 | 256 |
| swa | chunked | no | 512 | 85.5 | 524 | 256 |
| mha | sdpa | yes | 512 | 71.7 | 520 | 2048 |
| swa | chunked | yes | 512 | failed: InductorError: NotImplementedError: _print_PythonMod not imp | | |
| mha | naive | no | 1024 | 236.5 | 1885 | 4096 |
| mha | sdpa | no | 1024 | 214.3 | 1880 | 4096 |
| gqa | naive | no | 1024 | 219.5 | 1884 | 1024 |
| gqa | sdpa | no | 1024 | 186.8 | 1880 | 1024 |
| swa | naive | no | 1024 | 225.9 | 1884 | 256 |
| swa | sdpa | no | 1024 | 187.0 | 1880 | 256 |
| swa | chunked | no | 1024 | 113.8 | 1048 | 256 |
| mha | sdpa | yes | 1024 | 178.6 | 1553 | 4096 |
| swa | chunked | yes | 1024 | failed: InductorError: NotImplementedError: _print_PythonMod not imp | | |
| mha | naive | no | 2048 | 716.6 | 5825 | 8192 |
| mha | sdpa | no | 2048 | 647.9 | 5809 | 8192 |
| gqa | naive | no | 2048 | 676.8 | 5825 | 2048 |
| gqa | sdpa | no | 2048 | 669.3 | 5809 | 2048 |
| swa | naive | no | 2048 | 664.9 | 5825 | 256 |
| swa | sdpa | no | 2048 | 648.1 | 5809 | 256 |
| swa | chunked | no | 2048 | 234.2 | 2100 | 256 |
| mha | sdpa | yes | 2048 | 465.3 | 5154 | 8192 |
| swa | chunked | yes | 2048 | failed: InductorError: NotImplementedError: _print_PythonMod not imp | | |
