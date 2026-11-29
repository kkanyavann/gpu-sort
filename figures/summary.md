# Benchmark summary

files: results/bench_20261130_0013.csv

## Correctness

All 4248 runs correct (matches std::sort).

## Crossover points (uniform)

| gpu         | vs_cpu    | timing   |   crossover_n |   log2_n | note                    |
|:------------|:----------|:---------|--------------:|---------:|:------------------------|
| thrust      | std_sort  | kernel   |          4096 |       12 | previous tested n=2048  |
| thrust      | std_sort  | e2e      |          4096 |       12 | previous tested n=2048  |
| radix_naive | std_sort  | kernel   |          8192 |       13 | previous tested n=4096  |
| radix_naive | std_sort  | e2e      |         16384 |       14 | previous tested n=8192  |
| radix_naive | cpu_radix | kernel   |         65536 |       16 | previous tested n=32768 |
| radix_naive | cpu_radix | e2e      |         65536 |       16 | previous tested n=32768 |
| radix_opt   | std_sort  | kernel   |          8192 |       13 | previous tested n=4096  |
| radix_opt   | std_sort  | e2e      |          8192 |       13 | previous tested n=4096  |
| radix_opt   | cpu_radix | kernel   |         16384 |       14 | previous tested n=8192  |
| radix_opt   | cpu_radix | e2e      |         32768 |       15 | previous tested n=16384 |
| merge_naive | std_sort  | kernel   |          4096 |       12 | previous tested n=2048  |
| merge_naive | std_sort  | e2e      |          8192 |       13 | previous tested n=4096  |
| merge_naive | cpu_merge | kernel   |          4096 |       12 | previous tested n=2048  |
| merge_naive | cpu_merge | e2e      |          8192 |       13 | previous tested n=4096  |
| merge_opt   | std_sort  | kernel   |          4096 |       12 | previous tested n=2048  |
| merge_opt   | std_sort  | e2e      |          8192 |       13 | previous tested n=4096  |
| merge_opt   | cpu_merge | kernel   |          4096 |       12 | previous tested n=2048  |
| merge_opt   | cpu_merge | e2e      |          4096 |       12 | previous tested n=2048  |

## Speedup vs std::sort

| impl        | n    |   kernel_ms |   e2e_ms |   speedup_kernel_vs_std |   speedup_e2e_vs_std |   transfer_pct_of_e2e |
|:------------|:-----|------------:|---------:|------------------------:|---------------------:|----------------------:|
| thrust      | 2^10 |      0.0312 |   0.0883 |                   0.445 |               0.157  |                  64.6 |
| thrust      | 2^15 |      0.114  |   0.131  |                  11.4   |               9.89   |                  13   |
| thrust      | 2^20 |      0.16   |   0.869  |                 350     |              64.5    |                  81.6 |
| thrust      | 2^24 |      2.7    |  13.4    |                 389     |              78.5    |                  79.8 |
| thrust      | 2^27 |     21.2    | 105      |                 443     |              89.5    |                  79.8 |
| radix_naive | 2^10 |      0.323  |   0.396  |                   0.043 |               0.0351 |                  18.4 |
| radix_naive | 2^15 |      0.343  |   0.425  |                   3.78  |               3.05   |                  19.3 |
| radix_naive | 2^20 |      0.673  |   1.4    |                  83.2   |              39.9    |                  52   |
| radix_naive | 2^24 |     12.9    |  23.8    |                  81.1   |              44.1    |                  45.6 |
| radix_naive | 2^27 |    131      | 215      |                  72     |              43.8    |                  39.2 |
| radix_opt   | 2^10 |      0.117  |   0.204  |                   0.119 |               0.0682 |                  42.8 |
| radix_opt   | 2^15 |      0.153  |   0.212  |                   8.51  |               6.11   |                  28.1 |
| radix_opt   | 2^20 |      0.408  |   1.14   |                 137     |              49.2    |                  64.2 |
| radix_opt   | 2^24 |      6.53   |  17.3    |                 161     |              60.8    |                  62.2 |
| radix_opt   | 2^27 |     51.5    | 135      |                 182     |              69.5    |                  61.9 |
| merge_naive | 2^10 |      0.0993 |   0.188  |                   0.14  |               0.074  |                  47.1 |
| merge_naive | 2^15 |      0.116  |   0.19   |                  11.2   |               6.85   |                  38.7 |
| merge_naive | 2^20 |      1.06   |   1.81   |                  52.7   |              30.9    |                  41.4 |
| merge_naive | 2^24 |     26.9    |  37.7    |                  39     |              27.8    |                  28.7 |
| merge_naive | 2^27 |    275      | 359      |                  34.2   |              26.2    |                  23.4 |
| merge_opt   | 2^10 |      0.0358 |   0.117  |                   0.388 |               0.119  |                  69.4 |
| merge_opt   | 2^15 |      0.0727 |   0.14   |                  17.9   |               9.29   |                  48   |
| merge_opt   | 2^20 |      0.399  |   1.17   |                 140     |              47.9    |                  65.9 |
| merge_opt   | 2^24 |     10.7    |  21.7    |                  98.3   |              48.4    |                  50.7 |
| merge_opt   | 2^27 |    111      | 195      |                  84.6   |              48.1    |                  43.1 |

- **radix opt vs naive** (kernel) at n=2^27: 2.53×

- **merge opt vs naive** (kernel) at n=2^27: 2.48×
