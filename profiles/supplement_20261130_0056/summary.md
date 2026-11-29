# Supplementary profiles, ncu --set full, n = 2^24

| target | launches | time_us | DRAM MB | DRAM GB/s | occupancy % | ld sect/req | st sect/req | global atomics | bank conflicts |
|---|---|---|---|---|---|---|---|---|---|
| radix_naive_uniform | 40 | 15,665 | 1,661 | 106 | 83.1 | 5.78 | 15.56 | 4,194,304 | 371,768 |
| radix_opt_uniform | 20 | 7,007 | 812 | 116 | 58.1 | 5.32 | 10.86 | 0 | 39,979,629 |
| radix_naive_dup | 40 | 40,782 | 1,579 | 39 | 81.8 | 3.89 | 5.84 | 4,194,304 | 153,306 |
| radix_opt_dup | 20 | 5,632 | 810 | 144 | 60.2 | 5.24 | 10.69 | 0 | 6,019,032 |
| merge_naive_uniform | 24 | 28,652 | 3,602 | 126 | 93.0 | 2.25 | 8.14 | 0 | 0 |
| merge_opt_step1_uniform | 14 | 23,776 | 2,416 | 102 | 93.7 | 2.25 | 8.16 | 0 | 12,778,731 |
| merge_opt_uniform | 27 | 10,163 | 1,670 | 164 | 76.6 | 6.03 | 4.00 | 0 | 129,370,042 |

## Time per kernel and top stall reasons (warps stalled per issued instruction)

### radix_naive_uniform
-  0 histogram_naive: 1218 us; drain 92.2; long_scoreboard 78.8; short_scoreboard 33.4
-  1 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.0; short_scoreboard 2.8
-  2 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
-  3 add_tile_offsets: 19 us; long_scoreboard 117.3; imc_miss 3.1; wait 1.3
-  4 scatter_naive: 701 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3
-  5 histogram_naive: 1215 us; drain 92.8; long_scoreboard 78.7; short_scoreboard 33.4
-  6 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.1; short_scoreboard 2.8
-  7 scan_tiles: 2 us; imc_miss 10.0; long_scoreboard 6.0; barrier 2.7
-  8 add_tile_offsets: 19 us; long_scoreboard 118.2; imc_miss 2.6; wait 1.3
-  9 scatter_naive: 702 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3
- 10 histogram_naive: 1220 us; drain 91.9; long_scoreboard 78.5; short_scoreboard 33.4
- 11 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.0; short_scoreboard 2.8
- 12 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 7.5; barrier 2.7
- 13 add_tile_offsets: 19 us; long_scoreboard 117.7; imc_miss 2.5; wait 1.3
- 14 scatter_naive: 700 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3
- 15 histogram_naive: 1216 us; drain 93.2; long_scoreboard 78.6; short_scoreboard 33.6
- 16 scan_tiles: 19 us; long_scoreboard 36.8; barrier 3.9; short_scoreboard 2.8
- 17 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 7.7; barrier 2.7
- 18 add_tile_offsets: 19 us; long_scoreboard 117.5; imc_miss 2.5; wait 1.3
- 19 scatter_naive: 700 us; long_scoreboard 18.4; short_scoreboard 5.6; barrier 4.3
- 20 histogram_naive: 1219 us; drain 93.0; long_scoreboard 78.7; short_scoreboard 33.9
- 21 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.0; short_scoreboard 2.8
- 22 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 23 add_tile_offsets: 19 us; long_scoreboard 117.8; imc_miss 2.5; wait 1.3
- 24 scatter_naive: 700 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3
- 25 histogram_naive: 1212 us; drain 92.6; long_scoreboard 78.7; short_scoreboard 33.7
- 26 scan_tiles: 19 us; long_scoreboard 36.7; barrier 4.0; short_scoreboard 2.8
- 27 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 28 add_tile_offsets: 19 us; long_scoreboard 118.2; imc_miss 2.5; wait 1.3
- 29 scatter_naive: 701 us; long_scoreboard 18.3; short_scoreboard 5.5; barrier 4.3
- 30 histogram_naive: 1220 us; drain 92.0; long_scoreboard 78.7; short_scoreboard 33.6
- 31 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.0; short_scoreboard 2.8
- 32 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 33 add_tile_offsets: 19 us; long_scoreboard 118.4; imc_miss 2.5; wait 1.3
- 34 scatter_naive: 700 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3
- 35 histogram_naive: 1217 us; drain 92.8; long_scoreboard 78.8; short_scoreboard 33.3
- 36 scan_tiles: 19 us; long_scoreboard 36.6; barrier 4.0; short_scoreboard 2.8
- 37 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 38 add_tile_offsets: 19 us; long_scoreboard 118.0; imc_miss 2.6; wait 1.3
- 39 scatter_naive: 700 us; long_scoreboard 18.4; short_scoreboard 5.5; barrier 4.3

### radix_opt_uniform
-  0 count_tiles: 300 us; long_scoreboard 44.0; wait 2.5; barrier 1.4
-  1 scan_tiles: 19 us; long_scoreboard 36.6; barrier 4.1; short_scoreboard 2.8
-  2 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.5
-  3 add_tile_offsets: 19 us; long_scoreboard 117.6; imc_miss 2.6; wait 1.3
-  4 scatter_tiles: 1410 us; barrier 5.9; long_scoreboard 5.5; short_scoreboard 5.2
-  5 count_tiles: 301 us; long_scoreboard 43.9; wait 2.5; mio_throttle 1.5
-  6 scan_tiles: 19 us; long_scoreboard 36.7; barrier 4.1; short_scoreboard 2.8
-  7 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.1; barrier 2.7
-  8 add_tile_offsets: 19 us; long_scoreboard 117.8; imc_miss 2.6; wait 1.3
-  9 scatter_tiles: 1411 us; barrier 5.9; long_scoreboard 5.5; short_scoreboard 5.2
- 10 count_tiles: 299 us; long_scoreboard 43.8; wait 2.5; mio_throttle 1.4
- 11 scan_tiles: 19 us; long_scoreboard 37.1; barrier 4.0; short_scoreboard 2.8
- 12 scan_tiles: 2 us; imc_miss 7.9; long_scoreboard 6.0; barrier 2.7
- 13 add_tile_offsets: 19 us; long_scoreboard 117.4; imc_miss 3.0; wait 1.3
- 14 scatter_tiles: 1410 us; barrier 5.9; long_scoreboard 5.5; short_scoreboard 5.2
- 15 count_tiles: 300 us; long_scoreboard 43.7; wait 2.5; barrier 1.4
- 16 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.1; short_scoreboard 2.8
- 17 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 18 add_tile_offsets: 19 us; long_scoreboard 118.6; imc_miss 2.6; wait 1.3
- 19 scatter_tiles: 1413 us; barrier 5.9; long_scoreboard 5.6; short_scoreboard 5.2

### radix_naive_dup
-  0 histogram_naive: 1809 us; drain 155.2; long_scoreboard 89.5; short_scoreboard 53.0
-  1 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.1; short_scoreboard 2.8
-  2 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
-  3 add_tile_offsets: 19 us; long_scoreboard 119.1; imc_miss 3.3; wait 1.3
-  4 scatter_naive: 694 us; long_scoreboard 21.4; short_scoreboard 3.7; barrier 3.2
-  5 histogram_naive: 3738 us; drain 345.7; long_scoreboard 137.6; short_scoreboard 119.1
-  6 scan_tiles: 19 us; long_scoreboard 36.7; barrier 4.1; short_scoreboard 2.8
-  7 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 5.9; barrier 2.7
-  8 add_tile_offsets: 19 us; long_scoreboard 117.5; imc_miss 2.9; wait 1.3
-  9 scatter_naive: 620 us; long_scoreboard 23.6; wait 2.9; barrier 1.8
- 10 histogram_naive: 4752 us; drain 445.5; long_scoreboard 163.8; short_scoreboard 152.9
- 11 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.1; short_scoreboard 2.8
- 12 scan_tiles: 10 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 13 add_tile_offsets: 19 us; long_scoreboard 118.7; imc_miss 2.6; wait 1.3
- 14 scatter_naive: 613 us; long_scoreboard 22.6; wait 2.9; barrier 1.8
- 15 histogram_naive: 5020 us; drain 471.1; long_scoreboard 173.8; short_scoreboard 163.4
- 16 scan_tiles: 19 us; long_scoreboard 37.2; barrier 4.1; short_scoreboard 2.8
- 17 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 3.3
- 18 add_tile_offsets: 19 us; long_scoreboard 117.5; imc_miss 2.5; wait 1.3
- 19 scatter_naive: 599 us; long_scoreboard 22.8; wait 2.9; barrier 1.8
- 20 histogram_naive: 5039 us; drain 472.1; long_scoreboard 171.9; short_scoreboard 162.7
- 21 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.0; short_scoreboard 2.8
- 22 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; no_instruction 3.2
- 23 add_tile_offsets: 19 us; long_scoreboard 117.5; imc_miss 2.6; wait 1.3
- 24 scatter_naive: 605 us; long_scoreboard 22.9; wait 2.9; barrier 1.8
- 25 histogram_naive: 5038 us; drain 473.5; long_scoreboard 174.5; short_scoreboard 163.0
- 26 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.0; short_scoreboard 2.8
- 27 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 28 add_tile_offsets: 19 us; long_scoreboard 117.8; imc_miss 2.6; wait 1.3
- 29 scatter_naive: 600 us; long_scoreboard 22.7; wait 2.9; barrier 1.8
- 30 histogram_naive: 5010 us; drain 472.5; long_scoreboard 172.0; short_scoreboard 163.2
- 31 scan_tiles: 19 us; long_scoreboard 36.7; barrier 4.1; short_scoreboard 2.8
- 32 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 33 add_tile_offsets: 19 us; long_scoreboard 118.1; imc_miss 2.6; wait 1.3
- 34 scatter_naive: 613 us; long_scoreboard 22.7; wait 2.9; barrier 1.8
- 35 histogram_naive: 5094 us; drain 475.7; long_scoreboard 174.5; short_scoreboard 164.5
- 36 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.1; short_scoreboard 2.8
- 37 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 38 add_tile_offsets: 19 us; long_scoreboard 118.4; imc_miss 2.5; wait 1.3
- 39 scatter_naive: 606 us; long_scoreboard 22.4; wait 3.0; barrier 1.8

### radix_opt_dup
-  0 count_tiles: 301 us; long_scoreboard 43.9; wait 2.5; barrier 1.4
-  1 scan_tiles: 19 us; long_scoreboard 36.8; barrier 4.0; short_scoreboard 2.8
-  2 scan_tiles: 2 us; imc_miss 9.2; long_scoreboard 6.0; barrier 2.9
-  3 add_tile_offsets: 19 us; long_scoreboard 118.8; imc_miss 2.5; wait 1.3
-  4 scatter_tiles: 1139 us; long_scoreboard 5.7; barrier 3.6; short_scoreboard 2.8
-  5 count_tiles: 302 us; long_scoreboard 44.0; wait 2.5; mio_throttle 1.5
-  6 scan_tiles: 19 us; long_scoreboard 36.9; barrier 4.0; short_scoreboard 2.8
-  7 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
-  8 add_tile_offsets: 19 us; long_scoreboard 117.6; imc_miss 2.6; wait 1.3
-  9 scatter_tiles: 1045 us; long_scoreboard 5.9; mio_throttle 3.0; barrier 2.8
- 10 count_tiles: 300 us; long_scoreboard 43.9; wait 2.5; barrier 1.4
- 11 scan_tiles: 19 us; long_scoreboard 36.6; barrier 4.2; short_scoreboard 2.8
- 12 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.7
- 13 add_tile_offsets: 19 us; long_scoreboard 118.4; imc_miss 2.6; wait 1.3
- 14 scatter_tiles: 1040 us; long_scoreboard 5.9; mio_throttle 3.0; barrier 2.8
- 15 count_tiles: 300 us; long_scoreboard 43.9; wait 2.5; barrier 1.4
- 16 scan_tiles: 19 us; long_scoreboard 37.1; barrier 4.0; short_scoreboard 2.9
- 17 scan_tiles: 2 us; imc_miss 7.8; long_scoreboard 6.0; barrier 2.6
- 18 add_tile_offsets: 19 us; long_scoreboard 118.2; imc_miss 2.5; wait 1.3
- 19 scatter_tiles: 1044 us; long_scoreboard 5.8; mio_throttle 3.0; barrier 2.8

### merge_naive_uniform
-  0 merge_level: 513 us; long_scoreboard 11.8; wait 2.5; not_selected 1.7
-  1 merge_level: 558 us; long_scoreboard 6.0; wait 2.6; not_selected 2.5
-  2 merge_level: 633 us; not_selected 3.8; math_pipe_throttle 3.3; wait 2.6
-  3 merge_level: 758 us; not_selected 4.4; math_pipe_throttle 3.9; wait 2.6
-  4 merge_level: 871 us; not_selected 4.5; math_pipe_throttle 4.0; wait 2.7
-  5 merge_level: 589 us; long_scoreboard 4.7; not_selected 3.1; math_pipe_throttle 2.7
-  6 merge_level: 618 us; long_scoreboard 3.8; not_selected 3.5; math_pipe_throttle 3.1
-  7 merge_level: 663 us; not_selected 4.0; math_pipe_throttle 3.6; long_scoreboard 2.9
-  8 merge_level: 760 us; long_scoreboard 6.4; wait 2.7; not_selected 2.5
-  9 merge_level: 827 us; long_scoreboard 6.7; wait 2.7; not_selected 2.6
- 10 merge_level: 897 us; long_scoreboard 6.9; not_selected 2.7; wait 2.7
- 11 merge_level: 969 us; long_scoreboard 7.1; not_selected 2.8; wait 2.7
- 12 merge_level: 1044 us; long_scoreboard 7.2; not_selected 2.8; wait 2.7
- 13 merge_level: 1123 us; long_scoreboard 7.5; not_selected 2.8; wait 2.7
- 14 merge_level: 1221 us; long_scoreboard 8.3; wait 2.7; not_selected 2.6
- 15 merge_level: 1461 us; long_scoreboard 11.6; wait 2.7; not_selected 2.2
- 16 merge_level: 1555 us; long_scoreboard 11.5; wait 2.7; not_selected 2.3
- 17 merge_level: 1614 us; long_scoreboard 11.1; wait 2.7; not_selected 2.4
- 18 merge_level: 1655 us; long_scoreboard 10.5; wait 2.7; not_selected 2.5
- 19 merge_level: 1740 us; long_scoreboard 10.5; wait 2.7; not_selected 2.6
- 20 merge_level: 1888 us; long_scoreboard 11.2; wait 2.7; not_selected 2.6
- 21 merge_level: 2023 us; long_scoreboard 11.7; wait 2.7; not_selected 2.6
- 22 merge_level: 2320 us; long_scoreboard 15.9; wait 2.7; not_selected 1.5
- 23 merge_level: 2351 us; long_scoreboard 15.2; wait 2.7; not_selected 1.6

### merge_opt_step1_uniform
-  0 block_sort: 2815 us; wait 4.3; short_scoreboard 2.1; not_selected 1.7
-  1 merge_level: 969 us; long_scoreboard 7.1; not_selected 2.8; wait 2.7
-  2 merge_level: 1044 us; long_scoreboard 7.2; not_selected 2.8; wait 2.7
-  3 merge_level: 1123 us; long_scoreboard 7.5; not_selected 2.8; wait 2.7
-  4 merge_level: 1222 us; long_scoreboard 8.3; wait 2.7; not_selected 2.6
-  5 merge_level: 1460 us; long_scoreboard 11.7; wait 2.7; not_selected 2.2
-  6 merge_level: 1554 us; long_scoreboard 11.5; wait 2.7; not_selected 2.3
-  7 merge_level: 1612 us; long_scoreboard 11.2; wait 2.7; not_selected 2.4
-  8 merge_level: 1655 us; long_scoreboard 10.5; wait 2.7; not_selected 2.5
-  9 merge_level: 1741 us; long_scoreboard 10.5; wait 2.7; not_selected 2.6
- 10 merge_level: 1890 us; long_scoreboard 11.2; wait 2.7; not_selected 2.6
- 11 merge_level: 2021 us; long_scoreboard 11.7; wait 2.7; not_selected 2.6
- 12 merge_level: 2320 us; long_scoreboard 15.9; wait 2.7; not_selected 1.5
- 13 merge_level: 2350 us; long_scoreboard 15.2; wait 2.7; not_selected 1.6

### merge_opt_uniform
-  0 block_sort: 2815 us; wait 4.3; short_scoreboard 2.1; not_selected 1.7
-  1 merge_partition: 30 us; long_scoreboard 159.9; imc_miss 2.4; wait 1.9
-  2 merge_tiles: 502 us; long_scoreboard 11.5; short_scoreboard 2.9; wait 2.5
-  3 merge_partition: 40 us; long_scoreboard 208.1; imc_miss 2.3; wait 1.9
-  4 merge_tiles: 503 us; long_scoreboard 11.6; short_scoreboard 2.9; wait 2.5
-  5 merge_partition: 44 us; long_scoreboard 208.1; imc_miss 2.1; wait 1.9
-  6 merge_tiles: 502 us; long_scoreboard 11.7; short_scoreboard 2.9; wait 2.5
-  7 merge_partition: 49 us; long_scoreboard 219.7; imc_miss 2.0; wait 1.9
-  8 merge_tiles: 502 us; long_scoreboard 12.2; short_scoreboard 2.9; wait 2.5
-  9 merge_partition: 48 us; long_scoreboard 214.7; wait 2.0; imc_miss 1.9
- 10 merge_tiles: 502 us; long_scoreboard 12.0; short_scoreboard 2.9; wait 2.5
- 11 merge_partition: 51 us; long_scoreboard 205.5; wait 2.0; imc_miss 1.8
- 12 merge_tiles: 503 us; long_scoreboard 12.1; short_scoreboard 2.8; wait 2.5
- 13 merge_partition: 60 us; long_scoreboard 225.8; wait 2.0; imc_miss 1.7
- 14 merge_tiles: 503 us; long_scoreboard 11.9; short_scoreboard 2.9; wait 2.5
- 15 merge_partition: 76 us; long_scoreboard 284.7; wait 1.9; imc_miss 1.7
- 16 merge_tiles: 503 us; long_scoreboard 12.1; short_scoreboard 2.9; wait 2.5
- 17 merge_partition: 70 us; long_scoreboard 233.4; wait 2.0; imc_miss 1.6
- 18 merge_tiles: 508 us; long_scoreboard 11.8; short_scoreboard 3.1; wait 2.5
- 19 merge_partition: 76 us; long_scoreboard 257.6; wait 2.0; imc_miss 1.5
- 20 merge_tiles: 504 us; long_scoreboard 11.8; short_scoreboard 2.9; wait 2.5
- 21 merge_partition: 79 us; long_scoreboard 263.0; wait 2.0; imc_miss 1.5
- 22 merge_tiles: 504 us; long_scoreboard 12.1; short_scoreboard 2.9; wait 2.5
- 23 merge_partition: 86 us; long_scoreboard 275.6; wait 2.0; imc_miss 1.4
- 24 merge_tiles: 508 us; long_scoreboard 12.0; short_scoreboard 2.9; wait 2.5
- 25 merge_partition: 88 us; long_scoreboard 304.8; wait 2.0; imc_miss 1.3
- 26 merge_tiles: 509 us; long_scoreboard 11.8; short_scoreboard 2.9; wait 2.5
