# Extension study: results (2026-12-09 13:16)

Plan and arm definitions: DECISIONS.md, 'Extension study'. AP pooled over the target test tomograms; mean ± s.d. over seeds; RSD − arm = paired difference with seeds won and paired t-test p. Bold: best mean per column.

## Cross (CZII → 10426), seeds 0-4 (pre-registered seeds)

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.667 ± 0.269 | 0.113 ± 0.043 | 0.120 ± 0.045 | 0.307 ± 0.025 | +0.033 (5/5, p=0.127) | +0.039 (5/5, p=0.086) |
| Supervised fine-tuning | 5 | 0.769 ± 0.039 | 0.121 ± 0.017 | 0.132 ± 0.013 | 0.315 ± 0.017 | +0.022 (5/5, p=0.011) | +0.031 (5/5, p=0.022) |
| Mean Teacher | 5 | 0.787 ± 0.030 | 0.127 ± 0.027 | 0.134 ± 0.028 | 0.296 ± 0.049 | +0.019 (4/5, p=0.102) | +0.024 (5/5, p=0.026) |
| FixMatch-style | 5 | 0.676 ± 0.239 | 0.085 ± 0.022 | 0.099 ± 0.021 | 0.246 ± 0.037 | +0.054 (5/5, p=0.000) | +0.067 (5/5, p=0.001) |
| Entropy minimization | 5 | 0.784 ± 0.026 | 0.012 ± 0.011 | 0.016 ± 0.017 | 0.045 ± 0.041 | +0.137 (5/5, p=0.000) | +0.139 (5/5, p=0.000) |
| TENT-style (source-free) | 5 | 0.028 ± 0.019 | 0.010 ± 0.007 | 0.011 ± 0.008 | 0.024 ± 0.014 | +0.142 (5/5, p=0.000) | +0.142 (5/5, p=0.000) |
| RSD | 5 | 0.790 ± 0.025 | **0.151 ± 0.017** | **0.153 ± 0.016** | **0.325 ± 0.025** | - | - |
| RSD-boost | 5 | **0.800 ± 0.016** | 0.140 ± 0.015 | 0.148 ± 0.021 | 0.312 ± 0.029 | +0.005 (3/5, p=0.394) | +0.011 (5/5, p=0.029) |
| RSD-boost without U | 5 | 0.796 ± 0.028 | 0.123 ± 0.016 | 0.132 ± 0.018 | 0.310 ± 0.037 | +0.021 (5/5, p=0.033) | +0.029 (5/5, p=0.010) |

## Cross, seeds 0-9 (seeds 5-9 added after seeing the 5-seed result)

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 10 | 0.722 ± 0.189 | 0.112 ± 0.031 | 0.122 ± 0.032 | **0.306 ± 0.025** | +0.018 (8/10, p=0.105) | +0.025 (9/10, p=0.032) |
| Supervised fine-tuning | 10 | 0.775 ± 0.027 | 0.114 ± 0.016 | 0.126 ± 0.014 | 0.302 ± 0.024 | +0.014 (8/10, p=0.018) | +0.023 (9/10, p=0.003) |
| Mean Teacher | 10 | 0.784 ± 0.025 | 0.114 ± 0.026 | 0.120 ± 0.028 | 0.274 ± 0.049 | +0.020 (8/10, p=0.007) | +0.023 (10/10, p=0.001) |
| FixMatch-style | 10 | 0.725 ± 0.168 | 0.063 ± 0.028 | 0.076 ± 0.030 | 0.204 ± 0.053 | +0.065 (10/10, p=0.000) | +0.074 (10/10, p=0.000) |
| Entropy minimization | 10 | 0.775 ± 0.020 | 0.008 ± 0.009 | 0.012 ± 0.013 | 0.033 ± 0.033 | +0.129 (10/10, p=0.000) | +0.129 (10/10, p=0.000) |
| TENT-style (source-free) | 10 | 0.054 ± 0.062 | 0.014 ± 0.009 | 0.018 ± 0.011 | 0.039 ± 0.023 | +0.122 (10/10, p=0.000) | +0.123 (10/10, p=0.000) |
| RSD | 10 | 0.790 ± 0.020 | **0.137 ± 0.025** | **0.140 ± 0.024** | 0.302 ± 0.042 | - | - |
| RSD-boost | 10 | **0.798 ± 0.018** | 0.128 ± 0.021 | 0.137 ± 0.025 | 0.293 ± 0.042 | +0.004 (6/10, p=0.192) | +0.009 (9/10, p=0.005) |
| RSD-boost without U | 10 | 0.788 ± 0.023 | 0.113 ± 0.016 | 0.125 ± 0.018 | 0.299 ± 0.033 | +0.015 (8/10, p=0.013) | +0.023 (9/10, p=0.001) |

## Second target CZII → 10003 after spectral matching (cross2f), seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.669 ± 0.265 | 0.060 ± 0.032 | 0.067 ± 0.034 | 0.181 ± 0.075 | +0.152 (5/5, p=0.000) | +0.138 (5/5, p=0.000) |
| Supervised fine-tuning | 5 | 0.773 ± 0.017 | 0.048 ± 0.025 | 0.055 ± 0.024 | 0.167 ± 0.062 | +0.163 (5/5, p=0.003) | +0.150 (5/5, p=0.006) |
| Mean Teacher | 5 | 0.785 ± 0.018 | 0.154 ± 0.040 | 0.169 ± 0.044 | 0.435 ± 0.094 | +0.050 (4/5, p=0.162) | +0.043 (4/5, p=0.201) |
| FixMatch-style | 5 | 0.779 ± 0.029 | 0.012 ± 0.007 | 0.013 ± 0.007 | 0.054 ± 0.023 | +0.205 (5/5, p=0.001) | +0.186 (5/5, p=0.002) |
| Entropy minimization | 5 | 0.760 ± 0.043 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.003 ± 0.001 | +0.218 (5/5, p=0.001) | +0.197 (5/5, p=0.001) |
| TENT-style (source-free) | 5 | 0.489 ± 0.049 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.218 (5/5, p=0.001) | +0.198 (5/5, p=0.001) |
| RSD | 5 | 0.794 ± 0.010 | 0.198 ± 0.055 | 0.218 ± 0.052 | 0.497 ± 0.083 | - | - |
| RSD-boost | 5 | 0.670 ± 0.275 | **0.263 ± 0.033** | **0.286 ± 0.034** | **0.609 ± 0.033** | -0.067 (0/5, p=0.002) | -0.065 (0/5, p=0.004) |
| RSD-boost without U | 5 | **0.802 ± 0.018** | 0.092 ± 0.058 | 0.104 ± 0.070 | 0.248 ± 0.102 | +0.114 (5/5, p=0.004) | +0.106 (5/5, p=0.005) |

## Second target 10003 (cross2f), seeds 0-9 (seeds 5-9: stage 3, supporting only)

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 10 | 0.722 ± 0.186 | 0.057 ± 0.024 | 0.064 ± 0.026 | 0.178 ± 0.054 | +0.177 (10/10, p=0.000) | +0.160 (10/10, p=0.000) |
| Supervised fine-tuning | 10 | 0.771 ± 0.020 | 0.048 ± 0.022 | 0.055 ± 0.023 | 0.164 ± 0.052 | +0.186 (10/10, p=0.000) | +0.169 (10/10, p=0.000) |
| Mean Teacher | 10 | 0.783 ± 0.014 | 0.200 ± 0.065 | 0.216 ± 0.067 | 0.489 ± 0.089 | +0.025 (7/10, p=0.198) | +0.018 (7/10, p=0.333) |
| FixMatch-style | 10 | 0.782 ± 0.022 | 0.010 ± 0.006 | 0.012 ± 0.006 | 0.049 ± 0.020 | +0.229 (10/10, p=0.000) | +0.207 (10/10, p=0.000) |
| Entropy minimization | 10 | 0.755 ± 0.037 | 0.000 ± 0.000 | 0.000 ± 0.001 | 0.003 ± 0.003 | +0.240 (10/10, p=0.000) | +0.217 (10/10, p=0.000) |
| TENT-style (source-free) | 10 | 0.509 ± 0.043 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.241 (10/10, p=0.000) | +0.217 (10/10, p=0.000) |
| RSD | 10 | **0.789 ± 0.011** | 0.217 ± 0.064 | 0.241 ± 0.067 | 0.516 ± 0.083 | - | - |
| RSD-boost | 10 | 0.730 ± 0.194 | **0.291 ± 0.070** | **0.317 ± 0.072** | **0.623 ± 0.050** | -0.076 (0/10, p=0.000) | -0.074 (0/10, p=0.000) |
| RSD-boost without U | 10 | 0.787 ± 0.021 | 0.080 ± 0.047 | 0.091 ± 0.056 | 0.229 ± 0.085 | +0.150 (10/10, p=0.000) | +0.137 (10/10, p=0.000) |

## Negative control: CZII → 10003 raw reconstructions (cross2), seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.669 ± 0.265 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (0/5, p=nan) | +0.000 (0/5, p=nan) |
| Supervised fine-tuning | 5 | 0.787 ± 0.009 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.000 (0/5, p=0.374) | -0.000 (0/5, p=0.374) |
| Mean Teacher | 5 | 0.781 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (0/5, p=nan) | +0.000 (0/5, p=nan) |
| FixMatch-style | 5 | 0.778 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (0/5, p=nan) | +0.000 (0/5, p=nan) |
| Entropy minimization | 5 | 0.783 ± 0.019 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (0/5, p=nan) | +0.000 (0/5, p=nan) |
| TENT-style (source-free) | 5 | 0.640 ± 0.033 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (0/5, p=nan) | +0.000 (0/5, p=nan) |
| RSD | 5 | 0.775 ± 0.034 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | - |
| RSD-boost | 5 | 0.787 ± 0.025 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.002 | -0.000 (0/5, p=0.355) | -0.000 (0/5, p=0.279) |
| RSD-boost without U | 5 | **0.793 ± 0.023** | **0.001 ± 0.001** | **0.001 ± 0.002** | **0.009 ± 0.019** | -0.001 (0/5, p=0.349) | -0.001 (0/5, p=0.340) |

## Ablations on cross, seeds 0-4 (RSD − variant)

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| RSD | 5 | 0.790 ± 0.025 | 0.151 ± 0.017 | 0.153 ± 0.016 | 0.325 ± 0.025 | - | - |
| H2: cube-rotated student views | 5 | 0.786 ± 0.028 | 0.163 ± 0.022 | 0.166 ± 0.022 | 0.347 ± 0.034 | -0.013 (0/5, p=0.127, Holm 0.603) | -0.011 (2/5, p=0.176, Holm 0.527) |
| H2: cube rotation, support re-imposed | 5 | **0.796 ± 0.017** | 0.133 ± 0.029 | 0.146 ± 0.033 | 0.306 ± 0.053 | +0.007 (4/5, p=0.461, Holm 0.921) | +0.019 (5/5, p=0.030, Holm 0.212) |
| H3: reverse direction | 5 | 0.793 ± 0.016 | 0.154 ± 0.015 | 0.160 ± 0.014 | 0.340 ± 0.017 | -0.006 (2/5, p=0.514, Holm 0.921) | -0.003 (1/5, p=0.795, Holm 1.000) |
| H3: symmetric (both degraded) | 5 | 0.785 ± 0.019 | **0.164 ± 0.012** | **0.170 ± 0.014** | **0.354 ± 0.019** | -0.017 (0/5, p=0.036, Holm 0.251) | -0.013 (0/5, p=0.074, Holm 0.324) |
| H4: teacher without V-averaging | 5 | 0.777 ± 0.018 | 0.151 ± 0.016 | 0.155 ± 0.016 | 0.328 ± 0.023 | -0.002 (1/5, p=0.233, Holm 0.698) | +0.000 (3/5, p=0.836, Holm 1.000) |
| p_id = 0 (degraded only) | 5 | 0.782 ± 0.010 | 0.115 ± 0.043 | 0.121 ± 0.041 | 0.264 ± 0.063 | +0.032 (5/5, p=0.081, Holm 0.483) | +0.037 (5/5, p=0.065, Holm 0.324) |
| p_id = 1 (no degradation) | 5 | 0.795 ± 0.018 | 0.136 ± 0.018 | 0.142 ± 0.019 | 0.309 ± 0.021 | +0.011 (3/5, p=0.121, Holm 0.603) | +0.016 (5/5, p=0.031, Holm 0.212) |

## Ablations on cross, seeds 0-9

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| RSD | 10 | 0.790 ± 0.020 | 0.137 ± 0.025 | 0.140 ± 0.024 | 0.302 ± 0.042 | - | - |
| H2: cube-rotated student views | 10 | 0.780 ± 0.026 | 0.147 ± 0.023 | 0.154 ± 0.022 | 0.325 ± 0.039 | -0.014 (0/10, p=0.006, Holm 0.028) | -0.010 (4/10, p=0.056, Holm 0.225) |
| H2: cube rotation, support re-imposed | 10 | 0.788 ± 0.016 | 0.123 ± 0.026 | 0.135 ± 0.032 | 0.287 ± 0.057 | +0.005 (7/10, p=0.307, Holm 0.920) | +0.014 (10/10, p=0.003, Holm 0.020) |
| H3: reverse direction | 10 | 0.788 ± 0.015 | 0.152 ± 0.015 | 0.158 ± 0.015 | 0.343 ± 0.018 | -0.017 (3/10, p=0.102, Holm 0.408) | -0.015 (2/10, p=0.138, Holm 0.413) |
| H3: symmetric (both degraded) | 10 | 0.786 ± 0.018 | **0.158 ± 0.015** | **0.166 ± 0.015** | **0.345 ± 0.022** | -0.026 (0/10, p=0.003, Holm 0.016) | -0.021 (0/10, p=0.006, Holm 0.028) |
| H4: teacher without V-averaging | 10 | 0.784 ± 0.018 | 0.135 ± 0.024 | 0.141 ± 0.024 | 0.304 ± 0.044 | -0.001 (4/10, p=0.361, Holm 0.920) | +0.002 (7/10, p=0.471, Holm 0.471) |
| p_id = 0 (degraded only) | 10 | 0.785 ± 0.011 | 0.094 ± 0.041 | 0.102 ± 0.040 | 0.232 ± 0.072 | +0.038 (10/10, p=0.001, Holm 0.005) | +0.043 (10/10, p=0.000, Holm 0.002) |
| p_id = 1 (no degradation) | 10 | **0.792 ± 0.014** | 0.129 ± 0.017 | 0.137 ± 0.019 | 0.304 ± 0.028 | +0.004 (5/10, p=0.431, Holm 0.920) | +0.008 (8/10, p=0.148, Holm 0.413) |

## Ablations on 10003 (cross2f), seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| RSD | 5 | **0.794 ± 0.010** | 0.198 ± 0.055 | 0.218 ± 0.052 | 0.497 ± 0.083 | - | - |
| H2: cube-rotated student views | 5 | 0.791 ± 0.013 | 0.264 ± 0.039 | 0.285 ± 0.045 | 0.597 ± 0.045 | -0.067 (1/5, p=0.040, Holm 0.080) | -0.066 (0/5, p=0.022, Holm 0.044) |
| H2: cube rotation, support re-imposed | 5 | 0.674 ± 0.267 | **0.377 ± 0.049** | **0.409 ± 0.054** | **0.703 ± 0.031** | -0.191 (0/5, p=0.000, Holm 0.002) | -0.179 (0/5, p=0.001, Holm 0.004) |
| H3: reverse direction | 5 | 0.778 ± 0.022 | 0.020 ± 0.010 | 0.022 ± 0.011 | 0.094 ± 0.037 | +0.196 (5/5, p=0.001, Holm 0.005) | +0.177 (5/5, p=0.002, Holm 0.010) |
| H3: symmetric (both degraded) | 5 | 0.792 ± 0.017 | 0.078 ± 0.021 | 0.086 ± 0.028 | 0.256 ± 0.075 | +0.132 (5/5, p=0.001, Holm 0.005) | +0.120 (5/5, p=0.003, Holm 0.010) |
| H4: teacher without V-averaging | 5 | 0.792 ± 0.017 | 0.195 ± 0.059 | 0.216 ± 0.061 | 0.492 ± 0.094 | +0.002 (3/5, p=0.787, Holm 0.787) | +0.003 (3/5, p=0.540, Holm 0.540) |
| p_id = 0 (degraded only) | 5 | 0.790 ± 0.015 | 0.307 ± 0.045 | 0.330 ± 0.045 | 0.624 ± 0.027 | -0.112 (0/5, p=0.002, Holm 0.006) | -0.109 (0/5, p=0.003, Holm 0.010) |
| p_id = 1 (no degradation) | 5 | 0.776 ± 0.017 | 0.069 ± 0.029 | 0.075 ± 0.030 | 0.218 ± 0.079 | +0.143 (5/5, p=0.001, Holm 0.005) | +0.128 (5/5, p=0.002, Holm 0.009) |

## Ablations on 10003 (cross2f), seeds 0-9, Holm over 7

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| RSD | 10 | **0.789 ± 0.011** | 0.217 ± 0.064 | 0.241 ± 0.067 | 0.516 ± 0.083 | - | - |
| H2: cube-rotated student views | 10 | 0.780 ± 0.018 | 0.276 ± 0.038 | 0.295 ± 0.037 | 0.608 ± 0.039 | -0.054 (2/10, p=0.019, Holm 0.039) | -0.059 (1/10, p=0.007, Holm 0.015) |
| H2: cube rotation, support re-imposed | 10 | 0.731 ± 0.188 | **0.395 ± 0.044** | **0.424 ± 0.044** | **0.714 ± 0.028** | -0.183 (0/10, p=0.000, Holm 0.000) | -0.178 (0/10, p=0.000, Holm 0.000) |
| H3: reverse direction | 10 | 0.776 ± 0.022 | 0.018 ± 0.013 | 0.020 ± 0.014 | 0.086 ± 0.042 | +0.221 (10/10, p=0.000, Holm 0.000) | +0.199 (10/10, p=0.000, Holm 0.000) |
| H3: symmetric (both degraded) | 10 | 0.785 ± 0.016 | 0.081 ± 0.025 | 0.091 ± 0.030 | 0.264 ± 0.077 | +0.150 (10/10, p=0.000, Holm 0.000) | +0.137 (10/10, p=0.000, Holm 0.000) |
| H4: teacher without V-averaging | 10 | 0.780 ± 0.020 | 0.215 ± 0.072 | 0.237 ± 0.076 | 0.508 ± 0.095 | +0.004 (6/10, p=0.445, Holm 0.445) | +0.002 (6/10, p=0.621, Holm 0.621) |
| p_id = 0 (degraded only) | 10 | 0.784 ± 0.022 | 0.337 ± 0.066 | 0.358 ± 0.065 | 0.645 ± 0.040 | -0.117 (0/10, p=0.000, Holm 0.000) | -0.120 (0/10, p=0.000, Holm 0.000) |
| p_id = 1 (no degradation) | 10 | 0.776 ± 0.012 | 0.072 ± 0.027 | 0.078 ± 0.027 | 0.221 ± 0.065 | +0.163 (10/10, p=0.000, Holm 0.000) | +0.145 (10/10, p=0.000, Holm 0.000) |

## Dose (3× noise), seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.669 ± 0.265 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.000 (0/5, p=0.374) | -0.000 (0/5, p=0.178) |
| Supervised fine-tuning | 5 | 0.784 ± 0.014 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.003 | -0.000 (0/5, p=0.155) | -0.000 (0/5, p=0.181) |
| Mean Teacher | 5 | 0.779 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | -0.000 (0/5, p=0.200) | -0.000 (0/5, p=0.223) |
| FixMatch-style | 5 | 0.774 ± 0.040 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (1/5, p=0.374) | +0.000 (1/5, p=0.374) |
| Entropy minimization | 5 | 0.782 ± 0.019 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (1/5, p=0.374) | +0.000 (1/5, p=0.374) |
| TENT-style (source-free) | 5 | 0.455 ± 0.089 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 (1/5, p=0.374) | +0.000 (1/5, p=0.374) |
| RSD | 5 | **0.787 ± 0.023** | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | - | - |
| RSD-boost | 5 | 0.695 ± 0.275 | **0.462 ± 0.154** | **0.503 ± 0.141** | **0.742 ± 0.030** | -0.503 (0/5, p=0.001) | -0.462 (0/5, p=0.003) |
| RSD-boost without U | 5 | 0.664 ± 0.275 | 0.431 ± 0.177 | 0.460 ± 0.188 | 0.691 ± 0.084 | -0.460 (0/5, p=0.005) | -0.431 (0/5, p=0.006) |

## Dose15 (1.5× noise), seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.669 ± 0.265 | 0.343 ± 0.113 | 0.380 ± 0.090 | 0.602 ± 0.074 | +0.127 (5/5, p=0.010) | +0.138 (5/5, p=0.022) |
| Supervised fine-tuning | 5 | 0.781 ± 0.022 | 0.354 ± 0.084 | 0.381 ± 0.080 | 0.576 ± 0.082 | +0.126 (5/5, p=0.011) | +0.127 (5/5, p=0.012) |
| Mean Teacher | 5 | 0.792 ± 0.014 | 0.482 ± 0.031 | 0.509 ± 0.034 | 0.753 ± 0.016 | -0.001 (2/5, p=0.964) | -0.001 (2/5, p=0.965) |
| FixMatch-style | 5 | 0.787 ± 0.023 | 0.351 ± 0.060 | 0.380 ± 0.064 | 0.583 ± 0.060 | +0.127 (5/5, p=0.015) | +0.129 (5/5, p=0.012) |
| Entropy minimization | 5 | 0.687 ± 0.075 | 0.009 ± 0.011 | 0.010 ± 0.012 | 0.035 ± 0.034 | +0.497 (5/5, p=0.000) | +0.472 (5/5, p=0.000) |
| TENT-style (source-free) | 5 | 0.135 ± 0.039 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.507 (5/5, p=0.000) | +0.481 (5/5, p=0.000) |
| RSD | 5 | 0.782 ± 0.020 | 0.481 ± 0.066 | 0.507 ± 0.062 | 0.739 ± 0.059 | - | - |
| RSD-boost | 5 | **0.803 ± 0.016** | **0.706 ± 0.006** | **0.731 ± 0.009** | **0.873 ± 0.008** | -0.223 (0/5, p=0.001) | -0.225 (0/5, p=0.002) |
| RSD-boost without U | 5 | 0.797 ± 0.024 | 0.679 ± 0.017 | 0.709 ± 0.012 | 0.866 ± 0.009 | -0.201 (0/5, p=0.002) | -0.198 (0/5, p=0.004) |

## t35, seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.669 ± 0.265 | 0.607 ± 0.239 | 0.629 ± 0.244 | 0.826 ± 0.083 | +0.130 (5/5, p=0.285) | +0.125 (5/5, p=0.267) |
| Supervised fine-tuning | 5 | 0.773 ± 0.028 | 0.690 ± 0.048 | 0.723 ± 0.038 | 0.857 ± 0.022 | +0.036 (5/5, p=0.023) | +0.042 (5/5, p=0.036) |
| Mean Teacher | 5 | 0.805 ± 0.006 | 0.707 ± 0.014 | 0.734 ± 0.013 | 0.860 ± 0.024 | +0.025 (5/5, p=0.005) | +0.024 (4/5, p=0.030) |
| FixMatch-style | 5 | 0.783 ± 0.018 | 0.688 ± 0.048 | 0.722 ± 0.040 | 0.847 ± 0.033 | +0.038 (5/5, p=0.026) | +0.044 (5/5, p=0.052) |
| Entropy minimization | 5 | 0.565 ± 0.098 | 0.220 ± 0.163 | 0.253 ± 0.168 | 0.334 ± 0.234 | +0.506 (5/5, p=0.003) | +0.511 (5/5, p=0.003) |
| TENT-style (source-free) | 5 | 0.021 ± 0.012 | 0.001 ± 0.001 | 0.003 ± 0.003 | 0.000 ± 0.001 | +0.756 (5/5, p=0.000) | +0.731 (5/5, p=0.000) |
| RSD | 5 | 0.792 ± 0.013 | **0.732 ± 0.025** | **0.759 ± 0.016** | **0.885 ± 0.013** | - | - |
| RSD-boost | 5 | 0.684 ± 0.285 | 0.625 ± 0.274 | 0.652 ± 0.281 | 0.840 ± 0.146 | +0.107 (1/5, p=0.431) | +0.106 (2/5, p=0.399) |
| RSD-boost without U | 5 | **0.808 ± 0.019** | 0.724 ± 0.025 | 0.750 ± 0.019 | 0.883 ± 0.008 | +0.009 (4/5, p=0.060) | +0.007 (4/5, p=0.201) |

## Wide backbone (32-64-128-256), cross, seeds 0-4

| arm | seeds | AP source-dev | AP plain | AP V-avg | F4 V-avg | RSD − arm, V-avg | RSD − arm, plain |
|---|---|---|---|---|---|---|---|
| Source model | 5 | 0.793 ± 0.011 | 0.102 ± 0.012 | 0.108 ± 0.016 | 0.258 ± 0.040 | +0.021 (4/5, p=0.061) | +0.026 (5/5, p=0.019) |
| Supervised fine-tuning | 5 | 0.787 ± 0.021 | 0.103 ± 0.017 | 0.112 ± 0.018 | 0.277 ± 0.045 | +0.017 (5/5, p=0.020) | +0.025 (5/5, p=0.019) |
| Mean Teacher | 5 | 0.790 ± 0.025 | 0.073 ± 0.042 | 0.080 ± 0.042 | 0.210 ± 0.064 | +0.049 (5/5, p=0.038) | +0.055 (5/5, p=0.022) |
| FixMatch-style | 5 | 0.780 ± 0.009 | 0.034 ± 0.027 | 0.036 ± 0.025 | 0.134 ± 0.062 | +0.093 (5/5, p=0.002) | +0.094 (5/5, p=0.002) |
| Entropy minimization | 5 | 0.787 ± 0.012 | 0.004 ± 0.005 | 0.006 ± 0.008 | 0.011 ± 0.013 | +0.123 (5/5, p=0.000) | +0.124 (5/5, p=0.000) |
| TENT-style (source-free) | 5 | 0.186 ± 0.106 | 0.012 ± 0.012 | 0.015 ± 0.014 | 0.035 ± 0.027 | +0.114 (5/5, p=0.000) | +0.116 (5/5, p=0.000) |
| RSD | 5 | 0.796 ± 0.022 | 0.128 ± 0.022 | 0.129 ± 0.024 | 0.281 ± 0.040 | - | - |
| RSD-boost | 5 | **0.802 ± 0.016** | 0.116 ± 0.027 | 0.118 ± 0.027 | 0.263 ± 0.042 | +0.011 (3/5, p=0.149) | +0.012 (5/5, p=0.057) |
| RSD-boost without U | 5 | 0.797 ± 0.012 | 0.104 ± 0.018 | 0.112 ± 0.014 | 0.280 ± 0.026 | +0.018 (4/5, p=0.043) | +0.024 (4/5, p=0.098) |
| H3: symmetric (both degraded) | 5 | 0.800 ± 0.018 | **0.141 ± 0.012** | **0.150 ± 0.016** | **0.327 ± 0.033** | -0.021 (0/5, p=0.011) | -0.013 (1/5, p=0.119) |
| H2: cube-rotated student views | 5 | 0.791 ± 0.018 | 0.129 ± 0.040 | 0.138 ± 0.040 | 0.289 ± 0.068 | -0.009 (1/5, p=0.356) | -0.001 (2/5, p=0.894) |

## Replication of the 10426 ablation findings on 10003 (rule fixed 2026-12-09 02:45)

| variant | variant − RSD on 10426 | variant − RSD on 10003 | variant wins | Holm p (10003) | replicated |
|---|---|---|---|---|---|
| H3: symmetric (both degraded) | +0.026 | -0.150 | 0/10 | 0.000 | no |
| H2: cube-rotated student views | +0.014 | +0.054 | 8/10 | 0.039 | yes |
| p_id = 0 (degraded only) | -0.038 | +0.117 | 10/10 | 0.000 | no |

## H1 family: RSD − Mean Teacher

**V-averaged (primary)**

| comparison | mean d | 95% CI | wins | t-test p | Holm p | Wilcoxon p |
|---|---|---|---|---|---|---|
| cross (5 seeds, pre-registered) | +0.0190 | [-0.006, +0.044] | 4/5 | 0.102 | 0.205 | 0.125 |
| second target 10003, spectrally matched (5 seeds) | +0.0496 | [-0.031, +0.130] | 4/5 | 0.162 | 0.205 | 0.125 |
| pooled 10426 + 10003 (10 pairs) | +0.0343 | [-0.000, +0.069] | 8/10 | 0.050 | 0.151 | 0.020 |
| cross (10 seeds, extension after seeing 5) | +0.0199 | [+0.007, +0.033] | 8/10 | 0.007 | nan | 0.010 |
| 10003 (10 seeds, stage-3 extension, supporting only) | +0.0250 | [-0.016, +0.066] | 7/10 | 0.198 | nan | 0.232 |
| pooled 10426 + 10003, 10 seeds each (20 pairs, supporting only) | +0.0225 | [+0.003, +0.042] | 15/20 | 0.025 | nan | 0.011 |

**plain (secondary)**

| comparison | mean d | 95% CI | wins | t-test p | Holm p | Wilcoxon p |
|---|---|---|---|---|---|---|
| cross (5 seeds, pre-registered) | +0.0244 | [+0.005, +0.044] | 5/5 | 0.026 | 0.077 | 0.062 |
| second target 10003, spectrally matched (5 seeds) | +0.0434 | [-0.035, +0.122] | 4/5 | 0.201 | 0.201 | 0.312 |
| pooled 10426 + 10003 (10 pairs) | +0.0339 | [+0.002, +0.066] | 9/10 | 0.040 | 0.080 | 0.037 |
| cross (10 seeds, extension after seeing 5) | +0.0232 | [+0.012, +0.035] | 10/10 | 0.001 | nan | 0.002 |
| 10003 (10 seeds, stage-3 extension, supporting only) | +0.0175 | [-0.021, +0.056] | 7/10 | 0.333 | nan | 0.492 |
| pooled 10426 + 10003, 10 seeds each (20 pairs, supporting only) | +0.0204 | [+0.002, +0.039] | 17/20 | 0.031 | nan | 0.021 |

## Diagnostics

### cross: AP (V-avg) vs matching radius (voxels)

| arm | 2.5 | 3.75 | 5.0 | 7.5 |
|---|---|---|---|---|
| Source model | 0.034 | 0.122 | 0.245 | 0.395 |
| Supervised fine-tuning | 0.035 | 0.126 | 0.258 | 0.419 |
| Mean Teacher | 0.029 | 0.120 | 0.250 | 0.421 |
| FixMatch-style | 0.018 | 0.076 | 0.149 | 0.261 |
| Entropy minimization | 0.003 | 0.012 | 0.025 | 0.041 |
| TENT-style (source-free) | 0.004 | 0.018 | 0.040 | 0.066 |
| RSD | 0.035 | 0.140 | 0.288 | 0.457 |
| RSD-boost | 0.034 | 0.137 | 0.283 | 0.451 |
| RSD-boost without U | 0.035 | 0.125 | 0.258 | 0.430 |
| H2: cube-rotated student views | 0.040 | 0.154 | 0.307 | 0.491 |
| H2: cube rotation, support re-imposed | 0.033 | 0.135 | 0.266 | 0.434 |
| H3: reverse direction | 0.042 | 0.158 | 0.320 | 0.513 |
| H3: symmetric (both degraded) | 0.044 | 0.166 | 0.335 | 0.532 |
| H4: teacher without V-averaging | 0.035 | 0.141 | 0.289 | 0.458 |
| p_id = 0 (degraded only) | 0.024 | 0.102 | 0.209 | 0.335 |
| p_id = 1 (no degradation) | 0.039 | 0.137 | 0.278 | 0.447 |

### cross: per-tomogram AP (V-avg, mean over seeds)

| arm | 10426_tomo153 | 10426_tomo154 | 10426_tomo157 | 10426_tomo158 |
|---|---|---|---|---|
| Source model | 0.132 | 0.109 | 0.144 | 0.183 |
| Supervised fine-tuning | 0.137 | 0.115 | 0.140 | 0.213 |
| Mean Teacher | 0.128 | 0.110 | 0.127 | 0.326 |
| FixMatch-style | 0.077 | 0.088 | 0.084 | 0.140 |
| Entropy minimization | 0.015 | 0.002 | 0.020 | 0.004 |
| TENT-style (source-free) | 0.015 | 0.005 | 0.033 | 0.087 |
| RSD | 0.142 | 0.130 | 0.156 | 0.379 |
| RSD-boost | 0.140 | 0.126 | 0.148 | 0.375 |
| RSD-boost without U | 0.137 | 0.122 | 0.134 | 0.236 |
| H2: cube-rotated student views | 0.155 | 0.161 | 0.164 | 0.338 |
| H2: cube rotation, support re-imposed | 0.138 | 0.102 | 0.161 | 0.380 |
| H3: reverse direction | 0.145 | 0.201 | 0.182 | 0.299 |
| H3: symmetric (both degraded) | 0.153 | 0.198 | 0.183 | 0.413 |
| H4: teacher without V-averaging | 0.142 | 0.134 | 0.157 | 0.380 |
| p_id = 0 (degraded only) | 0.109 | 0.057 | 0.128 | 0.415 |
| p_id = 1 (no degradation) | 0.143 | 0.121 | 0.159 | 0.232 |

### cross: localisation error per axis (top-|gt| detections, nearest within 10 voxels)

| arm | s.d. z | s.d. y | s.d. x | mean offset z, y, x | particles found within 10 voxels |
|---|---|---|---|---|---|
| Source model | 3.69 | 2.03 | 2.01 | +0.32, +0.45, -0.45 | 0.58 |
| Supervised fine-tuning | 3.80 | 2.00 | 1.97 | +0.40, +0.44, -0.46 | 0.62 |
| Mean Teacher | 3.73 | 2.13 | 2.02 | +0.50, +0.41, -0.44 | 0.61 |
| FixMatch-style | 3.77 | 2.25 | 2.15 | +0.60, +0.41, -0.41 | 0.46 |
| Entropy minimization | 3.86 | 2.35 | 2.46 | +0.63, +0.15, -0.17 | 0.09 |
| TENT-style (source-free) | 4.01 | 2.42 | 2.36 | +0.56, +0.38, -0.10 | 0.11 |
| RSD | 3.75 | 1.99 | 1.97 | +0.41, +0.44, -0.46 | 0.64 |
| RSD-boost | 3.74 | 2.03 | 1.98 | +0.43, +0.44, -0.45 | 0.63 |
| RSD-boost without U | 3.77 | 1.98 | 1.96 | +0.39, +0.46, -0.45 | 0.63 |
| H2: cube-rotated student views | 3.73 | 1.97 | 1.97 | +0.40, +0.45, -0.45 | 0.68 |
| H2: cube rotation, support re-imposed | 3.66 | 2.10 | 2.01 | +0.44, +0.41, -0.39 | 0.62 |
| H3: reverse direction | 3.69 | 2.00 | 1.95 | +0.43, +0.46, -0.44 | 0.69 |
| H3: symmetric (both degraded) | 3.69 | 2.04 | 1.97 | +0.42, +0.42, -0.42 | 0.71 |
| H4: teacher without V-averaging | 3.75 | 2.01 | 1.99 | +0.40, +0.43, -0.44 | 0.64 |
| p_id = 0 (degraded only) | 3.81 | 2.14 | 2.07 | +0.39, +0.43, -0.34 | 0.52 |
| p_id = 1 (no degradation) | 3.76 | 1.99 | 1.97 | +0.38, +0.43, -0.46 | 0.64 |

### cross: teacher quality (H4), AP of the final EMA teacher

| arm | teacher plain | teacher V-avg | V-avg gain | student plain | student V-avg |
|---|---|---|---|---|---|
| Mean Teacher | 0.120 | 0.130 | +0.010 (10/10, p=0.000) | 0.114 | 0.120 |
| RSD | 0.138 | 0.145 | +0.007 (8/10, p=0.023) | 0.137 | 0.140 |
| RSD-boost | 0.132 | 0.143 | +0.011 (9/10, p=0.000) | 0.128 | 0.137 |
| H4: teacher without V-averaging | 0.139 | 0.145 | +0.007 (8/10, p=0.058) | 0.135 | 0.141 |

### cross2f: AP (V-avg) vs matching radius (voxels)

| arm | 2.5 | 3.75 | 5.0 | 7.5 |
|---|---|---|---|---|
| Source model | 0.032 | 0.064 | 0.086 | 0.093 |
| Supervised fine-tuning | 0.025 | 0.055 | 0.073 | 0.080 |
| Mean Teacher | 0.131 | 0.216 | 0.241 | 0.250 |
| FixMatch-style | 0.004 | 0.012 | 0.016 | 0.017 |
| Entropy minimization | 0.000 | 0.000 | 0.001 | 0.001 |
| TENT-style (source-free) | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD | 0.145 | 0.241 | 0.278 | 0.291 |
| RSD-boost | 0.210 | 0.317 | 0.361 | 0.376 |
| RSD-boost without U | 0.051 | 0.091 | 0.116 | 0.124 |
| H2: cube-rotated student views | 0.198 | 0.295 | 0.322 | 0.332 |
| H2: cube rotation, support re-imposed | 0.304 | 0.424 | 0.461 | 0.473 |
| H3: reverse direction | 0.009 | 0.020 | 0.028 | 0.031 |
| H3: symmetric (both degraded) | 0.045 | 0.091 | 0.117 | 0.125 |
| H4: teacher without V-averaging | 0.142 | 0.237 | 0.275 | 0.288 |
| p_id = 0 (degraded only) | 0.244 | 0.358 | 0.402 | 0.415 |
| p_id = 1 (no degradation) | 0.043 | 0.078 | 0.099 | 0.105 |

### cross2f: per-tomogram AP (V-avg, mean over seeds)

| arm | 10003_TS_09 | 10003_TS_24 | 10003_TS_69 | 10003_TS_75 |
|---|---|---|---|---|
| Source model | 0.107 | 0.069 | 0.005 | 0.137 |
| Supervised fine-tuning | 0.093 | 0.056 | 0.004 | 0.118 |
| Mean Teacher | 0.244 | 0.251 | 0.119 | 0.367 |
| FixMatch-style | 0.023 | 0.011 | 0.001 | 0.027 |
| Entropy minimization | 0.002 | 0.000 | 0.000 | 0.001 |
| TENT-style (source-free) | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD | 0.261 | 0.292 | 0.146 | 0.371 |
| RSD-boost | 0.312 | 0.323 | 0.299 | 0.434 |
| RSD-boost without U | 0.142 | 0.109 | 0.012 | 0.172 |
| H2: cube-rotated student views | 0.293 | 0.342 | 0.236 | 0.431 |
| H2: cube rotation, support re-imposed | 0.398 | 0.455 | 0.436 | 0.537 |
| H3: reverse direction | 0.036 | 0.020 | 0.002 | 0.043 |
| H3: symmetric (both degraded) | 0.127 | 0.113 | 0.016 | 0.178 |
| H4: teacher without V-averaging | 0.256 | 0.287 | 0.144 | 0.368 |
| p_id = 0 (degraded only) | 0.355 | 0.415 | 0.306 | 0.470 |
| p_id = 1 (no degradation) | 0.115 | 0.092 | 0.009 | 0.167 |

### cross2f: localisation error per axis (top-|gt| detections, nearest within 10 voxels)

| arm | s.d. z | s.d. y | s.d. x | mean offset z, y, x | particles found within 10 voxels |
|---|---|---|---|---|---|
| Source model | 2.82 | 2.19 | 2.01 | +0.02, +0.06, -0.06 | 0.25 |
| Supervised fine-tuning | 2.85 | 2.32 | 2.00 | +0.04, +0.13, -0.11 | 0.23 |
| Mean Teacher | 2.48 | 1.96 | 1.74 | -0.07, +0.06, -0.07 | 0.46 |
| FixMatch-style | 2.96 | 2.51 | 1.94 | +0.30, +0.34, -0.13 | 0.07 |
| Entropy minimization | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| TENT-style (source-free) | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| RSD | 2.54 | 1.95 | 1.82 | -0.03, +0.11, -0.09 | 0.51 |
| RSD-boost | 2.41 | 1.86 | 1.79 | -0.02, +0.09, -0.11 | 0.56 |
| RSD-boost without U | 2.75 | 2.19 | 1.92 | +0.03, +0.11, -0.11 | 0.30 |
| H2: cube-rotated student views | 2.36 | 1.88 | 1.74 | -0.06, +0.05, -0.09 | 0.53 |
| H2: cube rotation, support re-imposed | 2.26 | 1.78 | 1.65 | -0.02, +0.07, -0.08 | 0.65 |
| H3: reverse direction | 2.91 | 2.54 | 1.91 | +0.18, +0.25, -0.11 | 0.13 |
| H3: symmetric (both degraded) | 2.72 | 2.20 | 1.87 | +0.03, +0.16, -0.10 | 0.32 |
| H4: teacher without V-averaging | 2.56 | 1.96 | 1.85 | +0.01, +0.11, -0.08 | 0.51 |
| p_id = 0 (degraded only) | 2.41 | 1.93 | 1.79 | -0.03, +0.10, -0.07 | 0.60 |
| p_id = 1 (no degradation) | 2.68 | 2.14 | 1.84 | -0.00, +0.16, -0.11 | 0.28 |

### cross2f: teacher quality (H4), AP of the final EMA teacher

| arm | teacher plain | teacher V-avg | V-avg gain | student plain | student V-avg |
|---|---|---|---|---|---|
| Mean Teacher | 0.182 | 0.198 | +0.016 (10/10, p=0.000) | 0.200 | 0.216 |
| RSD | 0.203 | 0.220 | +0.017 (10/10, p=0.000) | 0.218 | 0.241 |
| RSD-boost | 0.293 | 0.313 | +0.021 (10/10, p=0.000) | 0.291 | 0.317 |
| H4: teacher without V-averaging | 0.200 | 0.219 | +0.019 (10/10, p=0.000) | 0.215 | 0.237 |

### cross2: AP (V-avg) vs matching radius (voxels)

| arm | 2.5 | 3.75 | 5.0 | 7.5 |
|---|---|---|---|---|
| Source model | 0.000 | 0.000 | 0.000 | 0.000 |
| Supervised fine-tuning | 0.000 | 0.000 | 0.000 | 0.000 |
| Mean Teacher | 0.000 | 0.000 | 0.000 | 0.000 |
| FixMatch-style | 0.000 | 0.000 | 0.000 | 0.000 |
| Entropy minimization | 0.000 | 0.000 | 0.000 | 0.000 |
| TENT-style (source-free) | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD-boost | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD-boost without U | 0.000 | 0.001 | 0.001 | 0.001 |

### cross2: per-tomogram AP (V-avg, mean over seeds)

| arm | 10003_TS_09 | 10003_TS_24 | 10003_TS_69 | 10003_TS_75 |
|---|---|---|---|---|
| Source model | 0.000 | 0.000 | 0.000 | 0.000 |
| Supervised fine-tuning | 0.000 | 0.000 | 0.000 | 0.000 |
| Mean Teacher | 0.000 | 0.000 | 0.000 | 0.000 |
| FixMatch-style | 0.000 | 0.000 | 0.000 | 0.000 |
| Entropy minimization | 0.000 | 0.000 | 0.000 | 0.000 |
| TENT-style (source-free) | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD | 0.000 | 0.000 | 0.000 | 0.000 |
| RSD-boost | 0.000 | 0.001 | 0.000 | 0.000 |
| RSD-boost without U | 0.002 | 0.002 | 0.000 | 0.001 |

### cross2: localisation error per axis (top-|gt| detections, nearest within 10 voxels)

| arm | s.d. z | s.d. y | s.d. x | mean offset z, y, x | particles found within 10 voxels |
|---|---|---|---|---|---|
| Source model | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| Supervised fine-tuning | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| Mean Teacher | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| FixMatch-style | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| Entropy minimization | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| TENT-style (source-free) | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| RSD | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| RSD-boost | nan | nan | nan | +nan, +nan, +nan | 0.00 |
| RSD-boost without U | nan | nan | nan | +nan, +nan, +nan | 0.01 |

### cross2: teacher quality (H4), AP of the final EMA teacher

| arm | teacher plain | teacher V-avg | V-avg gain | student plain | student V-avg |
|---|---|---|---|---|---|
| Mean Teacher | 0.000 | 0.000 | +0.000 (0/5, p=nan) | 0.000 | 0.000 |
| RSD | 0.000 | 0.000 | +0.000 (0/5, p=nan) | 0.000 | 0.000 |
| RSD-boost | 0.000 | 0.000 | -0.000 (1/5, p=0.305) | 0.000 | 0.000 |

### cross_wide: AP (V-avg) vs matching radius (voxels)

| arm | 2.5 | 3.75 | 5.0 | 7.5 |
|---|---|---|---|---|
| Source model | 0.033 | 0.109 | 0.232 | 0.373 |
| Supervised fine-tuning | 0.032 | 0.112 | 0.239 | 0.381 |
| Mean Teacher | 0.018 | 0.080 | 0.172 | 0.298 |
| FixMatch-style | 0.009 | 0.036 | 0.080 | 0.144 |
| Entropy minimization | 0.002 | 0.006 | 0.012 | 0.016 |
| TENT-style (source-free) | 0.004 | 0.015 | 0.032 | 0.055 |
| RSD | 0.032 | 0.129 | 0.262 | 0.422 |
| RSD-boost | 0.031 | 0.118 | 0.241 | 0.403 |
| RSD-boost without U | 0.033 | 0.112 | 0.242 | 0.385 |
| H3: symmetric (both degraded) | 0.038 | 0.150 | 0.312 | 0.508 |
| H2: cube-rotated student views | 0.035 | 0.138 | 0.278 | 0.446 |

### cross_wide: per-tomogram AP (V-avg, mean over seeds)

| arm | 10426_tomo153 | 10426_tomo154 | 10426_tomo157 | 10426_tomo158 |
|---|---|---|---|---|
| Source model | 0.121 | 0.080 | 0.136 | 0.147 |
| Supervised fine-tuning | 0.124 | 0.075 | 0.138 | 0.191 |
| Mean Teacher | 0.088 | 0.051 | 0.103 | 0.279 |
| FixMatch-style | 0.038 | 0.029 | 0.050 | 0.095 |
| Entropy minimization | 0.005 | 0.000 | 0.018 | 0.000 |
| TENT-style (source-free) | 0.017 | 0.004 | 0.026 | 0.025 |
| RSD | 0.130 | 0.111 | 0.140 | 0.441 |
| RSD-boost | 0.120 | 0.102 | 0.128 | 0.388 |
| RSD-boost without U | 0.120 | 0.091 | 0.137 | 0.222 |
| H3: symmetric (both degraded) | 0.148 | 0.156 | 0.173 | 0.337 |
| H2: cube-rotated student views | 0.141 | 0.125 | 0.153 | 0.331 |

### cross_wide: localisation error per axis (top-|gt| detections, nearest within 10 voxels)

| arm | s.d. z | s.d. y | s.d. x | mean offset z, y, x | particles found within 10 voxels |
|---|---|---|---|---|---|
| Source model | 3.72 | 1.99 | 2.02 | +0.51, +0.37, -0.44 | 0.55 |
| Supervised fine-tuning | 3.75 | 2.04 | 1.95 | +0.47, +0.43, -0.45 | 0.55 |
| Mean Teacher | 3.73 | 2.21 | 2.14 | +0.63, +0.43, -0.41 | 0.47 |
| FixMatch-style | 3.74 | 2.43 | 2.39 | +0.74, +0.42, -0.42 | 0.31 |
| Entropy minimization | 4.20 | 2.59 | 2.35 | +1.36, +0.04, -0.03 | 0.04 |
| TENT-style (source-free) | 4.08 | 2.31 | 2.34 | +0.65, +0.26, -0.20 | 0.09 |
| RSD | 3.73 | 2.01 | 2.02 | +0.46, +0.41, -0.46 | 0.59 |
| RSD-boost | 3.74 | 2.07 | 2.06 | +0.47, +0.37, -0.51 | 0.58 |
| RSD-boost without U | 3.75 | 1.99 | 2.01 | +0.39, +0.37, -0.44 | 0.57 |
| H3: symmetric (both degraded) | 3.65 | 2.04 | 2.03 | +0.49, +0.39, -0.44 | 0.68 |
| H2: cube-rotated student views | 3.69 | 2.05 | 2.05 | +0.58, +0.46, -0.49 | 0.62 |

### cross_wide: teacher quality (H4), AP of the final EMA teacher

| arm | teacher plain | teacher V-avg | V-avg gain | student plain | student V-avg |
|---|---|---|---|---|---|
| Mean Teacher | 0.092 | 0.095 | +0.003 (3/5, p=0.231) | 0.073 | 0.080 |
| RSD | 0.128 | 0.130 | +0.003 (3/5, p=0.349) | 0.128 | 0.129 |
| RSD-boost | 0.125 | 0.126 | +0.002 (3/5, p=0.494) | 0.116 | 0.118 |
