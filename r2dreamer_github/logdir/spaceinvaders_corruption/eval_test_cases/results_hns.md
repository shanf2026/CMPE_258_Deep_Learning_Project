### spaceinvaders: human-normalized score (CleanRL / openrlbenchmark; random 148.0, human 1668.7)

Mean HNS over episodes ± std. error; 1.0 = human, 0.0 = random. Raw mean score in brackets.

| case | baseline | frame_drop_0.1 | input_delay_1 | frame_drop_0.1_input_delay_1 | mean over models |
|---|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 0.147 ± 0.020 [372.0] | 0.136 ± 0.031 [354.5] | 0.115 ± 0.018 [323.5] | 0.156 ± 0.021 [385.5] | 0.139 |
| frame_drop 0.1, input_delay 0 | 0.066 ± 0.014 [248.0] | 0.225 ± 0.038 [490.0] | 0.092 ± 0.022 [288.0] | 0.226 ± 0.020 [491.5] | 0.152 |
| frame_drop 0.25, input_delay 0 | 0.134 ± 0.022 [351.5] | 0.214 ± 0.036 [473.0] | 0.152 ± 0.026 [379.5] | 0.118 ± 0.029 [327.5] | 0.154 |
| frame_drop 0.5, input_delay 0 | 0.101 ± 0.014 [301.0] | 0.138 ± 0.033 [358.5] | 0.075 ± 0.013 [261.5] | 0.115 ± 0.034 [323.5] | 0.107 |
| frame_drop 0, input_delay 1 | 0.125 ± 0.018 [337.5] | 0.170 ± 0.031 [407.0] | 0.105 ± 0.022 [307.5] | 0.095 ± 0.021 [292.0] | 0.124 |
| frame_drop 0, input_delay 2 | 0.086 ± 0.021 [279.5] | 0.170 ± 0.046 [406.5] | 0.160 ± 0.025 [392.0] | 0.200 ± 0.043 [452.5] | 0.154 |
| frame_drop 0, input_delay 4 | 0.148 ± 0.037 [373.5] | 0.159 ± 0.039 [389.5] | 0.150 ± 0.026 [376.0] | 0.138 ± 0.031 [358.5] | 0.149 |
| **mean over cases** | **0.115** | **0.173** | **0.121** | **0.150** | |
