### breakout: human-normalized score (CleanRL / openrlbenchmark; random 1.7, human 30.5)

Mean HNS over episodes ± std. error; 1.0 = human, 0.0 = random. Raw mean score in brackets.

| case | baseline | frame_drop_0.1 | input_delay_1 | frame_drop_0.1_input_delay_1 | mean over models |
|---|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 0.212 ± 0.044 [7.8] | 0.170 ± 0.034 [6.6] | 0.028 ± 0.006 [2.5] | 0.056 ± 0.005 [3.3] | 0.116 |
| frame_drop 0.1, input_delay 0 | 0.163 ± 0.039 [6.4] | 0.226 ± 0.039 [8.2] | 0.049 ± 0.017 [3.1] | 0.052 ± 0.007 [3.2] | 0.122 |
| frame_drop 0.25, input_delay 0 | 0.139 ± 0.058 [5.7] | 0.215 ± 0.026 [7.9] | 0.097 ± 0.035 [4.5] | 0.049 ± 0.003 [3.1] | 0.125 |
| frame_drop 0.5, input_delay 0 | 0.170 ± 0.057 [6.6] | 0.160 ± 0.026 [6.3] | 0.042 ± 0.014 [2.9] | 0.045 ± 0.009 [3.0] | 0.104 |
| frame_drop 0, input_delay 1 | 0.073 ± 0.028 [3.8] | 0.062 ± 0.031 [3.5] | 0.035 ± 0.010 [2.7] | 0.045 ± 0.007 [3.0] | 0.054 |
| frame_drop 0, input_delay 2 | 0.115 ± 0.032 [5.0] | 0.056 ± 0.044 [3.3] | 0.059 ± 0.016 [3.4] | 0.052 ± 0.010 [3.2] | 0.070 |
| frame_drop 0, input_delay 4 | -0.021 ± 0.012 [1.1] | 0.007 ± 0.018 [1.9] | 0.045 ± 0.024 [3.0] | 0.042 ± 0.003 [2.9] | 0.018 |
| **mean over cases** | **0.122** | **0.128** | **0.051** | **0.049** | |
