### Mean score (± std. error over episodes)

| case | baseline | frame_drop_0.1 | input_delay_1 | frame_drop_0.1_input_delay_1 |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 7.8 ± 1.3 | 6.6 ± 1.0 | 2.5 ± 0.2 | 3.3 ± 0.2 |
| frame_drop 0.1, input_delay 0 | 6.4 ± 1.1 | 8.2 ± 1.1 | 3.1 ± 0.5 | 3.2 ± 0.2 |
| frame_drop 0.25, input_delay 0 | 5.7 ± 1.7 | 7.9 ± 0.8 | 4.5 ± 1.0 | 3.1 ± 0.1 |
| frame_drop 0.5, input_delay 0 | 6.6 ± 1.6 | 6.3 ± 0.7 | 2.9 ± 0.4 | 3.0 ± 0.3 |
| frame_drop 0, input_delay 1 | 3.8 ± 0.8 | 3.5 ± 0.9 | 2.7 ± 0.3 | 3.0 ± 0.2 |
| frame_drop 0, input_delay 2 | 5.0 ± 0.9 | 3.3 ± 1.3 | 3.4 ± 0.5 | 3.2 ± 0.3 |
| frame_drop 0, input_delay 4 | 1.1 ± 0.3 | 1.9 ± 0.5 | 3.0 ± 0.7 | 2.9 ± 0.1 |

### Episodes that hit the time limit (stalled) / mean episode length

| case | baseline | frame_drop_0.1 | input_delay_1 | frame_drop_0.1_input_delay_1 |
|---|---|---|---|---|
| frame_drop 0, input_delay 0 | 2/10 / 5688 | 3/10 / 8942 | 3/10 / 8250 | 8/10 / 21697 |
| frame_drop 0.1, input_delay 0 | 6/10 / 16351 | 3/10 / 9299 | 4/10 / 10950 | 8/10 / 21762 |
| frame_drop 0.25, input_delay 0 | 4/10 / 11130 | 4/10 / 11627 | 5/10 / 13628 | 9/10 / 24349 |
| frame_drop 0.5, input_delay 0 | 5/10 / 13884 | 1/10 / 3162 | 1/10 / 2917 | 9/10 / 24385 |
| frame_drop 0, input_delay 1 | 5/10 / 13727 | 1/10 / 3205 | 2/10 / 5582 | 8/10 / 21667 |
| frame_drop 0, input_delay 2 | 8/10 / 21651 | 1/10 / 3120 | 0/10 / 278 | 7/10 / 18986 |
| frame_drop 0, input_delay 4 | 9/10 / 24498 | 2/10 / 5829 | 1/10 / 2994 | 9/10 / 24327 |
