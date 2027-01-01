# Result files

One `<run>.results.json` per run: settings, per-clip timings (`request_seconds`), stage times, and any errors.
`<run>.scores.jsonl` holds picture and sound scores where they were computed. `day1_*.json` are the 12-18 profile, attention and drift tests.
Times are seconds per 30.7 s clip at 640x384.

Two fields in files written before 2027-01-01 are stale. `placement` always says "stages evicted (coresident=False)",
also for runs that kept the weights on the chips: read the `resident` field of each row instead. `cold` is true on
every repeat 0, also when the process had already run that clip length. `kit/qb_h3_bench.py` now writes both from the
real settings (`cold` means the first request at that clip length and size in the process). No result file was changed.

| Run | Clips | Mean s | Min | Max | Steps | What it is |
|---|---|---|---|---|---|---|
| `c8_s3` | 6 | 40.4 | 39.7 | 41.8 | 3 | 8-step adapter, 3 of 8 steps. |
| `c8_s4` | 6 | 51.5 | 50.9 | 53.6 | 4 | 8-step adapter, 4 of 8 steps. |
| `c8_s4f` | 6 | 42.4 | 41.7 | 43.9 | 4 | 8-step adapter, 4 of 8 + frame skipping in step 1. |
| `c8_s5` | 6 | 60.8 | 60.2 | 62.7 | 5 | 8-step adapter, 5 of 8 steps. |
| `c8_s6` | 6 | 67.1 | 65.5 | 69.1 | 6 | 8-step adapter, 6 of 8 steps. |
| `combo_a` | 6 | 41.4 | 40.5 | 42.6 | 3 | First run of what became the default (resident weights + 3 steps). |
| `combo_b` | 6 | 39.3 | 37.1 | 40.7 | 3 | Default plus the cheaper step 1 (window of 8 frames + every 4th frame). |
| `combo_b_w` | 6 | 37.9 | 37.1 | 40.1 | 3 | Same as combo_b, warm repeat. |
| `ctl_w` | 3 | 57.3 | 56.8 | 57.7 | 4 | Same-day control of the older default (4 steps, weights reloaded per clip). |
| `f6_ctl` | 6 | 41.1 | 40.5 | 42.7 | 3 | The default: 4-step adapter on 3 of its noise levels, weights resident, decoder on chips. 6 scenes. |
| `f6_snd` | 6 | 48.0 | 47.2 | 49.1 | 3 | The default with the sound bed. 6 scenes. |
| `f6b_s0` | 6 | 32.2 | 31.6 | 34.2 | 3 | Frame skipping in step 1, last 3 layers plain. |
| `f6b_s01` | 6 | 27.1 | 26.5 | 29.5 | 3 | Frame skipping in steps 1 and 2. |
| `f6b_s0t10` | 6 | 34.1 | 33.5 | 36.2 | 3 | Frame skipping in step 1, every 3rd frame, last 10 layers plain (best). |
| `f6b_s1` | 6 | 37.0 | 36.3 | 39.3 | 3 | Frame skipping in the middle step only. |
| `fis_probe` | 1 | 98.9 | 98.9 | 98.9 | 3 | Probe run that measures the frame skipping error per layer. |
| `mem_s4c8` | 3 | 54.9 | 52.8 | 56.2 | 4 | Cheaper step 1 alone, 4 steps. |
| `people30` | 8 | 48.4 | 46.4 | 52.8 | 3 | People talking to camera, the default with the sound bed. 4 scenes x 2 seeds. |
| `res_te8` | 3 | 51.7 | 50.7 | 53.4 | 4 | Weights resident + 8-bit text model, 4 steps. |
| `sd_s4` | 6 | 51.6 | 50.9 | 53.7 | 4 | Two-person scenes on new seeds, 4 of 8 steps. |
| `sd_st8` | 6 | 94.9 | 94.2 | 97.0 | 8 | Two-person scenes on new seeds, all 8 steps. |
| `sig_013` | 3 | 48.1 | 47.5 | 48.3 | 3 | 3 steps on trained noise levels 0,1,3 (weights reloaded per clip). |
| `sig_023` | 3 | 48.0 | 47.6 | 48.3 | 3 | 3 steps on trained noise levels 0,2,3. |
| `sig_03` | 3 | 38.5 | 38.1 | 38.8 | 2 | 2 steps on trained noise levels 0,3 (not usable). |
| `st4` | 6 | 49.0 | 47.7 | 51.7 | 4 | 4-step adapter, all 4 steps. |
| `st8` | 6 | 92.8 | 92.0 | 93.9 | 8 | 8-step adapter, all 8 steps. |
| `steps2` | 6 | 37.7 | 36.9 | 38.0 | 2 | Plain shorter step grid, 2 steps. |
| `steps3` | 6 | 45.9 | 44.6 | 46.7 | 3 | Plain shorter step grid, 3 steps. |
| `stfull` | 2 | 732.3 | 723.6 | 741.1 | 49 | Full model, 49 steps, full attention, 2 scenes. |

Shorter clips, sound by the model (no voice track). Times are seconds per 15.1 s clip at 640x384, second clip at
this length.

| Run | Clips | Mean s | Min | Max | Steps | What it is |
|---|---|---|---|---|---|---|
| `native15_full` | 2 | 18.0 | 17.9 | 18.1 | 3 | Full attention on every step. What `qb_make.sh` uses up to 15 s. |
| `native15_win` | 2 | 17.6 | 17.6 | 17.7 | 3 | The 30 s neighbor window. |
| `native15_full4` | 2 | 23.3 | 23.3 | 23.4 | 4 | Full attention, all 4 steps. |

`newer_tt_metal_1228.json` compares the kit on tt-metal v0.84.0 and on the nightly `v0.86.0-dev20261219` (same box,
same day).

`make_check_1228.json` lists the 17 clips made when every `qb_make.sh` option was run from a clean copy of `kit/`.
