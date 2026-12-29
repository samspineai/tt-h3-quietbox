# Settings

All settings are environment variables. `kit/qb_fast30.sh` sets the defaults listed under "Main settings".
`kit/qb_make.sh` sets the same variables from plain options, one clip at a time.

## qb_make.sh options

| Option | Settings it sets |
|---|---|
| `--seconds 5, 10, 15` | 124, 243 or 362 frames. `QB_MAX_FRAMES` and `QB_AUDIO_ROWS` left at tt-metal's values. |
| `--seconds 30` | 736 frames, `QB_MAX_FRAMES=736 QB_AUDIO_ROWS=2464`. |
| `--attention auto` | Up to 15 s: `QB_LOCAL_CHUNK=0` (full attention). 30 s: `QB_LOCAL_CHUNK=31 QB_LOCAL_CTX=31`, full attention on step 1. |
| `--look fast` | 4-step adapter, `QB_SIGMA_IDX=0,1,3` (3 steps). |
| `--look better` | 8-step adapter, `QB_SIGMA_IDX=0,2,5,7` (4 steps). |
| no `--voice` | No `"lock"` in the case and `QB_AUDIO_LOCK` unset: the model makes the sound. |
| `--voice file` | The file is resampled to 32 kHz stereo, cut or padded to the clip length, encoded with `qb_lock_encode.py` (CPU, under a minute) and used as the case's `"lock"`, with `QB_AUDIO_LOCK` set to it so the lock is installed. |
| `--bed "..."` | `QB_BED=1` and the text as the case's `"bed"` prompt. |
| `--image file` | The case's `"image"`, with `QB_CORESIDENT=0 QB_TE8=0` so the start picture fits. |
| `--size WxH` other than 640x384 | `QB_VAE_LOCAL=0 QB_VAE_OUT=uint8 QB_CORESIDENT=0 QB_TE8=0` (the older decode path). |
| `--seed`, `--takes` | The case's `"seed"`; one case per take, seeds counting up. |

Always set: `QB_QUANT=w8` (unless you export another value), `QB_KEEP_CANVAS=1`, and at 640x384 without a start
picture `QB_VAE_LOCAL=1 QB_VAE_OUT=yuv420 QB_CORESIDENT=1 QB_TE8=1`. Anything else you export (`QB_LINKS`, `QB_FIS`,
`QB_CRF`, `QB_PROF_REP`, `QB_BED_DB`) is passed through.

## Main settings

| Setting | Default | What it does |
|---|---|---|
| `QB_H3_HOME` | (required) | Folder that holds the kit (modules, cases.json, lock/, runs/). |
| `TT_METAL_HOME` | (required) | Your tt-metal source build (v0.84.0 or `v0.86.0-dev20261219`), with the patch applied. |
| `QB_H3_ASSETS` | (required) | Folder that holds the few-step adapter files. |
| `QB_CHIP_LOCK` | /tmp/tt_chips.lock | Lock file so two runs never use the chips at once. |
| `QB_LINKS` | 2 | Links used between each pair of chips. 1 is tt-metal's preset value. |
| `QB_QUANT` | w8 in qb_fast30.sh | 8-bit weights for the large linear layers. |
| `QB_LOCAL_CHUNK / QB_LOCAL_CTX` | 31 / 31 in qb_fast30.sh | Neighbor-only attention: part size and how far each part sees. QB_LOCAL_CHUNK=0 is full attention. |
| `QB_LOCAL_DENSE_STEPS` | 1 | How many first steps use full attention. 99 = every step. |
| `QB_CORESIDENT / QB_TE8` | 1 / 1 in qb_fast30.sh | Keep all stages on the chips between clips, text model in 8-bit so it fits. Set both to 0 for chained clips with a start picture. |
| `QB_SIGMA_IDX` | 0,1,3 in qb_fast30.sh | Which of the adapter's trained noise levels to run. Empty = all of them. |
| `QB_VAE_LOCAL / QB_VAE_OUT` | 1 / yuv420 in qb_fast30.sh | Decode, stitch and convert color on the chips. Old path: 0 / uint8. |
| `QB_BED / QB_BED_DB` | 1 / 20.5 | Sound bed pre-pass and how far under the voice it is mixed (dB). Needs a "bed" prompt in the case. |
| `QB_FIS / QB_FIS_STEPS / QB_FIS_TAIL` | off | Frame skipping. Best found: QB_FIS=3 QB_FIS_STEPS=0 QB_FIS_TAIL=10 (34.1 s). |
| `QB_CASES / QB_REPS` | all / 99 | Limit a run to some case ids, or to fewer repeats per case. |
| `QB_PROF_REP` | off | Repeat number to profile per operation. |
| `QB_SAVE_LAST / QB_CRF` | off / tt-metal's | Save each clip's last frame for chaining; mp4 quality of our own export. |

## Every setting read by the code

Generated from the source. The note is the comment on the line that reads the setting, where there is one.

| Setting | Read in | Default in code | Note from the source |
|---|---|---|---|
| `QB_AUDIO_LOCK` | qb_lock.py |  |  |
| `QB_AUDIO_ROWS` | qb_h3_bench.py |  | 12-17: 30 s needs a bigger audio arena (15 s default is 1216 rows) |
| `QB_AUDIO_SOFT` | qb_lock.py |  |  |
| `QB_BED` | qb_bed.py | 0 |  |
| `QB_BED_DB` | qb_bed.py | 20.5 |  |
| `QB_BED_MAX_GAIN` | qb_bed.py | 3.0 |  |
| `QB_BED_SIZE` | qb_bed.py | 256 |  |
| `QB_CASES` | qb_h3_bench.py |  | test runs: limit cases |
| `QB_CORESIDENT` | qb_resident.py |  |  |
| `QB_CRF` | qb_h3_bench.py |  | 12-21: finer file compression for clips people watch (TT's exporter is crf 23 veryfast) |
| `QB_FIS` | qb_fis.py | 0 |  |
| `QB_FIS_DENSE_LAST` | qb_fis.py | 1 |  |
| `QB_FIS_HEAD` | qb_fis.py | 2 |  |
| `QB_FIS_IDENTITY` | qb_fis.py |  | debug: my code path, rows left in the model's own order |
| `QB_FIS_PROBE` | qb_fis.py |  |  |
| `QB_FIS_PROBE_BLOCKS` | qb_fis.py | 1,5,12,20,28,36,44,48 |  |
| `QB_FIS_STEPS` | qb_fis.py |  |  |
| `QB_FIS_TAIL` | qb_fis.py | 3 |  |
| `QB_FIS_TIME` | qb_fis.py |  |  |
| `QB_LINKS` | qb_h3_bench.py | 2 |  |
| `QB_LOCAL_ANCHOR` | qb_local.py | 0 |  |
| `QB_LOCAL_CAUSAL` | qb_local.py |  |  |
| `QB_LOCAL_CHUNK` | qb_local.py | 0 |  |
| `QB_LOCAL_CTX` | qb_local.py | 0 |  |
| `QB_LOCAL_DENSE_STEPS` | qb_local.py | 1 | DEFAULT 1 since 12-18 |
| `QB_LOCAL_MEM_CTX` | qb_local.py | str(CTX |  |
| `QB_LOCAL_MEM_STRIDE` | qb_local.py | 0 |  |
| `QB_LOCAL_TILES` | qb_attn_patch.py, qb_h3_bench.py |  |  |
| `QB_MAX_FRAMES` | qb_h3_bench.py |  | 12-17: lift TT's 15 s serving limit (362 frames) |
| `QB_NUM_FRAMES` | qb_h3_bench.py | case["num_frames | 12-19: QB_NUM_FRAMES overrides the case length (conveyor tick runs) |
| `QB_OPTIME` | qb_optime.py |  |  |
| `QB_OPTIME_CALLER` | qb_optime.py | 1 | key ops by the tt_dit / qb_ line that called them |
| `QB_OPTIME_DECODE` | qb_optime.py | 1 |  |
| `QB_PROF_REP` | qb_prof.py |  |  |
| `QB_Q8_LAYERS` | qb_quant.py, qb_resident.py | to_qkv,ff1,ff2 |  |
| `QB_QUANT` | qb_quant.py |  |  |
| `QB_REPS` | qb_h3_bench.py | 99 | test runs: limit runs per case (cold + warm) |
| `QB_SAVE_LAST` | qb_h3_bench.py |  | 12-21: the clip's last frame, lossless, for the next clip of a chain |
| `QB_SIGMA_IDX` | qb_h3_bench.py |  |  |
| `QB_SKETCH_PIXEL` | qb_sketch.py |  |  |
| `QB_STEPS` | qb_h3_bench.py | case["steps | 12-20: QB_STEPS overrides the scheduler points (forwards = points - 1) |
| `QB_TE8` | qb_resident.py |  |  |
| `QB_TIME_ATTN` | qb_attn_patch.py, qb_h3_bench.py |  | attention timing only inside the denoiser, only for 'a*' cases |
| `QB_VAE_AXIS` | qb_vae.py |  |  |
| `QB_VAE_LOCAL` | qb_vae.py |  |  |
| `QB_VAE_OUT` | qb_h3_bench.py | uint8 |  |
| `QB_VAE_OVERLAP` | qb_vae.py | 64 |  |
| `QB_VAE_RESIDENCY` | qb_resident.py |  |  |
| `QB_VAE_TILE` | qb_vae.py | 0 |  |
| `QB_VSA_SPARSITY` | qb_h3_bench.py |  | 12-17: TT's video sparse attention, training-free (gate weights zero) |
