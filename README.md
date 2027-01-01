# tt-h3-quietbox

[![checks](https://github.com/samspineai/tt-h3-quietbox/actions/workflows/ci.yml/badge.svg)](https://github.com/samspineai/tt-h3-quietbox/actions/workflows/ci.yml)

**A 30 second video with voice, made in 41 seconds on a four-chip Tenstorrent QuietBox.**
Shorter clips, where the model makes the voice itself, run at about real time: 15 seconds of video in 18 seconds,
5 seconds in 5.

What the 41 seconds covers: one clip in a running process, weights loaded, voice track already encoded (mean of 6
scenes). A single `qb_make.sh` request for a 30 s clip with a voice track and a sound bed took 50.5 s, and a new
process needs about 13 s more to load the weights. Encoding the voice track runs on the host before that; its time
was not recorded.

This is an add-on kit and a lab notebook for running [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), an
open-weight video model that also makes sound, on a QuietBox (4 Blackhole chips). It sits on top of the H3 pipeline
that ships in [tt-metal](https://github.com/tenstorrent/tt-metal) (`models/tt_dit`). tt-metal's own H3 setups target
32 and 128 chips and clips up to 15 seconds. This kit adds a 4-chip setup and pushes one clip to 30.7 seconds.

Everything here is training-free on our side: no model was trained or fine-tuned. The speed comes from how the model
is run. The notebook also lists what did not work, with numbers, so nobody has to repeat it.

This is an independent project. It is not affiliated with or endorsed by Tenstorrent or MiniMax.

**Where to start.** To make a clip you need only [`kit/`](kit) and the one file in [`patches/`](patches): see
[Running it](#running-it). Everything else is the record: [`docs/NOTEBOOK.md`](docs/NOTEBOOK.md) says what was tried,
[`experiments/`](experiments) holds the dated scripts behind it, and [`results/`](results) the raw timings.

![Six sample scenes, one frame each](media/scenes.png)

Sample clips (AI-generated with MiniMax H3, 640x384, 30.7 s, voice plus sound bed, 48 s each to make):
[teddy](media/teddy.mp4), [pirates](media/pirates.mp4), [robot chef](media/robotchef.mp4),
[penguin](media/penguin.mp4), [space cat](media/spacecat.mp4), [rooftop](media/rooftop.mp4).

![People talking to camera, one frame from each of four clips](media/people.png)

People talking to camera (AI-generated with MiniMax H3, 640x384, none of these people exist):

| Clip | Length | Sound | Seconds to make |
|---|---|---|---|
| [host](media/people_host_30s.mp4) | 30.7 s | Our voice track plus sound bed | 47.2 |
| [grandfather](media/people_grandpa_30s.mp4) | 30.7 s | Our voice track plus sound bed | 46.4 |
| [host, short](media/people_host_15s.mp4) | 15.1 s | Voice and room sound by the model itself | 17.9 |
| [grandfather, short](media/people_grandpa_15s.mp4) | 15.1 s | Voice and room sound by the model itself | 18.1 |

## Results

All times are wall-clock seconds for one finished 30.7 s clip (736 frames, 24 fps, 640x384, our own voice track),
weights already loaded, mean over the same 6 scenes unless noted. One QuietBox, chips at their stock 125 W limit.
The time stops before the mp4 file is written, which takes about 0.5 s more (`export_seconds` in the result files).

| Setting | Seconds per 30.7 s clip | Result file |
|---|---|---|
| **Default**: 3 steps, weights kept on the chips, decoder on the chips | **41.1** (40.5 to 42.7) | `results/f6_ctl.results.json` |
| Default plus a generated sound bed under the voice | **48.0** (47.2 to 49.1) | `results/f6_snd.results.json` |
| Default plus frame skipping in step 1 (a switch, not the default) | 34.1 | `results/f6b_s0t10.results.json` |
| Better look: 8-step adapter, 4 of its 8 steps | 51.5 | `results/c8_s4.results.json` |
| 8-step adapter, all 8 steps | 92.8 | `results/st8.results.json` |
| Full model, 49 steps, full attention | 732 (2 scenes) | `results/stfull.results.json` |

How the default got there, one change at a time (same clip length and size). The first four rows are one scene
(teddy) and one warm run each, from `results/day1_l1.json`, `results/day1_l2.json`, `results/day1_fourstep.json` and
`results/day1_dense1.json`. The last row is the 6-scene mean.

| Change | Seconds per clip |
|---|---|
| 8-step adapter, 8-bit weights, neighbor-only attention, 1 link between chips | 94.6 |
| 2 links between chips | 91.8 (one warm run; the other runs in the same two files spread wider than this step) |
| 4-step adapter | 54.6 |
| Full attention on step 1 only (keeps the room from drifting) | 58.4 |
| Decoder, stitching and color conversion on the chips | 54.3 to 56.8 (notebook figure; these runs are not in `results/`) |
| Weights stay on the chips between clips, and 3 of the adapter's 4 trained noise levels | 41.1 |

The full 49-step model was not better to look at than the 8-step adapter, and it was 8 times slower.

Shorter clips, with no voice track from us: the model makes the voice and the room sound itself, from the words in
the prompt. Same adapter and 3 steps, full attention on every step, 640x384, weights already loaded.

| Clip length | Seconds per clip | Result file |
|---|---|---|
| 5.2 s | **4.9** | `results/make_check_1228.json` |
| 10.1 s | **10.7** | `results/make_check_1228.json` |
| 15.1 s | **18.0** (17.9 to 18.1; 18.6 to 18.8 on a later rerun with warmer chips) | `results/native15_full.results.json` |
| 15.1 s, all 4 steps | 23.3 | `results/native15_full4.results.json` |
| 15.1 s, better look (8-step adapter, 4 of 8) | 26.0 (first clip) | `results/make_check_1228.json` |

Speech-to-text (Whisper large-v3-turbo, `tools/check.py`) heard 97 percent of the scripted words in each of the two
15 s clips. Its misses were spellings, such as "40" for "forty". No word score was recorded for the 5 and 10 s clips.
Nobody has listened to these clips yet: the check is speech-to-text plus frame sheets. At 30.7 s the model's own voice repeats and garbles words (H3 was built for clips up to 15 s), so
30 s clips use a voice track you supply.

## What the kit does

1. **A 4-chip setup for H3.** A small patch adds a 4x1 ring preset to tt-metal's H3 pipeline (the model is split
   across the 4 chips, 2 links per chip pair).
2. **Clips past 15 seconds.** Neighbor-only attention (`qb_local.py`): each part of the clip looks at about 4.4 s
   either side instead of the whole clip. Step 1 uses full attention so the room stays the same for 30 seconds.
3. **Fewer steps.** A public few-step adapter, run on 3 of its 4 trained noise levels.
4. **Nothing reloaded between clips** (`qb_resident.py`): all stages stay on the chips, text model in 8-bit so it fits.
5. **Decoder on the chips** (`qb_vae.py`): each chip decodes and stitches one time slice.
6. **Sound two ways.** Up to 15 s the model makes the voice and the room sound itself. For 30 s clips your own
   voice recording is held fixed as the soundtrack and the picture is drawn to match it (`qb_lock.py`).
7. **Sound bed** (`qb_bed.py`): the same model first makes a sounds-only track for the scene, mixed quietly under
   the voice.
8. **Frame skipping** (`qb_fis.py`): in step 1, most layers work on every third frame. Optional.
9. **One command per clip** (`qb_make.sh`): prompt, length, look, seed, start picture and voice track as plain
   options. It only sets the settings the tests below set by hand.
10. **Tools**: a per-operation profiler (`qb_prof.py`), a per-second power and clock logger (`qb_power.py`), scoring
   scripts in `tools/`.

## Layout

| Folder | What is in it |
|---|---|
| `kit/` | The add-on modules, the one-clip command `qb_make.sh`, the benchmark script `qb_fast30.sh`, scene definitions `cases.json`, eight voice tracks in `lock/` |
| `patches/` | Our 63-line change to two tt-metal files (the 4-chip preset and two small fixes) |
| `experiments/` | The script behind each test in the notebook, as it was run |
| `tools/` | Scoring, sound checks, frame sheets, joining clips into a long scene |
| `results/` | Raw result files (timings, settings, per-operation profiles) for the runs quoted here |
| `docs/` | [NOTEBOOK.md](docs/NOTEBOOK.md) (what worked, what did not), [SWITCHES.md](docs/SWITCHES.md) (every setting) |
| `media/` | Ten sample clips and two frame sheets |

## Running it

You need a QuietBox with 4 Blackhole chips and a source build of tt-metal **v0.84.0** (main of 2026-12-02). The
kit also runs unchanged on the nightly `v0.86.0-dev20261219`, with the same patch and at the same speed.

Do tt-metal's own H3 setup first (`models/tt_dit/models/MiniMaxH3.md` in their tree), including the `diffusers`
commit it pins: `--voice` needs it.

```bash
cd $TT_METAL_HOME && git apply /path/to/tt-h3-quietbox/patches/tt-metal-v0.84.0-h3-4chip.patch
```

Get the model and the adapter yourself (they are not included, see Licenses):

- `MiniMaxAI/MiniMax-H3` in your Hugging Face cache.
- `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` from `lightx2v/Minimax-h3-Turbo`, in a folder you name in
  `QB_H3_ASSETS`.

Then:

```bash
export TT_METAL_HOME=/path/to/tt-metal QB_H3_HOME=/path/to/tt-h3-quietbox/kit QB_H3_ASSETS=/path/to/adapters
```

### Make one clip

Up to 15 seconds, the model makes the voice and the room sound itself. Put the spoken words in the prompt, in quotes:

```bash
$QB_H3_HOME/qb_make.sh --seconds 15 --prompt 'A close-up of a woman on a sofa. She looks into the camera and says clearly, "Hello from four small chips."'
```

For 30 seconds, give it your own voice recording (any wav or flac). `--bed` adds a quiet sounds-only track under it:

```bash
$QB_H3_HOME/qb_make.sh --seconds 30 --prompt-file scene.txt --voice voice.wav --bed "An empty kitchen. A fridge hums. Nobody speaks."
```

For a 30 s clip the prompt should say that the speech audio is provided and repeat the words being spoken (see the
`people30` prompts in `kit/cases.json`). Clips land in `$QB_H3_HOME/runs/<name>/`.

| Option | Default | What it does |
|---|---|---|
| `--prompt` or `--prompt-file` | (required) | The scene. |
| `--seconds` | 15 | 5, 10, 15 or 30. |
| `--voice` | none | Your own soundtrack. The picture is drawn to match it. Needed for clear speech at 30 s. |
| `--bed` | none | With `--voice`: a sounds-only prompt (an empty scene, its sounds, nobody speaks). |
| `--look` | fast | `fast` = 4-step adapter, 3 steps. `better` = 8-step adapter, 4 of its 8 steps: sharper, more movement, slower. |
| `--attention` | auto | `full`, `window`, or `auto` (full up to 15 s, neighbor window at 30 s). |
| `--seed` | 1 | Starting noise. The same seed and settings give the same clip. |
| `--takes` | 1 | How many clips to make, seeds counting up. The second take on is the fast, warm case. |
| `--image` | none | A start picture; the clip begins on it. Slower, weights are swapped per stage. |
| `--size` | 640x384 | Other sizes use the older decode path. Only 512x512 was checked. |
| `--name` | clip | Output folder under `runs/`. |
| `--dry-run` | | Print the settings and write the case file without touching the chips. |

`--look better` needs `minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors` from the same adapter repository.
Any other setting in [SWITCHES.md](docs/SWITCHES.md) can be exported first and is passed through.

### Run the benchmark scenes

```bash
$QB_H3_HOME/qb_fast30.sh fixed6 myrun
```

Clips and `results.json` land in `$QB_H3_HOME/runs/myrun`. `fixed6` is the six scenes behind the results table;
`people30` is the two people clips above. The 15 s test is `experiments/qb_native15.sh`.

**Status of this copy:** the code is what produced the numbers above, with folder paths turned into the three
settings shown and two unrelated experiment hooks removed. On 2026-12-28 the `kit/` folder as it is here was copied
to a clean folder on the QuietBox and every `qb_make.sh` option was run: 17 clips, no errors
(`results/make_check_1228.json`). `qb_fast30.sh people30` and `experiments/qb_native15.sh full` were run from the
same copy, and their clips are byte-for-byte the same files as the originals (no file hashes are kept in this
repository). The older scripts in `experiments/`
have not been run again since the cleanup.

## Status against tt-metal today

Checked against tt-metal main on 2026-12-27.

| Topic | tt-metal main | This kit |
|---|---|---|
| H3 chip counts | 32 and 128 chips | 4 chips |
| Longest clip | 15 s | 30.7 s per clip, chained to 3 minutes |
| Attention for long clips | Block-sparse attention added in mid December, for 32 chips | A simpler neighbor window, on the 12-02 release |
| Code base | Moving fast, internal interfaces changed on 12-17 | Built on v0.84.0; runs unchanged on the 12-19 nightly, same patch, same speed |

## Limits

- Draft quality: 640x384, and the 3-step look is softer than the 8-step adapter's.
- At 30 s the voice track is supplied by you, because the model's own voice repeats and garbles words past 15 s.
  The sound bed fits the scene but is not timed to the picture.
- The model picks its own voice, and nothing here keeps it the same from clip to clip. To keep one voice, supply
  the track.
- With few steps, scenes with two people sometimes draw one person twice (1 of 8 clips in our test at 4 steps).
- Long chained scenes hold characters and set, but colors drift richer clip by clip.
- All numbers are from one machine and one tt-metal release.

## Ideas to try

Pull requests and forks are welcome. Things we did not get to:

1. Port the kit to current tt-metal and compare our window with the new block-sparse attention on 4 chips.
2. A small trained latent enlarger, so most steps can run at half size (the untrained version failed, see notebook).
3. One fused program for the windowed attention (ours is built from slices; in the 12-18 profile, with the 8-step adapter and
   the window on every step, that took 8 percent of the denoise time).
4. Give each chip its own time slice of the clip instead of splitting the model across chips.
5. Pad prompts to one fixed length so every clip runs warm.
6. Sound effects timed to the picture.
7. Higher resolutions with all weights resident (896x512 works but more slowly: 123 s with the 4-step adapter, one scene,
   measured with weights reloaded per clip and the decoder stitch on the host).

## Licenses and credits

- The code in this repository is Apache-2.0 (see `LICENSE`).
- tt-metal is by Tenstorrent, Apache-2.0. The patch in `patches/` is a change to their files.
- MiniMax H3 weights are under the MiniMax H3 community license. They are not included. Read that license before you
  use the model. The sample clips and the voice tracks' encoded form are outputs of that model and are AI-generated.
- The few-step adapters are by lightx2v, under the same model license. Not included.
- The voices in the 30 s samples were made with Kokoro, an open text-to-speech model. The voices in the 15 s samples
  were made by H3 itself.
- H3's license asks that what you publish is marked as machine-made. The people clips carry a small label in the
  picture.

## Checks without hardware

```bash
pip install pytest && python -m pytest tests -q
```

Every test should pass in a few seconds. They cover file syntax, links and stray machine paths, not behavior on a
chip. [AGENTS.md](AGENTS.md) is a short guide for coding agents: what to run first and what needs hardware.
