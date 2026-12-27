# tt-h3-quietbox

**A 30 second video with voice, made in 41 seconds on a four-chip Tenstorrent QuietBox.**

This is an add-on kit and a lab notebook for running [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), an
open-weight video model that also makes sound, on a QuietBox (4 Blackhole chips). It sits on top of the H3 pipeline
that ships in [tt-metal](https://github.com/tenstorrent/tt-metal) (`models/tt_dit`). tt-metal's own H3 setups target
32 and 128 chips and clips up to 15 seconds. This kit adds a 4-chip setup and pushes one clip to 30.7 seconds.

Everything here is training-free on our side: no model was trained or fine-tuned. The speed comes from how the model
is run. The notebook also lists what did not work, with numbers, so nobody has to repeat it.

This is an independent project. It is not affiliated with or endorsed by Tenstorrent or MiniMax.

![Six sample scenes, one frame each](media/scenes.png)

Sample clips (AI-generated with MiniMax H3, 640x384, 30.7 s, voice plus sound bed, 48 s each to make):
[teddy](media/teddy.mp4), [pirates](media/pirates.mp4), [robot chef](media/robotchef.mp4),
[penguin](media/penguin.mp4), [space cat](media/spacecat.mp4), [rooftop](media/rooftop.mp4).

## Results

All times are wall-clock seconds for one finished 30.7 s clip (736 frames, 24 fps, 640x384, our own voice track),
weights already loaded, mean over the same 6 scenes unless noted. One QuietBox, chips at their stock 125 W limit.

| Setting | Seconds per 30.7 s clip | Result file |
|---|---|---|
| **Default**: 3 steps, weights kept on the chips, decoder on the chips | **41.1** (40.5 to 42.7) | `results/f6_ctl.results.json` |
| Default plus a generated sound bed under the voice | **48.0** (47.2 to 49.1) | `results/f6_snd.results.json` |
| Default plus frame skipping in step 1 (a switch, not the default) | 34.1 | `results/f6b_s0t10.results.json` |
| Better look: 8-step adapter, 4 of its 8 steps | 51.5 | `results/c8_s4.results.json` |
| 8-step adapter, all 8 steps | 92.8 | `results/st8.results.json` |
| Full model, 49 steps, full attention | 732 (2 scenes) | `results/stfull.results.json` |

How the default got there, one change at a time (same clip length and size):

| Change | Seconds per clip |
|---|---|
| 8-step adapter, 8-bit weights, neighbour-only attention, 1 link between chips | 94.6 |
| 2 links between chips | 91.8 |
| 4-step adapter | 54.6 |
| Full attention on step 1 only (keeps the room from drifting) | 58.4 |
| Decoder, stitching and colour conversion on the chips | 54.3 to 56.8 |
| Weights stay on the chips between clips, and 3 of the adapter's 4 trained noise levels | 41.1 |

The full 49-step model was not better to look at than the 8-step adapter, and it was 8 times slower.

## What the kit does

1. **A 4-chip setup for H3.** A small patch adds a 4x1 ring preset to tt-metal's H3 pipeline (the model is split
   across the 4 chips, 2 links per chip pair).
2. **Clips past 15 seconds.** Neighbour-only attention (`qb_local.py`): each part of the clip looks at about 4.4 s
   either side instead of the whole clip. Step 1 uses full attention so the room stays the same for 30 seconds.
3. **Fewer steps.** A public few-step adapter, run on 3 of its 4 trained noise levels.
4. **Nothing reloaded between clips** (`qb_resident.py`): all stages stay on the chips, text model in 8-bit so it fits.
5. **Decoder on the chips** (`qb_vae.py`): each chip decodes and stitches one time slice.
6. **Your own voice track** (`qb_lock.py`): a voice recording is held fixed as the soundtrack and the picture is drawn
   to match it.
7. **Sound bed** (`qb_bed.py`): the same model first makes a sounds-only track for the scene, mixed quietly under
   the voice.
8. **Frame skipping** (`qb_fis.py`): in step 1, most layers work on every third frame. Optional.
9. **Tools**: a per-operation profiler (`qb_prof.py`), a per-second power and clock logger (`qb_power.py`), scoring
   scripts in `tools/`.

## Layout

| Folder | What is in it |
|---|---|
| `kit/` | The add-on modules, the default run script `qb_fast30.sh`, scene definitions `cases.json`, six voice tracks in `lock/` |
| `patches/` | Our 63-line change to two tt-metal files (the 4-chip preset and two small fixes) |
| `experiments/` | The script behind each test in the notebook, as it was run |
| `tools/` | Scoring, sound checks, frame sheets, joining clips into a long scene |
| `results/` | Raw result files (timings, settings, per-operation profiles) for the runs quoted here |
| `docs/` | [NOTEBOOK.md](docs/NOTEBOOK.md) (what worked, what did not), [SWITCHES.md](docs/SWITCHES.md) (every setting) |
| `media/` | Six sample clips and a frame sheet |

## Running it

You need a QuietBox with 4 Blackhole chips and a source build of tt-metal **v0.84.0** (main of 2026-12-02).

```bash
cd $TT_METAL_HOME && git apply /path/to/tt-h3-quietbox/patches/tt-metal-v0.84.0-h3-4chip.patch
```

Get the model and the adapter yourself (they are not included, see Licences):

- `MiniMaxAI/MiniMax-H3` in your Hugging Face cache.
- `minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors` from `lightx2v/Minimax-h3-Turbo`, in a folder you name in
  `QB_H3_ASSETS`.

Then:

```bash
export TT_METAL_HOME=/path/to/tt-metal QB_H3_HOME=/path/to/tt-h3-quietbox/kit QB_H3_ASSETS=/path/to/adapters
```

```bash
$QB_H3_HOME/qb_fast30.sh fixed6 myrun
```

Clips and `results.json` land in `$QB_H3_HOME/runs/myrun`. To use your own voice, make a 30.7 s track and encode it
with `kit/qb_lock_encode.py`, then point a case's `"lock"` field at the result.

**Status of this copy:** the code is what produced the numbers above, with folder paths turned into the three
settings shown and two unrelated experiment hooks removed. It has not been run again since that cleanup.

## Status against tt-metal today

Checked against tt-metal main on 2026-12-27.

| Topic | tt-metal main | This kit |
|---|---|---|
| H3 chip counts | 32 and 128 chips | 4 chips |
| Longest clip | 15 s | 30.7 s per clip, chained to 3 minutes |
| Attention for long clips | Block-sparse attention added in mid December, for 32 chips | A simpler neighbour window, on the 12-02 release |
| Code base | Moving fast, internal interfaces changed on 12-17 | Pinned to v0.84.0, needs porting to newer releases |

## Limits

- Draft quality: 640x384, and the 3-step look is softer than the 8-step adapter's.
- The voice track is supplied by you. The sound bed fits the scene but is not timed to the picture.
- With few steps, scenes with two people sometimes draw one person twice (1 of 8 clips in our test at 4 steps).
- Long chained scenes hold characters and set, but colours drift richer clip by clip.
- All numbers are from one machine and one tt-metal release.

## Ideas to try

Pull requests and forks are welcome. Things we did not get to:

1. Port the kit to current tt-metal and compare our window with the new block-sparse attention on 4 chips.
2. A small trained latent enlarger, so most steps can run at half size (the untrained version failed, see notebook).
3. One fused program for the windowed attention (ours is built from slices; 8 percent of the time goes there).
4. Give each chip its own time slice of the clip instead of splitting the model across chips.
5. Pad prompts to one fixed length so every clip runs warm.
6. Sound effects timed to the picture.
7. Higher resolutions with all weights resident (896x512 works but more slowly: 123 s with the 4-step adapter).

## Licences and credits

- The code in this repository is Apache-2.0 (see `LICENSE`).
- tt-metal is by Tenstorrent, Apache-2.0. The patch in `patches/` is a change to their files.
- MiniMax H3 weights are under the MiniMax H3 community licence. They are not included. Read that licence before you
  use the model. The sample clips and the voice tracks' encoded form are outputs of that model and are AI-generated.
- The few-step adapters are by lightx2v, under the same model licence. Not included.
- The sample voices were made with Kokoro, an open text-to-speech model.
