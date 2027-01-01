# Lab notebook: MiniMax H3 on a four-chip QuietBox

Dated notes from December 2026. Every number is a wall-clock time on one QuietBox (4 Blackhole chips, 2 cards),
tt-metal v0.84.0, chips at the stock 125 W limit. Unless noted, the clip is 30.7 s (736 frames), 640x384, 24 fps,
with our own voice track locked in, and the time is for a warm run (weights loaded, programs compiled).

The goal was speed: the shortest time from prompt to a finished 30 second clip with sound.

## The short version

| Worked | Gain |
|---|---|
| Few-step adapter (8 steps, then 4, then 3 of the 4) | 94.6 s to 54.6 s, then about 9 s more |
| Second link between chips | 3 percent (one warm run each; not repeated) |
| Full attention on step 1 only, window after | Steady room for 30 s at a cost of 4 s |
| Decoder, stitch and color conversion on the chips | About 4 s |
| All weights stay on the chips, text model in 8-bit | About 7 s |
| Sound bed from a second, tiny pass | Ambient sound for 7 s |
| Frame skipping in step 1 | 41.1 s to 34.1 s |
| 8-step adapter run on 4 of its 8 steps | The better look for 51.5 s instead of 92.8 s |
| Leaving the sound to the model for clips up to 15 s | A 15.1 s clip with voice in 18.0 s, words intact, no voice track needed |

| Did not work | Why |
|---|---|
| Enlarging latents from a half-size sketch | Picture breaks into a scale pattern |
| Enlarging frames and re-encoding | Clean, but the encode costs all the time saved |
| Low-fidelity maths in attention | Hung a chip (needed a reset). Do not retry |
| The stock attention mask path for a window | Slower than dense attention on this release |
| 2 steps | Picture smears or breaks into blocks |
| 49 steps with full attention | 732 s and not better than 8 steps |
| Frame skipping on more than the first step | Flicker, color fringes, less movement |
| Splitting a 30 s clip into two 15 s clips | No gain on one machine (113 s against 110 s) |
| Locking a mixed voice plus sound track | Picture smears, and the encode takes 41 s |

## 12-15: first four-chip run

- tt-metal's H3 presets are for 32 and 128 chips. We added a 4x1 ring preset: the model split across the 4 chips
  (56 attention heads divide by 4), no sequence split, stages evicted between uses because the text model and the
  transformer do not fit together in 16-bit.
- Two small fixes were needed in the pipeline: keep the requested canvas instead of snapping to a 768 short edge
  (`QB_KEEP_CANVAS=1`), and pad the prompt to a full tile when the sequence is not split.
- One transformer block at 768x1344, 5 s: 154 ms. At 15 s: 880 ms per block.

## 12-17: clips past 15 seconds

- H3 is built for clips up to 15 s. A 30.7 s clip with full attention is slow, so `qb_local.py` cuts the clip into
  parts and lets each part see only its neighbors (about 4.4 s either side).
- 8-bit weights for the big linear layers (`QB_QUANT=w8`).
- Voice lock (`qb_lock.py`): a voice track is encoded with H3's own sound encoder and held fixed at every step.
  The model draws lips and action to match. Scores of the voice envelope against the track: 0.93 to 0.95.

## 12-18: where the time goes, and the few-step adapter

Profile of one 30.7 s clip with the 8-step adapter (`qb_prof.py`, files `results/day1_l1.json`, `day1_l2.json`):

| | Seconds | Share of denoise |
|---|---|---|
| Whole clip, 1 link between chips | 94.6 | |
| Whole clip, 2 links | 91.8 | |
| Denoise, 1 link | 77.3 | |
| Attention | 28.2 | 35% |
| Our window slicing and joining | 6.3 | 8% |
| Gather across chips plus matmul | 29.3 (22.8 with 2 links) | 37% |
| Scatter across chips | 6.1 | 8% |
| Other matmuls | 5.8 | |
| Norms | 2.4 | |

So the time is mostly attention and moving data between chips, not raw matmul speed.

**Attention test on one chip** (`qb_attn_bench.py`, `results/day1_attn_bench.json`), milliseconds per layer at the
real per-chip shape:

| Variant | ms per layer |
|---|---|
| Dense attention | 157.8 |
| Stock mask path, one call | 116 to 160 |
| Our window, as patched in | 79.3 |
| Our window, pieces cut in advance | 69.4 |
| Same with tuned chunk sizes | 67.8 |
| Same with 8-bit keys and values | 66.3 |
| Native sliding window (not a drop-in: no global prefix) | 56.8 |

Low-fidelity maths in attention hung chip 0 ("device timeout"). A chip reset cleared it. We never retried it.

**Few-step adapter.** The public 4-step adapter: 54.6 s at 640x384 (denoise 36.0, decode 11.0), 122.9 s at 896x512.
The first run after a new adapter merges it into the weights (about 3 minutes, once).

**Background drift.** With the window on every step, the room changed every 5 seconds or so, because no part of the
clip ever saw the whole clip. Tests (`results/day1_anchor8.json` and neighbors), drift score lower is steadier:

| Setting | Seconds | Drift |
|---|---|---|
| Window on every step | 54.6 | 66 |
| Window plus the first 8 frames visible to all | 53.2 | 32 |
| Window plus the first 16 frames | 55.0 | 22 |
| **Full attention on step 1, window after** | **58.4** | **15** |
| Both | 60.3 | 12 |
| Full attention on every step | 71.6 | 1.1 |

Full attention on step 1 became the default.

**Sketch small, finish big** (`qb_sketch.py`): run all steps at half size, enlarge, finish with 2 or 3 steps at full
size. Enlarging the latents directly was fast (59 to 69 s against 99 s) but the picture came out with a scale
pattern: H3's latents are texture codes and do not blend. Enlarging real frames and re-encoding was clean, but the
encode cost 31 s at 640x384, so nothing was saved. A small trained enlarger would be the real fix. Not built.

## 12-19: decoder on the chips

`qb_vae.py`: each chip decodes one time slice, stitches the tiles and converts color on the chip. 54.3 to 56.8 s
per clip, about 4 s less than stitching on the host, same pictures.

## 12-20: weights stay loaded, three steps, sound

Time split of the default at that point (55.9 s): weight reload 5.8, denoise 40.8, video decode 8.6, sound and
export 1.

| Test | Result |
|---|---|
| All stages stay on the chips, text model in 8-bit (`QB_CORESIDENT=1 QB_TE8=1`) | Fits (peak 30.4 of 34.2 GB per chip), saves about 6.7 s |
| 3 steps on the adapter's trained noise levels 1, 0.947, 0.667 (`QB_SIGMA_IDX=0,1,3`) | Saves about 9.3 s, hard to tell from 4 steps |
| A plain shorter step grid | Softer picture |
| 2 steps | Not usable: smears, or mosaic blocks while the scores still look fine. Always look at frames |
| Cheaper step 1 (window of 8 frames plus every 4th frame) | Saves 4 s, room steady, fast action softer |

The first two together gave **41.1 s** (`results/f6_ctl.results.json`) and became the default. Adding the third
gives 37.9 s warm with softer action (`results/combo_b_w.results.json`).

**Power.** Under load the chips sit at the 125 W limit and the clock moves between 800 and 1350 MHz, averaging about
79 percent of the top. Step time times clock was constant within 3 percent over 25 clips. So on this machine, speed
is set by the power limit. Read the clock during the load, not between operations (`qb_power.py`).

**Frame skipping** (`qb_fis.py`, after the published idea of running middle layers on a subset of frames):

| Variant | Seconds | Verdict |
|---|---|---|
| Step 1 only, every 3rd frame, first 2 and last 10 layers plain | **34.1** | Looks like the default on all 6 scenes |
| Same with only the last 3 layers plain | 32.2 | Fast action smears |
| Every 5th frame | 31.5 | Softer |
| Middle step only | 37.0 | Hazy, flicker |
| First and middle step | 27.1 | Faster than playback, but flicker and color fringes |
| Every 2nd frame | | Out of chip memory with weights resident |

A probe run showed why later steps cannot take it: a layer's update at one frame cannot be rebuilt from its
neighbors (error 35 to 45 percent in early layers, near 100 percent from layer 29 on). Step 1 tolerates it because
two full steps follow.

**Sound.** The voice lock freezes the whole soundtrack, so between lines the clip was silent. What worked: the same
model makes a sounds-only track in a tiny pre-pass (256x256 throwaway picture, no voice lock), mixed 20.5 dB under
the voice (`qb_bed.py`). Cost 7.7 s, total **48.0 s** (`results/f6_snd.results.json`). Words kept: 99.5 percent by
speech-to-text. Pictures are bit-identical to the voice-only run.

- Bed prompt rule: describe an empty scene, its sounds, and say that nobody speaks. A robot or a talking cat in the
  prompt gave voice-like noise.
- Not locking the sound gave nice effects but garbled words (62 percent kept).
- A soft lock kept the words, but the model then copied the silences too.

## 12-21: more steps, and two 3 minute scenes

| Setting | Seconds | Look |
|---|---|---|
| 3 steps (default) | 41 | |
| 4 steps | 49.0 | Same as 3 |
| 8-step adapter, 8 steps | 92.8 | Clearly better: real fighting, sharper faces, about twice the movement |
| Full model, 49 steps, full attention | 732 | Not better. One scene was worse |

Two scenes of 6 chained clips each (each clip starts on the last frame of the one before, `image_from` in the case
plus `QB_SAVE_LAST=1`): 183.8 s of video in about 15.4 minutes of chip time, with sound. Characters, set and props
held across all joins. Colors grow richer down the chain; `tools/join.py` can correct each join.

## 12-22: the better look for less

The better look comes from the 8-step adapter itself, not from running all 8 steps.

| Setting | Seconds | Sharpness | Movement |
|---|---|---|---|
| Default (4-step adapter, 3 steps) | 41.1 | 332 | 5.5 |
| 8-step adapter, all 8 | 92.8 | 481 | 9.9 |
| 8-step adapter, 4 of 8 | 51.5 | 495 | 9.5 |
| 8-step adapter, 3 of 8 | 40.4 | 469 | 9.0 |
| 4 of 8 plus frame skipping in step 1 | 42.4 | 526 | 7.8 |

At 4 steps, 1 of 8 two-person clips drew one person twice. None did at 8 steps.

## 12-28: short clips with the model's own sound, and one command per clip

The 30 s clips need our own voice track because the model's own speech garbles at that length (12-20). Does the same
fast recipe work at the lengths H3 was built for, with no voice track at all?

Two people close-ups, 15.1 s (362 frames), 640x384. The spoken line is in the prompt in quotes. No voice lock, no
sound bed, 4-step adapter. Seconds are for the second clip at this length (weights loaded, programs compiled).
Script: `experiments/qb_native15.sh`.

| Setting | Seconds per 15.1 s clip | Scripted words heard by speech-to-text |
|---|---|---|
| 3 steps, full attention on every step | 17.9 and 18.1 | 97 and 97 percent |
| 3 steps, the 30 s neighbor window | 17.6 and 17.7 | 100 and 97 percent |
| All 4 steps, full attention | 23.3 and 23.4 | 97 and 97 percent |

- The misses are spellings by the speech-to-text ("40" for "forty", and its spelling of "Tenstorrent"). Every line was
  spoken in full. Nobody has listened to these clips yet; the check is speech-to-text plus frame sheets.
- On frame sheets the three settings look alike: same face, same room, mouth moving with the line.
- The window saves 0.4 s at this length, so short clips keep full attention, which is how the model was trained.
- The fourth step costs 5.3 s and bought nothing we could see.

`kit/qb_make.sh` wraps this up: one command per clip, with the 15 s settings up to 15 s and the 30 s settings (window,
bigger sound buffer, your voice track) above that. Every option was run once from a clean copy of this repository's
`kit/` folder (`results/make_check_1228.json`, 17 clips, no errors):

| Request | Seconds |
|---|---|
| 5.2 s clip, third take | 4.9 |
| 10.1 s clip, third take | 10.7 |
| 15.1 s clip, second take | 18.8 |
| 15.1 s, better look (8-step adapter, 4 of 8), first clip | 26.0 |
| 15.1 s from a start picture, first clip | 29.7 |
| 10.1 s at 512x512, first clip | 24.9 |
| 30.7 s, voice track plus sound bed, first clip | 50.5 |
| 30.7 s, voice track plus sound bed, better look, first clip | 64.8 |
| 30.7 s, no voice track, first clip | 42.9 |

- A 5 second clip with voice now takes less time to make than to watch.
- The first clip in a new process costs about 3 s more (prompt encoding), and the very first clip at a new length
  compiles programs: 11.7 s for 5.2 s, 18.2 s for 10.1 s. Loading the weights takes a new process about 13 s.
- Runs repeat exactly. The clean copy's 15 s clips and its two 30 s people clips are byte-for-byte the same files
  as the working copy's (same seed and settings). Times do move a little: the 15 s rerun took 18.6 and 18.8 s on
  chips that had been busy for 25 minutes.
- At 30.7 s with no voice track the 34-word line came out with one sentence said twice and a stray word. The rule
  stands: model sound up to 15 s, your own voice track for 30 s.
- **Corrected later on 12-28: `--voice` was ignored.** As first published, `qb_make.py` prepared the voice track
  and put it in the case, but never set `QB_AUDIO_LOCK`, and `qb_lock.py` only installs the lock when that is set.
  The clip came out with the model's own speech and no error. It showed up when two requests with different voice
  files produced the same file, byte for byte. `qb_make.py` now sets it, and stops with an error if a clip that was
  given a voice comes out without one. The two 30 s rows above were measured again after the fix (50.2 and 60.8 s
  were the runs without the lock), and so was the 30 s request on the newer tt-metal below (51.9 and 51.3 s, against
  50.5 and 51.6 s on v0.84.0). With the lock, speech-to-text hears 97 percent of the words with the fast look
  and 98 percent with the better look. The people clips in `media/` and every `qb_fast30.sh` result were never
  affected: that route always locked the voice.

## 12-28: the kit on a newer tt-metal

tt-metal's H3 code changed a lot in December (98 Python files under `models/tt_dit` between v0.84.0 and the
nightly `v0.86.0-dev20261219`). Does the kit still run there, and is it faster?

Same box, same day. The patch in `patches/` applies to the nightly unchanged, and no kit file was changed.

| Clip | v0.84.0 | v0.86.0-dev20261219 |
|---|---|---|
| 30.7 s, voice track plus sound bed, mean of 8 people clips | 48.4 s | 48.5 s |
| 15.1 s, sound by the model (runs back to back: old, new, old) | 19.2 and 19.5 s | 19.1 s |
| 10.1 s, sound by the model, `qb_make.sh`, last take | 10.7 s | 10.9 s |
| 5.2 s, sound by the model, `qb_make.sh`, last take | 4.9 s | 5.1 s |

- **It runs, at the same speed.** All 8 of the 30 s clips and every `qb_make.sh` request finished with 0 errors,
  once the setup below was complete.
- **The clips are not byte-identical across the two versions** (within one version they are). Frame match (SSIM)
  is 0.84 to 0.92 over the 8 clips: same person, room, movement and words, small differences in
  background detail. Speech-to-text heard the same share of the scripted words on both.
- **tt-metal's sparse attention does not apply to this layout.** It spreads the clip's timeline over a ring of
  chips; here all 4 chips hold the model, so there is no ring. The first kind stopped with an error here on 12-17;
  the kind added since is built on the same ring operation and was not run. The kit's neighbor window stays.
- **Setup note.** `--voice` encodes your recording with the reference audio VAE from the `diffusers` commit that
  tt-metal's `models/tt_dit/models/MiniMaxH3.md` pins. On an environment without that commit it stops with an
  import error. Clips with the model's own sound, the better look and a start picture do not need it.
- The first clip at a new length on a new build compiles its programs once: 55.8 s for the first 5.2 s clip.
- Compare versions back to back. On warm chips the 15.1 s clip takes about 19 s on both versions, against 18 s
  on cool chips earlier the same day.

Raw numbers: `results/newer_tt_metal_1228.json`.

## Traps

1. **Low-fidelity attention hangs a chip.** It needed a chip reset.
2. **Buffer cache grows with every new sequence length.** tt-metal's collective-ops manager keeps a buffer pair per
   tensor shape. Running blocks at new lengths filled chip memory on the second clip. Wrap such sections in
   `ccl_manager.transient_ping_pong_buffers()`.
3. **A start picture does not fit with all weights resident** at 736 frames. Chained clips need `QB_CORESIDENT=0`.
4. **The 8-bit text model needs resident weights.** Once evicted it cannot reload from the 16-bit cache.
5. **The on-chip decoder needs at least one full tile** (256x160 fails).
6. **Scores can look fine on a broken picture.** The 2-step mosaic passed every score. Look at frames.
7. **Compare against a same-day control.** Warm chips are slower: the same setting ran 56.2 s one day and 57.3 s the
   next.
