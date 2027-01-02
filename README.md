# hardtekk-generator

Drop a song in, get a hardtekk remix out.

**Try it in your browser (nothing is uploaded — all processing is client-side):**
https://ericspencer.us/hardtekk-generator

## How it works

1. Detects the song's BPM (spectral-flux onset envelope + harmonic-sum
   autocorrelation, which resists half/double-tempo aliasing) and key
   (chroma + Krumhansl profiles).
2. Speeds the whole track up to the target tempo (default 180 BPM) — pitch
   rises with it, the classic hardtekk way.
3. Phase-locks a bar grid to the measured downbeat, so every added element
   lands exactly on the song's beat.
4. Analyzes per-bar energy (full mix / drums / bass band) to find the song's
   real drops, and shapes build → breath → DROP around each one.
5. Writes the arrangement as a **score**: one row per bar, one lane per voice
   (kick, bass, snare, roll, bell), 16 steps per bar. The score places every
   hit, so you can read the whole arrangement and edit any of it.
6. Sidechain-ducks the original against every kick so it pumps, soft-clips
   the master, and hands you a WAV.

## Local CLI (Python)

The same algorithm as a command-line tool:

```sh
cd hardtekk-generator
python3 -m venv .venv && .venv/bin/pip install librosa soundfile numpy scipy
./tekk path/to/song.mp3            # -> output/song_hardtekk_180bpm.wav
./tekk song.mp3 --bpm 190          # faster tekk
./tekk song.mp3 --drop-at 30,72    # force drops at 30s & 72s (remix timeline)
```

It prints a **bar map** so you can see what it planned:

```
iiiiiiiiiiiiiibb############............
i = intro   b = build   . = break   # = drop
```

If a drop feels early/late, pin it with `--drop-at` (or the "force drops"
field on the website). Each forced drop gets a 2-bar build + a half-beat
breath before it.

## The score

The arrangement is a plain-text score. Print it, edit it, render it back:

```sh
./tekk song.mp3 --print-score song.tekk   # write the score (omit the path for stdout)
./tekk song.mp3 --score song.tekk         # render the edited score
```

```
#  bar section kick             bass             snare            roll             bell
   16 drop    x...x...x...x... ..x...x...x...x. ....x.......x... ................ x...............
   23 drop    x...x...x...x... ..x...x...x...x. ....x.......x... .........x...x.. ................
```

`x` is a hit, `.` is a rest, and each lane is 16 sixteenth-note steps. The
score places every hit, so moving a snare or adding a bell needs no new flag.
The section name (`intro`, `build`, `break`, `drop`) sets the mix: how hard the
song ducks, which bars get the highpass sweep, and the snare's build ramp.

The website has the same score in a text box under the controls: generate once
to fill it, edit a lane, then generate again.

## Drop-folder mode

```sh
./watch.sh
```

Then drag any mp3/wav/m4a/flac into `input/` — the remix appears in `output/`
automatically. Ctrl-C to stop.

## Remix app (index.html)

The home page is the remix app: drop a song (or its 4 stems: vocals / drums /
bass / other), and it builds a hardtekk remix in the browser, ready to play or
download. Every control is under "advanced".

**Stems.** A song is split by htdemucs (Meta, MIT) in the browser: the ONNX
export by Ghilda (MIT, 174 MB, fetched once from its Hugging Face repo and
kept in the browser's cache) run by onnxruntime-web 1.29.0 (jsDelivr) on
WebGPU; a 3.5 min song takes about 40 s on an Apple-silicon Mac. Without
WebGPU, or when the download fails, the app falls back to its fast in-engine
separation (much leakier vocal); the "neural stems" box turns the model off.
Single-threaded WASM would take minutes per song (GitHub Pages cannot enable
threads), so it is not used. Uploaded stems skip both.

**Chop mode (default).** The groove exists before the song is looked at: a
fixed tempo and hand-written section templates in a fixed
form (intro 8, build 8, drop 16, break 8, build 8, drop 16, outro 8; intro,
build, drop, outro when the song has little vocal). Drops: kick and
sub as one voice (see "The groove"), clap on 2 and 4, off-beat hat, 16th hats
from bar 9. Builds: backbeat, a snare roll
that doubles, kick in 8ths, a bar of roll, riser, and the hook's first
syllable four times in 8ths. Breaks: no kick. When the song's drums swing in
triplets, the off-beat hat and bass do too. Elements enter and leave on 8-bar lines. The
song becomes samples: its vocal is cut into phrases, and each keeps its
place against the song's own beat. Around every phrase the song's drums give
a local grid (where they are too sparse to fit one, the nearest window's beat
carried at the song's tempo) (the 16th grid from all onsets, the beat where the kick falls,
chosen continuously through the song); the phrase's bar maps onto a remix
bar, so a line that started on the "and" of 4 starts there in the remix,
and it is time-stretched (pitch kept, WSOLA, onsets locked) from the local
beat length onto the remix's. Kicks start early by their sample's attack so the heard kick
is on the beat. Drops play the hook (the loudest, most-repeated phrase run),
then the song's other hook phrases in order; no phrase plays more than 4
times in a drop, and the vocal rests rather than repeat more. The other
sections take the other phrases in the song's order. Each bar's kick and bass note is the root of
the source passage its phrase plays there (the song's bass note, else its
chord, else its key), so songs that change key or tempo are followed phrase
by phrase. The song's own drums and bass are never used; its backing plays
high-passed in breaks and builds only. Tempo (150-200 BPM) and pitch shift
(the chosen one, +4 st default, moved by at most 2 st) are fitted together so
the pitch shift's own speed-up brings the vocal to the grid and the
remaining stretch stays near 1; the bpm control overrides the tempo.

**The groove.** Measured from 100 hardtekk releases (150-205 BPM): the low end
is one voice on one note that loops every beat, and nearly all of the variety
is where the sub lands inside that beat. The "drop groove" selector has the
seven families (`x` a hit, `=` held, `.` silent, one character per 16th):

| groove | kick | sub | of the 100 |
|---|---|---|---|
| long | `x...` | `x==.` | 24 |
| late | `x...` | `.x==` | 19 |
| double | `x...` | `xx==` | 17 |
| gallop | `x...` | `.x.x` | 14 |
| roll | `x...` | `.xx=` | 9 |
| skip | `x.x.` | `x=.x` | 9 |
| 8ths | `x...` | `x=x=` | 8 |

"auto" is `long` for a remix and a weighted pick for "make one"; "classic" is
the previous drop (kick patterns with a bass an octave up). The same 100 set
the master's octave balance and its -7 LUFS default, and "make one"'s tempos,
low notes, bass movement and forms. No audio from them is in this repository.

**Techno grooves.** The same "drop groove" selector also has six standard drum
patterns: dub techno 122, minimal / detroit 126, peak-time 132, hardgroove 138
with swing, industrial 142 and schranz 155 BPM. A drop then plays that
pattern's kick, rumble, clap, hat, open hat and percussion rows; the rest of
the track stays. With bpm on "auto", make one and chop mode take the pattern's
tempo (continuous mode keeps the song's). Rumble, rim, conga and metal are
synthesized, and show as extra lanes in the drum editor and MIDI export.
Headless: `node tools/remix_node.js out.wav --scratch 42 --set=groove=schranz`.

**Make one.** The button beside the drop zone needs no song: each press
composes an original track from a new seed (key, tempo 150-200 BPM, a groove,
a form, a 4-bar chord loop, a 4-bar call-and-answer hook on a supersaw or
pluck lead, a pad, and formant-synth vocal chops), every note on a 16th step,
through chop mode's kick, fx and master. Headless:
`node tools/remix_node.js out.wav --scratch [seed]`; `--set=groove="x...|x==."`
takes your own kick and sub steps (4 or 16), `--set=bpm=`, `--set=tonic=`,
`--set=roots=` (pitch class per bar) and `--set=arrangement=` fix the rest.

**Matching a track.** `tools/corpus/` measures audio files (`measure.py`),
transcribes their drop's kick and sub per 16th (`groove.py`), turns that into
the options above (`spec.py`), and scores whether a render's groove is nearer
its own original than the others (`like.py`).
Rebuilding the drops of the 100 this way: tempo within 0.5 BPM for all, the low
note within a semitone for 82, and the original nearest or in the top 5 of 100
for 48 (chance: 5; the previous engine: 10). Kick, sub, tempo and form only:
melodies, vocals and each track's own kick sound are not copied.

**Continuous mode** (the mode selector) is the previous engine: the whole
song sped up on its detected beat grid with new drums on top.

Both: double bells, impacts, echo throws, tape stop, fades, a blown-out
master, and the embellishments (`fx`, on by default), all synthesized and on
the kicks' grid: a noise sweep across each build, its roll from quarters to
32nds, drums and bells high-passed over its last 4 bars, a gap on its last 8th
with a reverse crash; a crash opening every build, drop, break and outro and
every 8 bars of a drop, with a drum fill and a reverse crash into the latter;
drums fading out into a break and back in after it, a downlifter opening it;
the intro filtering in, the outro filtering out. Also a live mixer (level +
3-band EQ per bus, played through the render's master), kick picker (CC0 kicks
in samples/cc0), drum editor grid (kick, bass, snare, hats, bell) with MIDI
export/import, WAV render. The previous generator is at classic.html.

Score a render against the original song and its true stems (pocket: how
each vocal onset sits against our kick versus the song's kick; stretch,
harmony, hook, repeats, leakage, kick/bass overlap, loudness, form):
`node tools/remix_node.js out.wav --mix song.wav --truth stems/ --layers`
then `python listen.py out.wav --song song.wav --stems stems/`.
`node tools/stretch_check.js` checks the time stretcher itself.

Engine: remix-engine.js (runs in remix-worker.js; also in Node via
tools/remix_node.js).
