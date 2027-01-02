/* tools/groove_test.js — regression tests for the techno grooves.   node --test tools/groove_test.js
 * The expected rows are written out here on their own, not read from the engine's table. */
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const R = require("../remix-engine.js");
R.LOG.fn = () => {};

//            kick               rumble             clap               hat                open hat           perc
const WANT = {
  dub:        [122, "x...x...x...x...", "................", "................", "xxxxxxxxxxxxxxxx", "..x...x...x...x.", "...x......x....."],
  detroit:    [126, "x...x...x...x...", "................", "....x.......x...", "..x...x...x...x.", "................", ".x....x..x.x...x"],
  peak:       [132, "x...x...x...x...", "..x...x...x...x.", "....x.......x...", "xxxxxxxxxxxxxxxx", "..x...x...x...x.", "...........x...x"],
  hardgroove: [138, "x...x...x...x...", "................", "....x.......x...", "xxxxxxxxxxxxxxxx", "..x...x...x...x.", ".x.x..x..x.x..x."],
  industrial: [142, "x...x...x.x.x...", ".xx..xx..x...xx.", "............x...", ".x...x.x.x...x.x", "......x.......x.", "..x....x..x..x.."],
  schranz:    [155, "x...x...x...x...", ".xxx.xxx.xxx.xxx", "....x.......x..x", "xxxxxxxxxxxxxxxx", "..x...x...x...x.", "x..x..x..x..x..x"],
};
const LANES = ["kick", "rumble", "snare", "hat", "ohat", "perc"], NEW = ["rumble", "ohat", "perc"];

function wav(file) {
  const b = fs.readFileSync(file); let p = 12, fmt, data;
  while (p + 8 <= b.length) {
    const id = b.toString("ascii", p, p + 4), n = b.readUInt32LE(p + 4);
    if (id === "fmt ") fmt = { tag: b.readUInt16LE(p + 8), ch: b.readUInt16LE(p + 10), sr: b.readUInt32LE(p + 12), bits: b.readUInt16LE(p + 22) };
    if (id === "data") data = [p + 8, n];
    p += 8 + n + (n & 1);
  }
  const bps = fmt.bits / 8, n = Math.floor(data[1] / bps / fmt.ch), out = [new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) for (let c = 0; c < 2; c++) {
    const o = data[0] + (i * fmt.ch + (c % fmt.ch)) * bps;
    out[c][i] = bps === 2 ? b.readInt16LE(o) / 32768 : bps === 3 ? b.readIntLE(o, 3) / 8388608 : fmt.tag === 3 || fmt.tag === 0xfffe ? b.readFloatLE(o) : b.readInt32LE(o) / 2147483648;
  }
  return fmt.sr === R.SR ? out : out.map(c => R.resample(c, fmt.sr, R.SR));
}
const norm = y => { let m = 0; for (const c of y) for (const v of c) m = Math.max(m, Math.abs(v)); return y.map(c => c.map(v => v / (m || 1))); };
const samples = () => Object.fromEntries(Object.entries({ kick: "kick-hardtekk_C.wav", snare: "snare-hardtekk-distorted-punch_D#_major.wav",
  hat: "phonk-closed-hi-hats-thin_C_minor.wav", bell: "hardtekk-bell-shot.wav", clap: "cc0/zoidlay-trance-clap.wav", openHat: "cc0/grd-909-open-hat.wav",
}).map(([k, f]) => [k, norm(wav(path.join(__dirname, "..", "samples", f)))]));
const build = groove => R.scratch(samples(), { seed: 42, groove, arrangement: "build:8, drop:8" });   // short, to keep the test quick

function rows(score, bar) {
  return LANES.map(lane => { const r = Array(16).fill("."); for (const e of score[lane] || []) if (Math.floor(e.s / 16) === bar) r[e.s % 16] = "x"; return r.join(""); });
}

for (const [name, [bpm, ...want]] of Object.entries(WANT)) {
  test(`${name}: every drop bar plays its rows at ${bpm} BPM`, async () => {
    const { meta } = await build(name), drop = meta.blocks.find(b => b.kind === "drop");
    assert.equal(Math.round(meta.bpm), bpm);
    for (let bar = drop.out; bar < drop.out + drop.n; bar++) assert.deepStrictEqual(rows(meta.score, bar), want, `bar ${bar}`);
    assert.equal(meta.score.bass.filter(e => Math.floor(e.s / 16) >= drop.out).length, 0, "no off-beat bass in the drop");
    const midi = R.decodeMidi(R.encodeMidi(meta));
    for (const lane of LANES) assert.deepStrictEqual(midi[lane].map(e => e.s), (meta.score[lane] || []).map(e => e.s), `MIDI ${lane}`);
  });
}

test("the other grooves get none of the new lanes", async () => {
  for (const groove of ["auto", "classic", "long"]) {
    const { meta } = await build(groove);
    for (const lane of NEW) assert.equal(meta.score[lane], undefined, `${groove} has ${lane}`);
  }
});

test("a techno groove keeps the seed's key and form, and changes the tempo", async () => {
  const a = await build("auto"), b = await build("schranz");
  assert.equal(b.meta.key, a.meta.key);
  assert.deepStrictEqual(b.meta.chop.scratch.chords, a.meta.chop.scratch.chords);
  assert.equal(Math.round(b.meta.bpm), 155);
});

test("rumble sounds on its steps and nowhere else", async () => {
  const s = samples(), built = await R.scratch(s, { seed: 42, groove: "schranz", arrangement: "build:8, drop:8" }), { meta } = built;
  const without = R.mixScore(built.ctx, { ...meta.score, rumble: [] }, s, built.ctx.o);
  const full = R.mixScore(built.ctx, meta.score, s, built.ctx.o);
  const d = full.layers.bass808[0].map((v, i) => v - without.layers.bass808[0][i]);
  const drop = meta.blocks.find(b => b.kind === "drop"), step = meta.BEAT / 4, t0 = meta.OB0 + (drop.out + 2) * meta.BAR;
  const level = Array.from({ length: 16 }, (_, k) => {                    // RMS over the middle half of each 16th
    const a = Math.round((t0 + (k + 0.25) * step) * R.SR), z = Math.round((t0 + (k + 0.75) * step) * R.SR); let e = 0;
    for (let i = a; i < z; i++) e += d[i] * d[i];
    return Math.sqrt(e / (z - a));
  });
  const hit = WANT.schranz[2], on = level.filter((_, k) => hit[k] === "x"), off = level.filter((_, k) => hit[k] !== "x");
  assert.ok(Math.min(...on) > 10 * Math.max(...off), `hits ${Math.min(...on)} rests ${Math.max(...off)}`);
});

test("groove names", () => {
  assert.equal(R.parseGroove("schranz"), null);
  assert.equal(R.parseGroove("classic"), null);
  assert.ok(R.parseGroove("long").sub);
  assert.throws(() => R.parseGroove("nope"));
});
