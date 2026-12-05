// Undervisited Radar: rank the next Roblox breakout.
//
// The program reads one simulated snapshot of Roblox game records and writes
// a ranked shortlist of at most 10 game ids it expects to pass 100,000 visits
// within the 30 days after the snapshot, the likeliest first.
//
// How it works, in three parts:
//
// 1. Features. For each eligible game (visits under 25,000) it measures the
//    shape of its last 14 days of daily visits, spike-cleaned: a robust
//    recent level (the median of the last 4 days), a log-slope of the
//    winsorized series (each day capped at 3x the series median, so one huge
//    day cannot fake growth), the growth from its first days to now, a
//    last-3-days acceleration, the share of visits the biggest day took, and
//    how consistent the last week was. Staying power shows in the favorites
//    share and the session length; youth shows in the days since release and
//    a new-launch flag. A snapshot-level feature, the platform drift (the
//    median game growing or shrinking week over week), tells a viral week
//    from a quiet one and from a week where nothing broke out.
//
// 2. A gradient-boosted ensemble. Forty small trees (depth 3, log-loss,
//    fitted on the kit's 12 public practice snapshots) turn the features
//    into a breakout probability per game. No randomness anywhere: the
//    trees are fixed constants, so two runs write the same bytes.
//
// 3. A gate and a list length. When the platform is drifting down hard
//    (drift under 0.90) the week looks empty, so the answer is the empty
//    list — on an empty week any pick scores 0 and the empty list scores 1.
//    Otherwise the list length follows the drift: 3 picks on a quiet week,
//    6 on a normal one, 10 on a viral one. Picking ten games on a week with
//    only two breakouts dilutes the score, and picking on an empty week
//    throws it away, so the length matters as much as the ranking.
//
// Invocation: the grader runs `node main.ts` with no arguments, stdin
// closed, the case's snapshot the only file in /input (<id>.in) and an empty
// /output beside it; the answer goes to /output/<id>.out. Locally, pass the
// input and output paths as arguments instead:
//   node main.ts examples/input/p01.in /tmp/out/p01.out

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 === 1 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

/** The platform drift: the median game's second-half median over its first-half median. */
function platformDrift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    const half = Math.max(1, Math.floor(d.length / 2));
    const first = median(d.slice(0, half));
    const second = median(d.slice(half));
    if (first > 0) ratios.push(second / first);
  }
  return median(ratios);
}

function gameFeatures(g: Game, platform: number, medianLevel: number): number[] {
  // Defensive: the rules promise 14 daily counts, days since release of at
  // least 1 and visits of at least 0. Guard the logs and the last-day read
  // anyway, so a malformed record degrades to a low score instead of NaN.
  const rawDays = Array.isArray(g.daily_visits) ? g.daily_visits : [];
  const d = rawDays.map(Number).filter((v) => Number.isFinite(v));
  const n = d.length;
  const total = d.reduce((a, b) => a + b, 0);
  const m = median(d);
  // Spike-cleaned series: cap each day at 3x the series median, so one huge
  // day (a spike that fades within days) cannot fake sustained growth.
  const cap = m > 0 ? 3 * m : d.length > 0 ? Math.max(...d) : 0;
  const w = d.map((v) => Math.min(v, cap));
  // Log-slope of the cleaned series, by least squares on log(daily + 1).
  let slope = 0;
  const pts: [number, number][] = [];
  w.forEach((v, i) => {
    if (v > 0) pts.push([i, Math.log(v + 1)]);
  });
  if (pts.length >= 3) {
    const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length;
    const my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    let num = 0;
    let den = 0;
    for (const [x, y] of pts) {
      num += (x - mx) * (y - my);
      den += (x - mx) * (x - mx);
    }
    slope = den > 0 ? num / den : 0;
  }
  const level = median(d.slice(-4)); // robust recent daily level
  const nzDays = d.filter((v) => v > 0);
  const early = median(nzDays.slice(0, 4)); // level when the game first appeared
  const need = (100000 - g.visits) / 30; // daily visits it still needs, on average
  const spikeShare = total > 0 && d.length > 0 ? Math.max(...d) / total : 0;
  const lastDay = n > 0 ? d[n - 1]! : 0;
  const lastShare = level > 0 ? Math.min(lastDay / level, 10) : 0;
  const growth = Math.log((level + 1) / (early + 1));
  const nz = nzDays.length;
  const cons = level > 0 ? d.slice(-7).filter((v) => v >= 0.5 * level).length / 7 : 0;
  const l3 = d.slice(-3).reduce((a, b) => a + b, 0) / 3;
  const p3 = n >= 6 ? d.slice(-6, -3).reduce((a, b) => a + b, 0) / 3 : 0;
  const accel = Math.log((l3 + 1) / (p3 + 1));
  const fav = g.visits > 0 ? g.favorites / g.visits : 0;
  return [
    Math.log1p(level), // log_level
    Math.log((level + 1) / (need + 1)), // log_level_ratio
    slope, // slope
    growth, // growth
    accel, // accel
    spikeShare, // spike_share
    lastShare, // last_share
    cons, // cons
    fav, // fav
    g.avg_session_min, // session
    Math.log(Math.max(1, g.days_since_release)), // log_age
    nz, // nz
    Math.log(Math.max(0, g.visits) + 1), // log_visits
    platform, // platform
    g.days_since_release <= 5 && nz <= 5 ? 1 : 0, // launch
    Math.log((level + 1) / (medianLevel + 1)), // log_level_rel
  ];
}

// Gradient-boosted trees fitted on the 12 public practice snapshots
// (log-loss, 40 trees, depth 3, lr 0.1, min leaf 20, no row subsampling).
// Each tree is [feature, threshold, left, right] or [null, leaf value].
const F0 = -3.502284;
const LR = 0.1;
const TREES: unknown[] = [
  [2,0.150616,[4,5.250527,[2,0.091555,[null,-0.776221],[null,1.193598]],[5,0.562837,[null,0.170555],[null,4.081511]]],[0,5.379792,[null,-0.58885],[8,0.035476,[null,1.540372],[null,10.967799]]]],
  [2,0.150616,[4,5.250527,[1,-1.941959,[null,-0.839109],[null,0.756101]],[8,0.047941,[null,-0.327329],[null,3.141301]]],[12,7.513104,[6,1.390989,[null,-0.570873],[null,0.221428]],[null,5.238968]]],
  [2,0.093786,[4,5.370998,[13,1.230769,[null,-0.829608],[null,0.375758]],[5,0.562812,[null,0.086873],[null,3.209863]]],[0,5.840489,[0,5.392862,[null,-0.8115],[null,1.088708]],[5,0.288207,[null,5.264099],[null,0.19229]]]],
  [2,0.093786,[4,5.370998,[13,1.230769,[null,-0.811776],[null,0.337032]],[9,12.347609,[null,-0.354895],[null,2.463297]]],[0,5.350772,[null,-0.784212],[5,0.334196,[null,2.930675],[null,-0.287436]]]],
  [2,0.075826,[4,5.376203,[13,1.058824,[null,-0.895954],[null,-0.132369]],[13,1.058824,[null,-0.091554],[null,2.671059]]],[0,5.386278,[null,-0.816507],[6,0.790684,[null,-0.771788],[null,2.214991]]]],
  [4,0.26416,[13,1.230769,[1,-1.552352,[null,-0.853257],[null,0.041589]],[0,4.498744,[null,-0.64212],[null,1.261104]]],[8,0.044537,[2,0.178184,[null,-0.638759],[null,0.740749]],[13,0.86635,[null,-0.710605],[null,1.832329]]]],
  [2,0.075826,[5,0.580749,[13,1.058824,[null,-0.847737],[null,-0.062047]],[13,0.977863,[null,-0.559999],[null,1.956517]]],[1,-1.464837,[2,0.173223,[null,-0.365192],[null,1.219216]],[5,0.264501,[null,3.063397],[null,-0.147732]]]],
  [4,0.26416,[0,5.962293,[13,1.037193,[null,-0.959969],[null,-0.382699]],[6,1.015315,[null,-0.709216],[null,1.7507]]],[8,0.044537,[1,-1.665008,[null,-0.703513],[null,0.423607]],[13,0.86635,[null,-0.682823],[null,1.363995]]]],
  [0,5.453182,[1,-6.716298,[8,0.046556,[null,-0.550282],[null,1.851129]],[3,4.436326,[null,-0.855349],[null,-0.08489]]],[6,0.86985,[null,-0.866119],[8,0.05537,[null,0.042639],[null,1.469118]]]],
  [2,0.075826,[13,1.058824,[6,0.713941,[null,0.005128],[null,-0.854309]],[9,16.8,[null,-0.621304],[null,1.731326]]],[1,-2.103398,[2,0.152909,[null,-0.868781],[null,0.452099]],[5,0.357654,[null,1.482679],[null,-0.551082]]]],
  [10,4.158883,[13,0.977863,[1,-1.382237,[null,-0.886314],[null,0.661938]],[9,15.9,[null,0.090474],[null,1.453084]]],[null,-0.947858]],
  [10,4.158883,[2,-0.009927,[5,0.382256,[null,-0.922511],[null,0.576891]],[13,0.938395,[null,-0.734272],[null,0.775897]]],[null,-0.939899]],
  [8,0.055658,[1,-1.659575,[4,1.263531,[null,-0.888255],[null,-0.036662]],[10,2.639057,[null,-0.593408],[null,0.761827]]],[10,4.125791,[13,1.037193,[null,0.043489],[null,1.259585]],[null,-0.836358]]],
  [10,4.158883,[2,-0.009927,[5,0.382256,[null,-0.911442],[null,0.529292]],[13,0.938395,[null,-0.709023],[null,0.630031]]],[null,-0.925402]],
  [1,-1.605607,[9,16.6,[1,-6.602175,[null,0.038499],[null,-0.757414]],[13,1.058824,[null,-0.408448],[null,0.921508]]],[6,0.883014,[null,-0.736312],[8,0.027558,[null,-0.293251],[null,1.300809]]]],
  [10,4.158883,[2,-0.009927,[5,0.382256,[null,-0.899202],[null,0.487695]],[12,6.664866,[null,-0.686975],[null,0.541646]]],[null,-0.912507]],
  [8,0.045257,[1,-1.658773,[3,5.712742,[null,-0.904183],[null,0.293919]],[13,0.977863,[null,-0.692144],[null,0.423306]]],[10,4.107676,[4,-0.104293,[null,-0.777798],[null,0.644156]],[null,-0.832162]]],
  [8,0.055658,[1,-1.872391,[6,1.323375,[null,-0.883491],[null,0.017866]],[8,0.028578,[null,-0.556939],[null,0.519773]]],[13,0.938395,[2,-0.101281,[null,0.37962],[null,-0.833036]],[10,4.280943,[null,0.6441],[null,-0.684705]]]],
  [10,4.158883,[13,0.86635,[null,-0.858703],[1,-1.488651,[null,0.014466],[null,0.877516]]],[null,-0.88734]],
  [8,0.045257,[1,-1.658773,[3,5.712742,[null,-0.876249],[null,0.31323]],[1,-1.286576,[null,0.544414],[null,-0.496453]]],[4,-0.109095,[null,-0.811698],[1,-1.34374,[null,0.170517],[null,1.197684]]]],
  [13,0.977863,[1,-1.352362,[3,5.947269,[null,-0.930977],[null,-0.283216]],[8,0.061278,[null,-0.408088],[null,1.29759]]],[10,4.143135,[9,15.9,[null,-0.053788],[null,0.690013]],[null,-0.795907]]],
  [2,-0.011073,[5,0.364434,[null,-0.892807],[5,0.401747,[null,-0.410571],[null,0.700456]]],[10,4.127134,[12,6.658011,[null,-0.666051],[null,0.384969]],[null,-0.832797]]],
  [13,0.977863,[1,-1.352362,[3,5.947269,[null,-0.919569],[null,-0.277942]],[8,0.061278,[null,-0.396416],[null,1.147718]]],[10,4.143135,[9,15.9,[null,-0.064734],[null,0.591617]],[null,-0.76585]]],
  [13,0.86635,[null,-0.855805],[9,15.6,[1,-1.873039,[null,-0.635841],[null,0.261459]],[4,-0.093582,[null,-0.690271],[null,0.525009]]]],
  [2,-0.011073,[5,0.364434,[null,-0.875318],[5,0.401747,[null,-0.399198],[null,0.655838]]],[10,4.127134,[3,0.0,[null,1.171402],[null,0.085959]],[null,-0.803682]]],
  [13,0.86635,[null,-0.839934],[8,0.044768,[1,-1.502736,[null,-0.603917],[null,0.199116]],[4,-0.131722,[null,-0.704795],[null,0.352291]]]],
  [13,1.058824,[1,-1.362787,[13,0.977863,[null,-0.830961],[null,-0.275492]],[9,12.351957,[null,-0.678611],[null,0.918718]]],[9,7.4,[4,0.692863,[null,-0.804304],[null,0.155217]],[2,0.179766,[null,0.146834],[null,0.971247]]]],
  [10,4.158883,[2,-0.009927,[5,0.382256,[null,-0.846814],[null,0.390225]],[3,0.322288,[null,0.87201],[null,0.025428]]],[null,-0.812801]],
  [13,0.86635,[null,-0.815271],[8,0.026896,[3,2.224797,[null,-0.869082],[null,0.015819]],[0,6.584539,[null,-0.01359],[null,0.68258]]]],
  [10,4.158883,[2,-0.009927,[5,0.382256,[null,-0.833094],[null,0.363976]],[12,6.664866,[null,-0.660883],[null,0.270003]]],[null,-0.796068]],
  [13,1.058824,[0,6.176561,[6,0.750055,[null,0.195323],[null,-0.812905]],[5,0.367887,[null,0.438606],[null,-0.612755]]],[9,15.5,[2,0.180755,[null,-0.458173],[null,0.463642]],[2,0.032425,[null,1.090768],[null,0.061876]]]],
  [13,0.86635,[null,-0.794146],[8,0.026896,[4,0.939687,[null,-0.758328],[null,0.203499]],[0,6.584539,[null,-0.008047],[null,0.584377]]]],
  [13,0.86635,[null,-0.779312],[10,4.189655,[12,6.718724,[null,-0.526974],[null,0.205866]],[null,-0.740486]]],
  [8,0.045257,[1,-1.658773,[3,5.712742,[null,-0.805904],[null,0.425515]],[1,-1.286576,[null,0.536806],[null,-0.489436]]],[4,-0.109095,[null,-0.72339],[6,0.951646,[null,0.930892],[null,0.008924]]]],
  [13,1.058824,[1,-1.362787,[13,0.956522,[null,-0.854564],[null,-0.268801]],[9,12.351957,[null,-0.65936],[null,0.679511]]],[9,7.4,[4,0.692863,[null,-0.759228],[null,0.129487]],[2,0.179766,[null,0.086143],[null,0.852825]]]],
  [2,-0.011073,[8,0.084396,[null,-0.823724],[11,8.0,[null,0.701769],[null,-0.407489]]],[2,-0.007193,[3,-0.02008,[null,-0.201462],[null,1.860009]],[9,19.6,[null,-0.181232],[null,0.403074]]]],
  [10,4.158883,[3,6.002181,[12,6.605342,[null,-0.628103],[null,0.291758]],[2,0.069243,[null,-0.753118],[null,0.007035]]],[null,-0.749217]],
  [5,0.562308,[4,1.727599,[1,-3.480206,[null,-0.710548],[null,0.205406]],[8,0.074979,[null,-0.995008],[null,0.039637]]],[4,4.082089,[null,-0.52244],[8,0.047504,[null,-0.072855],[null,1.329752]]]],
  [13,0.86635,[null,-0.794146],[8,0.026896,[4,0.939687,[null,-0.720257],[null,0.249892]],[0,6.584539,[null,-0.015267],[null,0.477872]]]],
  [13,0.86635,[null,-0.727065],[10,4.189655,[5,0.103717,[null,0.790597],[null,0.005013]],[null,-0.690866]]],
];

function treeValue(tree: unknown, x: number[]): number {
  let node: unknown = tree;
  for (;;) {
    const arr = node as unknown[];
    if (arr[0] === null) return arr[1] as number;
    node = x[arr[0] as number]! <= (arr[1] as number) ? arr[2] : arr[3];
  }
}

/** The ensemble's breakout probability for one game's features. */
function breakoutProbability(x: number[]): number {
  let f = F0;
  for (const t of TREES) f += LR * treeValue(t, x);
  const z = Math.max(-30, Math.min(30, f));
  return 1 / (1 + Math.exp(-z));
}

/** The ranked shortlist for one snapshot: at most 10 eligible ids, likeliest first. */
function rankSnapshot(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games;
  const drift = platformDrift(games);
  // A hard-down week is an empty week: any pick scores 0, the empty list 1.
  if (drift < 0.9) return [];
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  const medianLevel = median(eligible.map((g) => median(g.daily_visits.slice(-4)))) || 1;
  const scored = eligible.map((g) => ({
    id: g.id,
    p: breakoutProbability(gameFeatures(g, drift, medianLevel)),
  }));
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  // The list length follows the week: a quiet week holds 2-4 breakouts, a
  // normal one 4-8, a viral one more than 10. Picking ten on a quiet week
  // dilutes the score; picking few on a viral week leaves points behind.
  const k = drift < 1.02 ? 3 : drift < 1.15 ? 6 : 10;
  return scored.slice(0, k).map((s) => s.id);
}

function runOne(inPath: string, outPath: string): void {
  const snapshot = JSON.parse(readFileSync(inPath, 'utf8')) as { games: Game[] };
  const ranked = rankSnapshot(snapshot);
  writeFileSync(outPath, JSON.stringify({ ranked }) + '\n');
}

function main(): void {
  const args = process.argv.slice(2);
  if (args.length >= 2) {
    // Local use: node main.ts <input> <output>
    runOne(args[0]!, args[1]!);
    return;
  }
  // Grading: the case's snapshot is the only .in file in /input, the answer
  // goes to /output/<id>.out. Env overrides exist for local sandbox runs.
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  mkdirSync(outDir, { recursive: true });
  const ins = readdirSync(inDir)
    .filter((f) => f.endsWith('.in'))
    .sort();
  if (ins.length === 0) throw new Error(`no .in file in ${inDir}`);
  for (const name of ins) {
    const id = name.slice(0, -3);
    runOne(join(inDir, name), join(outDir, `${id}.out`));
  }
}

main();
