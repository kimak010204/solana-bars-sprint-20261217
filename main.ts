// Washout Dip Rotation: causal mean-reversion on hourly Solana bars.
//
// The tape this universe trades is dominated by sharp multi-hour washouts
// that bounce. So: buy the deepest 7-hour washouts at up to 24% weight
// each (five concurrent, cash permitting), top a position up once if it
// washes out again well below cost, and harvest with a +3.4% take-profit
// (letting winners run to +4.5% with a trailing stop when the basket's
// 24h trend is positive). Losers are cut at -6%; positions that have not
// bounced in 28 bars are rotated out unless still deeply underwater, in
// which case patience beats realising the washout. A small momentum
// probe after 12 idle bars, escalating if the trade count is behind
// schedule, keeps the book active in calm tapes. Long only, fully
// deterministic: no clock, no randomness, no network, no files - every
// decision uses only bars already seen.
import { createInterface } from 'node:readline';

// ---- strategy parameters -------------------------------------------------
const P = {
  win: 7,           // washout lookback (bars)
  thr: 0.033,       // minimum drop over win to call it a washout
  tp: 0.034,        // take-profit from average cost
  tpBull: 0.045,    // take-profit when basket 24h trend is positive
  trailBull: 0.012, // trailing stop in a positive basket trend ...
  trailArm: 0.018,  // ... armed after this much peak gain
  sl: 0.06,         // stop-loss from average cost
  tstop: 28,        // rotate out after this many bars if not deep underwater
  size: 0.24,       // target weight per dip position (cap is 25%)
  maxPos: 5,        // concurrent positions
  cooldown: 2,      // bars to wait before re-buying a symbol just sold
  addDrop: 0.025,   // top up once when this far below average cost ...
  idle: 12,         // bars without a trade before a momentum probe
  idleSize: 0.10,   // probe weight
  idleTp: 0.025,    // probe take-profit
  idleTstop: 12,    // probe time stop
  idleMin24: -0.03, // probe only if best 24h momentum is not deeply negative
  slipBps: 600,     // max slippage tolerance on every order
};

interface Bar { o: number; h: number; l: number; c: number }
interface SymInfo { priceScale: number; qtyScale: number }

const symbols = new Map<string, SymInfo>();
const hist = new Map<string, Bar[]>();
const entryBar = new Map<string, number>();
const kindOf = new Map<string, 'dip' | 'idle'>();
const adds = new Map<string, number>();
const peak = new Map<string, number>();
const coolUntil = new Map<string, number>();
let quoteScale = 6;
let warmupBars = 0;
let cash = 0;
let equity = 0;
let positions = new Map<string, { qty: number; cost: number }>();
let lastTradeBar = -1;
let tradesSent = 0;
let orderSeq = 0;

function ret(sym: string, n: number): number {
  const h = hist.get(sym)!;
  if (h.length <= n) return 0;
  return h[h.length - 1].c / h[h.length - 1 - n].c - 1;
}
function posValue(sym: string): number {
  const p = positions.get(sym);
  const h = hist.get(sym);
  if (!p || !h || h.length === 0) return 0;
  // c is already USDC per unit; qty is raw units at qtyScale.
  return (p.qty * h[h.length - 1].c * 10 ** quoteScale) / 10 ** symbols.get(sym)!.qtyScale;
}
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

type Order =
  | { side: 'buy'; client_id: string; symbol: string; notional_quote_units: string; max_slippage_bps: number }
  | { side: 'sell'; client_id: string; symbol: string; qty: string; max_slippage_bps: number };

function decide(seq: number): Order[] {
  const orders: Order[] = [];
  const syms = [...symbols.keys()];
  const have24 = syms.every((s) => hist.get(s)!.length > 24);
  const basket24 = have24 ? median(syms.map((s) => ret(s, 24))) : 0;
  const bull = have24 && basket24 >= 0;
  const selling = new Set<string>();

  // ---- exits first: take-profit, trailing stop, stop-loss, time stop ----
  for (const sym of syms) {
    const p = positions.get(sym);
    if (!p) continue;
    const h = hist.get(sym)!;
    const close = h[h.length - 1].c;
    if (!entryBar.has(sym)) {
      entryBar.set(sym, seq);
      if (!kindOf.has(sym)) kindOf.set(sym, 'dip');
      peak.set(sym, close);
    }
    peak.set(sym, Math.max(peak.get(sym) ?? close, close));
    const gain = p.cost > 0 ? posValue(sym) / p.cost - 1 : 0;
    const peakGain = p.cost > 0 && p.qty > 0
      ? (peak.get(sym)! / close) * (gain + 1) - 1
      : gain;
    const age = seq - (entryBar.get(sym) ?? seq);
    const isIdle = kindOf.get(sym) === 'idle';
    const tp = isIdle ? P.idleTp : bull ? P.tpBull : P.tp;
    const tstop = isIdle ? P.idleTstop : P.tstop;
    const exit =
      gain >= tp ||
      gain <= -P.sl ||
      (bull && !isIdle && peakGain >= P.trailArm && close <= peak.get(sym)! * (1 - P.trailBull)) ||
      (age >= tstop && gain >= -0.01);
    if (exit) {
      orders.push({
        side: 'sell', client_id: `o${++orderSeq}`, symbol: sym,
        qty: String(Math.floor(p.qty)), max_slippage_bps: P.slipBps,
      });
      selling.add(sym);
      // Cooldown counts from the fill bar (next bar), not the decision bar.
      coolUntil.set(sym, seq + 1 + P.cooldown);
      entryBar.delete(sym); kindOf.delete(sym); adds.delete(sym); peak.delete(sym);
      lastTradeBar = seq;
      tradesSent++;
    }
  }

  // ---- washout candidates, deepest drop first ----------------------------
  const held = syms.filter((s) => positions.has(s) && !selling.has(s));
  const cands: { drop: number; sym: string; kind: 'dip' | 'add' }[] = [];
  for (const sym of syms) {
    if (selling.has(sym)) continue;
    const h = hist.get(sym)!;
    if (h.length <= P.win) continue;
    const drop = ret(sym, P.win);
    if (drop > -P.thr) continue;
    if (positions.has(sym)) {
      // Staged sizing: one top-up toward full weight on a second washout
      // well below average cost.
      const p = positions.get(sym)!;
      const gain = p.cost > 0 ? posValue(sym) / p.cost - 1 : 0;
      if ((adds.get(sym) ?? 0) < 1 && gain <= -P.addDrop &&
          seq - (entryBar.get(sym) ?? seq) >= 2) {
        cands.push({ drop, sym, kind: 'add' });
      }
    } else if (seq >= (coolUntil.get(sym) ?? -1)) {
      cands.push({ drop, sym, kind: 'dip' });
    }
  }
  cands.sort((a, b) => a.drop - b.drop || (a.sym < b.sym ? -1 : 1));

  let slots = P.maxPos - held.length;
  let cashAvail = cash;
  for (const { sym, kind } of cands) {
    if (kind === 'dip' && slots <= 0) continue;
    const cur = posValue(sym);
    const want = Math.min(equity * P.size - cur, cashAvail * 0.99, equity * 0.245 - cur);
    if (want < equity * 0.02) continue;
    orders.push({
      side: 'buy', client_id: `o${++orderSeq}`, symbol: sym,
      notional_quote_units: String(Math.floor(want)), max_slippage_bps: P.slipBps,
    });
    cashAvail -= want;
    lastTradeBar = seq;
    tradesSent++;
    if (kind === 'dip') {
      slots--;
      entryBar.set(sym, seq + 1);
      kindOf.set(sym, 'dip');
      adds.set(sym, 0);
      peak.delete(sym);
    } else {
      adds.set(sym, (adds.get(sym) ?? 0) + 1);
    }
  }

  // ---- activity probe: never sit idle in a calm tape ---------------------
  // Escalates when the trade count is behind schedule for a 72-bar window,
  // so the minimum-trades guardrail is met even if washouts never come.
  const elapsed = seq - warmupBars;
  const force =
    seq - lastTradeBar >= 6 &&
    ((elapsed >= 30 && tradesSent < 4) || (elapsed >= 48 && tradesSent < 7));
  if (orders.length === 0 && held.length < P.maxPos && have24 &&
      (seq - lastTradeBar >= P.idle || force)) {
    const ranked = syms
      .filter((s) => !positions.has(s))
      .sort((a, b) => ret(b, 24) - ret(a, 24) || (a < b ? -1 : 1));
    const sym = ranked[0];
    if (sym && ret(sym, 24) >= P.idleMin24 && seq >= (coolUntil.get(sym) ?? -1)) {
      const want = Math.min(equity * P.idleSize, cashAvail * 0.99);
      if (want >= equity * 0.02) {
        orders.push({
          side: 'buy', client_id: `o${++orderSeq}`, symbol: sym,
          notional_quote_units: String(Math.floor(want)), max_slippage_bps: P.slipBps,
        });
        entryBar.set(sym, seq + 1);
        kindOf.set(sym, 'idle');
        adds.set(sym, 0);
        peak.delete(sym);
        lastTradeBar = seq;
        tradesSent++;
      }
    }
  }
  return orders;
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of rl) {
  if (!line.trim()) continue;
  const msg = JSON.parse(line);
  if (msg.type === 'hello') {
    quoteScale = msg.capital.quote_scale;
    warmupBars = msg.warmup_bars ?? 0;
    cash = Number(BigInt(msg.capital.quote_units));
    equity = cash;
    lastTradeBar = warmupBars - 1;
    for (const s of msg.symbols) {
      symbols.set(s.symbol, { priceScale: s.price_scale, qtyScale: s.qty_scale });
      hist.set(s.symbol, []);
    }
  } else if (msg.type === 'batch') {
    for (const b of msg.bars) {
      const info = symbols.get(b.symbol);
      if (!info) continue;
      const sc = 10 ** info.priceScale;
      hist.get(b.symbol)!.push({
        o: Number(BigInt(b.o)) / sc, h: Number(BigInt(b.h)) / sc,
        l: Number(BigInt(b.l)) / sc, c: Number(BigInt(b.c)) / sc,
      });
    }
    cash = Number(BigInt(msg.account.cash_quote_units));
    equity = Number(BigInt(msg.account.equity_quote_units));
    positions = new Map(msg.account.positions.map((p: any) => [
      p.symbol, { qty: Number(BigInt(p.qty)), cost: Number(BigInt(p.cost_quote_units)) },
    ]));
    const orders = msg.seq < warmupBars ? [] : decide(msg.seq);
    process.stdout.write(JSON.stringify({ type: 'reply', seq: msg.seq, orders }) + '\n');
  } else if (msg.type === 'done') {
    break;
  }
}
