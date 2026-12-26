"""Cost-aware adaptive draft steps (SGLANG_DET_ADAPTIVE_COST=1 with --speculative-adaptive; candidate steps from the
adaptive config, e.g. {"1": {"candidate_steps": [0, 1, 2, 3, 4, 5]}}).

SGLang's AdaptiveStepSlot moves the step count by the EMA of accepted drafts alone; the best step count also depends on
what a round costs on this GPU at this batch size (kernel tilings, verify width, draft cost, context length). Here,
per CUDA-graph batch-size bucket:
  * round time T(D): the period between the ends of consecutive decode rounds on the compute stream (CUDA events, read
    back lazily, no host synchronisation): the round's own work plus whatever else the stream runs or waits for between
    rounds (scheduler work, step switches, idle gaps). Periods that contain a prefill forward, the first period
    after a change of step count, and the first round of each (bucket, D) (its CUDA graphs launch for the first time,
    several ms once) are not used. EMA per (bucket, D);
  * acceptance: pooled prefix acceptance a_k = P(the first k drafts are all correct), counted only where k <= the D
    the round ran with; steps past the longest observed continue the last conditional rate a_k / a_(k-1);
  * choice: the D with the most expected tokens per millisecond, (1 + a_1 + ... + a_D) / T(D).
A (bucket, D) without a measurement takes its time from up to three nearest buckets that measured D and a step count
this bucket measured (their ratio, weighted by samples), else linearly in batch size, to rank the candidates. Every candidate is measured once somewhere (the cost is not smooth in D: verifies of 5+ rows switch
GDN kernels); in a bucket the batch stays in (4+ consecutive rounds), the predicted best and any candidate predicted
within 3% of it are measured there (two rounds each); a bucket only passed through uses the estimates. Every `reprobe` rounds in a bucket one neighbour of the current choice is
re-measured for explore_rounds + 1 rounds (round time drifts as contexts grow). A switch needs `margin` predicted gain.

Output never depends on the step count under the deterministic modes (the target's seeded verify decides every token),
so this policy only changes speed. Diagnostics: SGLANG_DET_ADAPTIVE_COST_LOG=1 logs each change of choice.
"""
import bisect
import collections
import logging
import math
import os

import torch

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return os.environ.get("SGLANG_DET_ADAPTIVE_COST", "0") == "1"


class _Bucket:
    __slots__ = ("t", "n", "num", "den", "rounds", "choice", "probe_turn", "ran", "streak", "launched", "probe_left",
                 "probe_d")

    def __init__(self, kmax):
        self.t = {}            # D -> EMA round ms
        self.n = collections.Counter()
        self.num = [0.0] * (kmax + 1)
        self.den = [0.0] * (kmax + 1)
        self.rounds = 0
        self.choice = None
        self.probe_turn = 0
        self.ran = collections.Counter()   # rounds run per step count (diagnostics)
        self.streak = 0                    # consecutive rounds in this bucket
        self.launched = collections.Counter()   # rounds launched per step count (the first one is not timed)
        self.probe_left = 0                # rounds left of a periodic re-measure
        self.probe_d = None


class CostAwareParams:
    """AdaptiveSpecPolicy (see adaptive_runtime_state.py) choosing steps by measured cost and pooled acceptance."""

    def __init__(self, initial_steps: int, candidate_steps, alpha=0.3, decay=0.995, reprobe=96, explore_rounds=2,
                 margin=0.015, close=0.03):
        self._cands = sorted(set(int(s) for s in candidate_steps))
        assert self._cands, "no candidate steps"
        self.initial = initial_steps if initial_steps in self._cands else self._cands[-1]
        self.kmax = max(self._cands)
        self.alpha, self.decay, self.reprobe, self.explore_rounds, self.margin = alpha, decay, reprobe, explore_rounds, margin
        self.close = close
        self._cuda_graph_bs = None
        self._b = {}
        self._pending = collections.deque()     # (bucket, D, bs, ev_prev_end, ev_end) awaiting completion
        self._open = None
        self._last_end = None                    # (event, D) of the previous decode round, None after a prefill
        self._swpending = collections.deque()    # first periods after a step change (diagnostics: switch cost)
        self._sw_n = 0
        self._sw_excess = 0.0
        self._first = collections.deque()        # first timed-able periods of a (bucket, D) (diagnostics: first launch)
        self._fl_n = 0
        self._fl_excess = 0.0
        self._done = collections.deque()         # (bucket, D, bs) rounds launched, awaiting verify results
        self._log = os.environ.get("SGLANG_DET_ADAPTIVE_COST_LOG", "0") == "1"
        self._last_key = None
        # acceptance pooled over all buckets (it depends on the text, hardly on the batch size; per-bucket counts from a
        # few probe rounds overstated the acceptance of long drafts)
        self._gnum = [0.0] * (self.kmax + 1)
        self._gden = [0.0] * (self.kmax + 1)

    # ------------------------------------------------------------------ policy protocol
    @property
    def candidate_steps(self):
        return list(self._cands)

    def set_cuda_graph_bs(self, cuda_graph_bs):
        self._cuda_graph_bs = sorted(cuda_graph_bs) if cuda_graph_bs else None

    def cuda_graph_bs_for_step(self, step):
        return list(self._cuda_graph_bs) if self._cuda_graph_bs is not None else None

    def _bucket_key(self, bs):
        if not self._cuda_graph_bs:
            return bs
        i = bisect.bisect_left(self._cuda_graph_bs, bs)
        return self._cuda_graph_bs[i] if i < len(self._cuda_graph_bs) else bs

    def _bucket(self, key):
        b = self._b.get(key)
        if b is None:
            b = self._b[key] = _Bucket(self.kmax)
        return b

    def get_steps_for_batch(self, batch_size: int) -> int:
        self._drain()
        if batch_size <= 0:
            return self._b[next(iter(self._b))].choice if self._b else self.initial
        key = self._bucket_key(batch_size)
        if self._log and self._last_key is not None and key != self._last_key:
            self._summary(self._last_key)
        b = self._bucket(key)
        b.streak = b.streak + 1 if key == self._last_key else 1
        if b.streak == 1:
            b.probe_left = 0
        self._last_key = key
        b.rounds += 1
        D = self._decide(key, b)
        b.choice = D
        b.ran[D] += 1
        return D

    def _summary(self, key):
        """Diagnostics (SGLANG_DET_ADAPTIVE_COST_LOG=1, at warning level so the engine's default log level shows it):
        what a bucket ran, its measured round times and its acceptance, when the batch leaves it."""
        b = self._b[key]
        a = self._prefix(b)
        self._drain_switches()
        if self._sw_n or self._fl_n:
            logger.warning("cost-aware steps: %d step switches so far, first period after a switch %.2f ms longer than "
                           "steady state on average; %d first launches of a (batch size, steps) pair, %.2f ms longer",
                           self._sw_n, self._sw_excess / max(1, self._sw_n), self._fl_n, self._fl_excess / max(1, self._fl_n))
        logger.warning("cost-aware steps: bucket %d ran %s | T ms %s (n %s) | a %s | tok/ms %s", key, dict(sorted(b.ran.items())),
                       {d: round(t, 2) for d, t in sorted(b.t.items())}, dict(sorted(b.n.items())),
                       [round(x, 3) for x in a[1:]],
                       {d: round(sum(a[: d + 1]) / t, 4) for d, t in sorted(b.t.items()) if t})

    def on_verify_complete(self, num_correct_drafts_per_req, batch_size: int):
        # rounds complete in launch order; results arrive for the oldest launched decode round
        while self._done and self._done[0][2] != batch_size:
            self._done.popleft()                 # a round whose results never came back (e.g. an idle batch)
        if not self._done:
            return None
        key, D, _ = self._done.popleft()
        b = self._bucket(key)
        for i in range(1, self.kmax + 1):
            b.num[i] *= self.decay
            b.den[i] *= self.decay
        for i in range(1, self.kmax + 1):
            self._gnum[i] *= self.decay
            self._gden[i] *= self.decay
        if D > 0 and num_correct_drafts_per_req:
            for n in num_correct_drafts_per_req:
                for k in range(1, D + 1):
                    b.den[k] += 1.0
                    self._gden[k] += 1.0
                    if n >= k:
                        b.num[k] += 1.0
                        self._gnum[k] += 1.0
        return None                              # decisions happen in get_steps_for_batch

    # ------------------------------------------------------------------ round timing (worker hooks)
    def round_begin(self, batch_size: int, steps: int):
        if batch_size <= 0 or not torch.cuda.is_available():
            self._open = None
            self._last_end = None
            return
        self._open = (self._bucket_key(batch_size), steps, batch_size)

    def round_end(self):
        if self._open is None:
            return
        key, D, bs = self._open
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        b = self._bucket(key)
        b.launched[D] += 1
        if self._last_end is not None and self._last_end[1] == D:
            if b.launched[D] > 1:
                self._pending.append((key, D, bs, self._last_end[0], ev))
            elif self._log:
                # the first round a (batch size, steps) pair runs: its CUDA graphs launch for the first time, which
                # costs several ms once (counted on its own in the diagnostics, never in the round time)
                self._first.append((key, D, self._last_end[0], ev))
        elif self._last_end is not None and self._log and b.launched[D] > 1:
            self._swpending.append((key, D, self._last_end[0], ev))
        self._done.append((key, D, bs))
        self._last_end = (ev, D)
        self._open = None

    def round_break(self):
        """A non-decode forward (prefill / extend) ran: the next period would contain it."""
        self._last_end = None

    def _drain_switches(self):
        while self._swpending and self._swpending[0][3].query():
            key, D, ev0, ev1 = self._swpending.popleft()
            t = self._b[key].t.get(D) if key in self._b else None
            if t:
                self._sw_n += 1
                self._sw_excess += ev0.elapsed_time(ev1) - t
        keep = collections.deque()
        while self._first and self._first[0][3].query():
            key, D, ev0, ev1 = self._first.popleft()
            t = self._b[key].t.get(D)
            if t:
                self._fl_n += 1
                self._fl_excess += ev0.elapsed_time(ev1) - t
            elif self._b[key].n[D] == 0 and len(keep) < 256:
                keep.append((key, D, ev0, ev1))   # no steady-state time yet; look again at the next summary
        self._first.extendleft(reversed(keep))

    def _drain(self):
        while self._pending and self._pending[0][4].query():
            key, D, _, ev0, ev1 = self._pending.popleft()
            ms = ev0.elapsed_time(ev1)
            b = self._bucket(key)
            if D in b.t:
                if ms > 3.0 * b.t[D]:            # an outlier (e.g. a prefill or a switch landed inside the window)
                    continue
                b.t[D] = (1 - self.alpha) * b.t[D] + self.alpha * ms
            else:
                b.t[D] = ms
            b.n[D] += 1

    # ------------------------------------------------------------------ decision
    def _prefix(self, b):
        """[1, a_1, ..., a_kmax]: prefix acceptance pooled over all buckets, extrapolated past the observed steps by the
        last conditional rate (b, the bucket, is kept for the diagnostics' signature)."""
        a = [1.0]
        for k in range(1, self.kmax + 1):
            # counts for position k only while they are recent and plentiful (decayed weight at least a quarter of
            # position 1's): acceptance drifts along a generation (openers are easier), so counts left over from a few
            # early probe rounds of a long draft overstate it; otherwise extrapolate from the fresh shorter positions
            if self._gden[k] >= 64 and self._gden[k] >= 0.25 * self._gden[1]:
                a.append(min(a[-1], self._gnum[k] / self._gden[k]))
            elif k == 1:
                a.append(0.75)                   # prior before any verify of this bucket
            else:
                r = a[-1] / a[-2] if a[-2] > 0 else 0.0
                a.append(a[-1] * r)
        return a

    def _time(self, key, b, D):
        if b.n[D] >= 2:
            return b.t[D]
        pts = sorted((k, bb.t[D]) for k, bb in self._b.items() if bb.n[D] >= 2 and k != key)
        if not pts:
            return None
        # borrow from the nearest bucket that also measured a step count this bucket measured: its time for D scaled by
        # the ratio of the two buckets' times for that common step count (a raw borrowed time compared with this
        # bucket's own measurements is biased by the batch-size difference)
        own = [d for d in self._cands if b.n[d] >= 2]
        if own:
            # up to three nearest such buckets, geometric mean weighted by the samples behind each ratio (one bucket's
            # few probe rounds alone can be off by several percent)
            lw = w = 0.0
            used = 0
            for k, _ in sorted(pts, key=lambda kv: abs(kv[0] - key)):
                bb = self._b[k]
                common = [d for d in own if bb.n[d] >= 2 and bb.t[d] > 0]
                if common:
                    ref = max(common, key=lambda d: min(b.n[d], bb.n[d]))
                    wi = float(min(bb.n[D], bb.n[ref]))
                    lw += wi * math.log(bb.t[D] * b.t[ref] / bb.t[ref])
                    w += wi
                    used += 1
                    if used == 3:
                        break
            if w > 0:
                return math.exp(lw / w)
        lo = [p for p in pts if p[0] < key]
        hi = [p for p in pts if p[0] > key]
        if lo and hi:
            (x0, y0), (x1, y1) = lo[-1], hi[0]
            return y0 + (y1 - y0) * (key - x0) / (x1 - x0)
        side = lo[-2:] if lo else hi[:2]
        if len(side) >= 2:                       # extrapolate from the two nearest on one side
            (x0, y0), (x1, y1) = side
            if x1 != x0:
                return max(y0, y1) if (key - x1) * (y1 - y0) < 0 else y1 + (y1 - y0) * (key - x1) / (x1 - x0)
        return side[-1][1] if lo else side[0][1]   # one bucket only: its time (ranks the candidates here)

    def _decide(self, key, b):
        cur = b.choice if b.choice is not None else self.initial
        settled = b.streak >= 4                  # no probing in a bucket the batch only passes through
        a = self._prefix(b)
        score = {}
        for D in self._cands:
            t = self._time(key, b, D)
            if t:
                score[D] = sum(a[: D + 1]) / t
        # 1. every candidate measured once somewhere (the cost is not smooth in D: verifies of 5+ rows switch kernels)
        if settled:
            for D in sorted(self._cands, key=lambda d: abs(d - cur)):
                if D not in score:
                    return D
        if not score:
            return cur
        best = max(score, key=score.get)
        # 2. in a settled bucket, measure here the predicted best and any candidate predicted within `close` of it (a
        #    near tie the estimates from neighbouring buckets cannot settle); the rest keep the neighbours' estimates
        #    (a decaying batch passes through dozens of buckets that rank the step counts alike)
        if settled:
            check = [best] + [D for D in self._cands if D != best and score[D] >= (1 - self.close) * score[best]]
            for D in check:
                if b.n[D] < self.explore_rounds:
                    return D
            # 3. periodic re-measure of a neighbour (round time drifts as contexts grow): explore_rounds + 1 rounds in a
            #    row (the first period after a switch is not timed)
            if b.probe_left > 0:
                b.probe_left -= 1
                return b.probe_d
            if self.reprobe and b.rounds % self.reprobe == 0 and b.choice is not None:
                j = self._cands.index(b.choice)
                nb = [self._cands[x] for x in (j - 1, j + 1) if 0 <= x < len(self._cands)]
                if nb:
                    b.probe_turn ^= 1
                    b.probe_d = nb[b.probe_turn % len(nb)]
                    b.probe_left = self.explore_rounds
                    return b.probe_d
        # 4. best expected tokens per ms, with hysteresis
        if cur in score and best != cur and score[best] < score[cur] * (1 + self.margin):
            return cur
        return best
