// SPDX-License-Identifier: GPL-3.0-only
//! Offline only. Built beside a temporary copy of the native modules.
//! The environment sends an outcome only at maturity. The learner never sees the label.
use crate::actor::{Actor, Decision};
use crate::control::{normalize, Hot};
use crate::exchange::{Reader, Snapshot};
use crate::lane::{Event, Lane, Model};
use crate::motor::Point;
use crate::sleep::{Teacher, Update};
use std::cell::Cell;
use std::mem::size_of;
use std::time::Instant;

const STEPS: usize = 680;
const HOLD: usize = 48;
const TAIL: usize = 42;
const FLUSH: usize = STEPS + 1;
const COUNT: usize = FLUSH + HOLD + 6 * TAIL;
const EACH: u64 = 1 << 63;
const PERIOD: u64 = 1_000_000;
const LEASE: u64 = 8 * PERIOD;
type X = [f64; 4];
type Votes = [f64; 2];
type Row = [u16; 13];
type Input = [X; STEPS + HOLD];

thread_local! {
    static DIST: Cell<usize> = const { Cell::new(0) };
    static READOUT: Cell<usize> = const { Cell::new(0) };
}
pub(crate) fn distance(n: usize) {
    DIST.with(|v| v.set(v.get() + n));
}
pub(crate) fn prototype() {
    READOUT.with(|v| v.set(v.get() + 1));
}
fn release(t: usize) -> u64 {
    t as u64 * PERIOD + 1
}
fn unit(mut x: X) -> X {
    assert!(normalize(&mut x));
    x
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Single,
    Clear,
    Keep,
    Invert,
    Label,
    Background,
    Filter,
    Native,
    H24,
    H48,
    K48,
    K192,
}
use Arm::*;
const ARMS: [Arm; 12] = [
    Single, Clear, Keep, Invert, Label, Background, Filter, Native, H24, H48, K48, K192,
];

#[derive(Default, Clone, Copy, PartialEq)]
struct Ticket {
    source: usize,
    version: usize,
    issued: usize,
    key: [f64; 16],
    votes: Votes,
}
#[derive(Clone, Copy)]
struct Delivery {
    ticket: Ticket,
    correct: bool,
}
#[derive(Clone, Default, PartialEq)]
struct Queue([Option<Ticket>; 5]);
impl Queue {
    fn send(&mut self, p: Ticket) {
        let slot = &mut self.0[p.source % 5];
        assert!(slot.is_none());
        *slot = Some(p);
    }
    // This is the only interface with the environment's hidden answers.
    fn take(&mut self, t: usize, delay: usize, answers: &[u8; STEPS]) -> Option<Delivery> {
        let j = t.checked_sub(delay + 1)?;
        let p = self.0[j % 5].take()?;
        assert_eq!(p.source, j);
        Some(Delivery {
            ticket: p,
            correct: p.issued == answers[j] as usize,
        })
    }
}

struct Worker {
    lane: Box<Lane>,
    teacher: Box<Teacher>,
    actor: Box<Actor>,
}
impl Worker {
    fn new(guard: bool) -> Self {
        let mut p = Box::<Lane>::new_uninit();
        let mut a = Box::<Actor>::new_uninit();
        let mut b = Box::<Teacher>::new_uninit();
        // All three regions are private, aligned and initialized by the native ABI.
        let mut w = unsafe {
            assert_eq!(
                crate::abi::tfcd_initialize(
                    p.as_mut_ptr().cast(),
                    a.as_mut_ptr().cast(),
                    b.as_mut_ptr().cast()
                ),
                0
            );
            Self {
                lane: p.assume_init(),
                teacher: b.assume_init(),
                actor: a.assume_init(),
            }
        };
        if guard {
            assert!(w.teacher.enable_filter());
        }
        w
    }
    fn finish(&mut self, model: &Model, source: Option<usize>) -> usize {
        let mut u = Update::default();
        // No concurrent observer, exactly one producer and consumer.
        let n = unsafe {
            self.teacher
                .microstep(&self.lane, std::slice::from_ref(model), EACH, false, &mut u)
        };
        assert_eq!(n, i32::from(source.is_some()));
        if let Some(j) = source {
            assert_eq!((u.source, u.release_ns), (j as u64, release(j)));
            assert_eq!(unsafe { self.teacher.submit(&self.lane, true) }, 0);
        }
        u.changed as usize
    }
}

#[derive(Default)]
struct Frame {
    action: usize,
    context: usize,
    trigger: bool,
    safe: bool,
    kept: bool,
    conflict: bool,
    delivered: usize,
    version: usize,
    stamp: usize,
    length: usize,
    trained: usize,
}
impl Frame {
    fn row(self) -> Row {
        let n = DIST.with(|v| v.replace(0));
        let b = READOUT.with(|v| v.replace(0));
        assert!(n <= 408 && b <= 10 && self.action <= 1 && self.context < 8 && self.length <= 192);
        [
            self.action,
            self.context,
            self.trigger as usize,
            self.safe as usize,
            self.kept as usize,
            self.conflict as usize,
            self.delivered,
            self.version,
            n,
            self.stamp,
            self.length,
            self.trained,
            b,
        ]
        .map(|x| u16::try_from(x).unwrap())
    }
}

struct Background {
    work: Worker,
    reader: Reader,
    snapshot: Snapshot,
}
impl Background {
    fn receive(&mut self, stamp: usize) {
        // This private lane has no other readers.
        if unsafe {
            self.reader
                .take(&self.work.lane.snapshots, &mut self.snapshot)
        } {
            assert_eq!(self.snapshot.checksum, self.snapshot.check_value());
        }
        assert_eq!(
            stamp,
            if self.snapshot.serial == 0 {
                0
            } else {
                1 + self.snapshot.observed as usize
            }
        );
    }
    fn teach(&mut self, m: &Model, due: Option<Delivery>, x: &Input, bank: usize) -> usize {
        if let Some(d) = due {
            let j = d.ticket.source;
            let e = Event {
                tick: j as u64,
                release: release(j),
                group: 0,
                x: x[j],
                action: d.ticket.issued as u64,
                reward: d.correct as u64,
                context: bank as u64,
            };
            assert!(unsafe { self.work.lane.enqueue(e) });
        }
        self.work.finish(m, due.map(|d| d.ticket.source))
    }
    fn augment(&self, m: &Model, q: &X, bank: usize, v: &mut Votes) {
        let mut key = [0.; 16];
        let mut p = Point::ZERO;
        assert!(m.infer(q, &self.snapshot.weights, &m.basis, &mut key, &mut p));
        prototype();
        for (score, weights) in v.iter_mut().zip(self.snapshot.readout[bank]) {
            let sim = key.iter().zip(weights).map(|(a, b)| a * b).sum::<f64>();
            *score += 4. * (sim * std::f64::consts::FRAC_1_SQRT_2 - 0.7).max(0.);
        }
    }
}

// These are all mutable state of an R branch. The background worker exists only for G/P.
#[derive(Clone)]
struct Memory {
    pending: Queue,
    local: Hot,
    banks: [Hot<96>; 2],
    positive: [usize; 2],
    version: usize,
    fast: f64,
    slow: f64,
    published: usize,
    visible: usize,
}
impl Memory {
    fn new() -> Self {
        Self {
            pending: Queue::default(),
            local: Hot::ZERO,
            banks: [Hot::ZERO; 2],
            positive: [0; 2],
            version: 0,
            fast: 0.,
            slow: 0.,
            published: 0,
            visible: 0,
        }
    }
    fn change(&mut self, mode: Arm) {
        let old = self.version % 2;
        self.version += 1;
        let bank = self.version % 2;
        match mode {
            Clear => {
                self.banks[bank] = Hot::ZERO;
                self.positive[bank] = 0;
            }
            Invert => {
                let mut prev = self.banks[old];
                for a in &mut prev.decisions[..prev.size] {
                    *a = a.signum() * (3 - a.abs());
                }
                self.banks[bank] = prev;
                self.positive[bank] = self.positive[old];
            }
            Keep => {}
            _ => unreachable!(),
        }
    }
    fn settle(
        &mut self,
        cfg: Config,
        env: &Stream,
        t: usize,
        override_once: Option<Arm>,
        frame: &mut Frame,
    ) -> Option<Delivery> {
        let d = self.pending.take(t, env.delay, env.answers)?;
        let p = d.ticket;
        frame.delivered = p.source + 1;
        let obs = unit(env.x[p.source]);
        self.local.add(obs, p.issued, d.correct);
        if p.version != self.version {
            return None;
        }
        frame.kept = true;
        self.published = p.source + 1;
        let gate = if self.slow < 0.03 { 0.2 } else { 1.0 };
        let val = p.votes[p.issued];
        frame.conflict = if d.correct { val < -gate } else { val > gate };
        frame.trigger =
            cfg.switch != Single && frame.conflict && (self.slow < 0.03 || self.fast >= 1.1);
        if frame.trigger {
            self.change(override_once.unwrap_or(cfg.switch));
        }
        let bank = self.version % 2;
        if matches!(cfg.arm, Label | Background | Filter) {
            self.banks[bank].add(obs, p.issued ^ usize::from(!d.correct), true);
        } else {
            self.banks[bank].add(obs, p.issued, d.correct);
        }
        self.positive[bank] += usize::from(d.correct);
        Some(d)
    }
    fn predict(
        &self,
        env: &Stream,
        q: &X,
        t: usize,
        teacher: Option<&Background>,
    ) -> (Frame, Votes) {
        let b = self.version % 2;
        let mut v = self.banks[b].votes(&unit(*q));
        let expired = self.visible == 0 || release(t) + 10 - release(self.visible - 1) > LEASE;
        if let Some(bg) = teacher.filter(|_| !expired) {
            bg.augment(env.model, q, b, &mut v);
        }
        let f = Frame {
            context: b,
            version: self.version,
            length: self.banks[b].size,
            safe: expired,
            stamp: self.visible,
            ..Frame::default()
        };
        (f, v)
    }
    fn step(
        &mut self,
        cfg: Config,
        env: &Stream,
        t: usize,
        mut teacher: Option<&mut Background>,
        override_once: Option<Arm>,
    ) -> Row {
        self.visible = self.published;
        if let Some(bg) = teacher.as_mut() {
            bg.receive(self.visible);
        }
        let mut settled = Frame::default();
        let accepted = self.settle(cfg, env, t, override_once, &mut settled);
        let q = if t < STEPS { env.x[t] } else { env.x[0] };
        let (mut f, mut v) = self.predict(env, &q, t, teacher.as_deref());
        f.kept = settled.kept;
        f.delivered = settled.delivered;
        f.trigger = settled.trigger;
        f.conflict = settled.conflict;
        if t < STEPS {
            let unsure = v[0].max(v[1]) <= 0.2 || self.positive[f.context] < 8;
            let stimulus = if f.conflict { 1.63 } else { 0. } + if unsure { 0.96 } else { 0. };
            self.fast = 0.35 * self.fast + 0.65 * stimulus;
            self.slow = 0.97 * self.slow + 0.03 * stimulus;
            if f.safe {
                v = self.local.votes(&unit(q));
            }
            f.action = usize::from(v[1] > v[0]);
            if env.asked[t] != 0 {
                self.pending.send(Ticket {
                    source: t,
                    version: self.version,
                    issued: f.action,
                    votes: v,
                    ..Ticket::default()
                });
            }
        }
        if let Some(bg) = teacher {
            f.trained = bg.teach(env.model, accepted, env.x, f.context);
        }
        f.row()
    }
    fn frozen(&self, env: &Stream, q: &X, bg: Option<&Background>) -> Row {
        let (mut f, mut v) = self.predict(env, q, STEPS, bg);
        if f.safe {
            v = self.local.votes(&unit(*q));
        }
        f.action = usize::from(v[1] > v[0]);
        f.row()
    }
}

#[derive(Clone, Copy)]
struct Config {
    arm: Arm,
    switch: Arm,
}
struct Stream<'a> {
    x: &'a Input,
    answers: &'a [u8; STEPS],
    asked: &'a [u8; STEPS],
    model: &'a Model,
    delay: usize,
}
type Rows = [Row; COUNT];

fn experiment(
    cfg: Config,
    env: &Stream,
    probe: bool,
    out: &mut Rows,
    start: &mut [u64],
    nanos: &mut [u64],
) {
    let mut m = Memory::new();
    let mut teacher = matches!(cfg.arm, Background | Filter).then(|| Background {
        work: Worker::new(cfg.arm == Filter),
        reader: Reader::new(),
        snapshot: Snapshot::ZERO,
    });
    for t in 0..FLUSH {
        // A diagnostic fork cannot change the prefix, the schedule or the issuing policy.
        let candidate = if probe {
            [300, 560]
                .into_iter()
                .enumerate()
                .find(|&(i, s)| start[i] == 0 && s <= t && t < s + TAIL && m.version > 0)
        } else {
            None
        };
        let saved = candidate.map(|_| m.clone());
        let now = Instant::now();
        out[t] = m.step(cfg, env, t, teacher.as_mut(), None);
        nanos[t] = now.elapsed().as_nanos() as u64;
        if let (Some((i, _)), Some(before)) = (candidate, saved) {
            if out[t][2] == 1 {
                assert!(cfg.arm == Keep && teacher.is_none());
                start[i] = t as u64;
                for (k, once) in [Keep, Clear, Invert].into_iter().enumerate() {
                    let mut fork = before.clone();
                    for offset in 0..TAIL {
                        let j = FLUSH + HOLD + (3 * i + k) * TAIL + offset;
                        out[j] =
                            fork.step(cfg, env, t + offset, None, (offset == 0).then_some(once));
                    }
                }
            }
        }
    }
    assert!(m.pending == Queue::default());
    for k in 0..HOLD {
        out[FLUSH + k] = m.frozen(env, &env.x[STEPS + k], teacher.as_ref());
    }
    for (i, t) in start[..2].iter().enumerate().filter(|(_, t)| **t > 0) {
        let ix = FLUSH + HOLD + 3 * i * TAIL;
        assert_eq!(&out[ix..ix + TAIL], &out[*t as usize..*t as usize + TAIL]);
    }
}

// A raw Euclidean store. A tied fifth neighbour goes to the newer record.
struct Five<const N: usize> {
    data: [(X, usize); N],
    used: usize,
}
impl<const N: usize> Five<N> {
    fn pick(&self, q: X) -> usize {
        let n = N.min(self.used);
        distance(n);
        let mut best = [(f64::INFINITY, usize::MAX, 0usize); 5];
        for age in 0..n {
            let (x, label) = self.data[(self.used - 1 - age) % N];
            let d = (0..4).map(|i| (x[i] - q[i]) * (x[i] - q[i])).sum::<f64>();
            let mut here = (d, age, label);
            for old in &mut best {
                if here < *old {
                    std::mem::swap(old, &mut here);
                }
            }
        }
        let k = 5.min(n);
        let ones = best[..k].iter().map(|v| v.2).sum::<usize>();
        if 2 * ones == k {
            best.iter().min_by_key(|v| v.1).unwrap().2
        } else {
            usize::from(2 * ones > k)
        }
    }
}
trait Local {
    fn learn(&mut self, x: X, p: Ticket, ok: bool);
    fn ask(&self, x: X) -> (usize, usize);
}
impl<const N: usize> Local for Five<N> {
    fn learn(&mut self, x: X, p: Ticket, ok: bool) {
        self.data[self.used % N] = (x, p.issued ^ usize::from(!ok));
        self.used += 1;
    }
    fn ask(&self, x: X) -> (usize, usize) {
        (self.pick(x), self.used.min(N))
    }
}
impl<const N: usize> Local for Hot<N> {
    fn learn(&mut self, x: X, p: Ticket, ok: bool) {
        self.add(unit(x), p.issued, ok);
    }
    fn ask(&self, x: X) -> (usize, usize) {
        let v = self.votes(&unit(x));
        (usize::from(v[1] > v[0]), self.size)
    }
}
fn local(mut mem: impl Local, env: &Stream, out: &mut Rows, nanos: &mut [u64]) {
    let mut q = Queue::default();
    for t in 0..FLUSH + HOLD {
        let now = Instant::now();
        let mut f = Frame::default();
        if t <= STEPS {
            if let Some(d) = q.take(t, env.delay, env.answers) {
                f.delivered = d.ticket.source + 1;
                f.kept = true;
                mem.learn(env.x[d.ticket.source], d.ticket, d.correct);
            }
        }
        if t != STEPS {
            (f.action, f.length) = mem.ask(env.x[if t < STEPS { t } else { t - 1 }]);
            if t < STEPS && env.asked[t] == 1 {
                q.send(Ticket {
                    source: t,
                    issued: f.action,
                    ..Ticket::default()
                });
            }
        }
        out[t] = f.row();
        if t < STEPS {
            nanos[t] = now.elapsed().as_nanos() as u64;
        }
    }
    assert!(q == Queue::default());
}

// The immediate arm uses the native begin/seal, guard, publication and recall.
// The delayed adapter restores the issued observation and votes, never a re-prediction.
fn native_stream(env: &Stream, out: &mut Rows, nanos: &mut [u64]) {
    let mut w = Worker::new(true);
    let mut q = Queue::default();
    let mut version = 0;
    for t in 0..FLUSH {
        let now = Instant::now();
        let mut f = Frame::default();
        let mut code = if t == 0 { 2 } else { 3 }; // 3 = no contextual delivery in this test build.
        let mut kept = None;
        let a = &mut w.actor;
        if let Some(d) = q.take(t, env.delay, env.answers) {
            let p = d.ticket;
            f.delivered = p.source + 1;
            if p.version == version {
                a.last_key = p.key;
                a.last_votes = p.votes;
                a.last_x = env.x[p.source];
                a.last_action = p.issued;
                a.last_release = release(p.source);
                kept = Some(p.source);
                code = d.correct as u64;
                f.kept = true;
                f.conflict = if d.correct {
                    p.votes[p.issued] < -0.2
                } else {
                    p.votes[p.issued] > 0.2
                };
            } else {
                a.fallback.add(unit(env.x[p.source]), p.issued, d.correct);
            }
        }
        let old = a.context;
        let mut d = Decision::default();
        let tick = release(t);
        let x = &env.x[t % STEPS];
        // The worker holds the only handles and never overlaps decision and publication.
        assert_eq!(
            unsafe {
                a.begin(
                    &w.lane, env.model, x, t as u64, EACH, tick, tick, code, LEASE, true, &mut d,
                )
            },
            0
        );
        assert_eq!(a.seal(tick + 10, LEASE, true, &mut d), 0);
        assert!(d.safe <= 1);
        f.trigger = old != a.context;
        version += usize::from(f.trigger);
        f.version = version;
        f.action = d.issued as usize;
        f.context = a.context;
        f.length = a.hot[a.context].size;
        f.safe = d.safe != 0;
        f.stamp = if d.serial != 0 {
            d.observed as usize + 1
        } else {
            0
        };
        if t < STEPS && env.asked[t] == 1 {
            q.send(Ticket {
                source: t,
                version,
                issued: f.action,
                key: a.last_key,
                votes: a.last_votes,
            });
        }
        f.trained = w.finish(env.model, kept);
        out[t] = f.row();
        nanos[t] = now.elapsed().as_nanos() as u64;
    }
    assert!(q == Queue::default());
    let a = &w.actor;
    for k in 0..HOLD {
        let point = &env.x[STEPS + k];
        let safe = out[STEPS][3] != 0;
        let action = if safe {
            let v = a.fallback.votes(&unit(*point));
            usize::from(v[1] > v[0])
        } else {
            a.recall(env.model, point, a.context).unwrap()
        };
        out[FLUSH + k] = Frame {
            action,
            context: a.context,
            safe,
            version,
            length: a.hot[a.context].size,
            stamp: out[STEPS][9] as usize,
            ..Frame::default()
        }
        .row();
    }
}

fn sizes(arm: Arm) -> (usize, usize) {
    let worker = size_of::<Lane>() + size_of::<Teacher>() + size_of::<Actor>();
    let active = match arm {
        Native => worker + size_of::<Queue>(),
        H24 => size_of::<Hot>() + size_of::<Queue>(),
        H48 => size_of::<Hot<48>>() + size_of::<Queue>(),
        K48 => size_of::<Five<48>>() + size_of::<Queue>(),
        K192 => size_of::<Five<192>>() + size_of::<Queue>(),
        Background | Filter => size_of::<Memory>() + worker + size_of::<Background>(),
        _ => size_of::<Memory>(),
    };
    (active, size_of::<Model>())
}

/// # Safety
/// Private, single-caller study ABI. Provide one certified aligned model, 728 rows of
/// four finite doubles, 680 byte labels and requests, and disjoint, zeroed outputs
/// of COUNT rows, 6 metadata words and FLUSH timing words.
#[no_mangle]
pub unsafe extern "C" fn tfcd_ablation(
    arm: u32,
    dual: u32,
    delay: u32,
    fork: u32,
    model: *const Model,
    x: *const Input,
    y: *const [u8; STEPS],
    plan: *const [u8; STEPS],
    rows: *mut Rows,
    metadata: *mut [u64; 6],
    times: *mut [u64; FLUSH],
) -> i32 {
    if arm as usize >= ARMS.len()
        || dual > 1
        || !matches!(delay, 0 | 4)
        || fork > 1
        || model.is_null()
        || x.is_null()
        || plan.is_null()
        || y.is_null()
        || rows.is_null()
        || metadata.is_null()
        || times.is_null()
    {
        return -1;
    }
    let kind = ARMS[arm as usize];
    if fork != 0 && kind != Keep {
        return -2;
    }
    let (env, out, meta, ns) = unsafe {
        (
            Stream {
                x: &*x,
                answers: &*y,
                asked: &*plan,
                model: &*model,
                delay: delay as usize,
            },
            &mut *rows,
            &mut *metadata,
            &mut *times,
        )
    };
    if env.asked.iter().chain(env.answers.iter()).any(|v| *v > 1)
        || env.asked[STEPS - env.delay..].contains(&1)
        || env.x.iter().any(|v| {
            v.iter().any(|a| !a.is_finite() || a.abs() > 128.)
                || v.iter().map(|a| a * a).sum::<f64>() < 1e-28
        })
    {
        return -3;
    }
    crate::dispatch::initialize();
    out.fill([0; 13]);
    meta.fill(0);
    ns.fill(0);
    DIST.with(|v| v.set(0));
    READOUT.with(|v| v.set(0));
    let (state, model_bytes) = sizes(kind);
    meta[2] = state as u64;
    meta[3] = model_bytes as u64;
    meta[4] = size_of::<Queue>() as u64;
    meta[5] = size_of::<Memory>() as u64;
    let switch = match kind {
        Label | Background | Filter => {
            if dual == 1 {
                Keep
            } else {
                Single
            }
        }
        _ => kind,
    };
    match kind {
        Native => native_stream(&env, out, ns),
        H24 => local(Hot::<24>::ZERO, &env, out, ns),
        H48 => local(Hot::<48>::ZERO, &env, out, ns),
        K48 => local(
            Five::<48> {
                data: [([0.; 4], 0); 48],
                used: 0,
            },
            &env,
            out,
            ns,
        ),
        K192 => local(
            Five::<192> {
                data: [([0.; 4], 0); 192],
                used: 0,
            },
            &env,
            out,
            ns,
        ),
        _ => experiment(Config { arm: kind, switch }, &env, fork != 0, out, meta, ns),
    }
    0
}
