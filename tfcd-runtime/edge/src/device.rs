use super::{checksum, observation, Position, END, HEADER, LIMIT, MAX_PACKET, ROW};
use tfcd_imu::{Window, PENDING, RATE, WIDTH};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Argument = 1,
    Closed = 2,
    Clock = 3,
    Frame = 4,
    Overflow = 5,
}

pub struct Encoder {
    sensor: Window,
    start: Position,
    now: Position,
    dropped: u32,
    additions: u32,
    early: u32,
    n: u8,
    ended: bool,
    rows: [u8; ROW * LIMIT as usize],
}

impl Encoder {
    pub fn new(position: Position) -> Result<Self, Fault> {
        if !position.valid() {
            return Err(Fault::Clock);
        }
        Ok(Self {
            sensor: Window::new(position.through).map_err(|_| Fault::Clock)?,
            start: position,
            now: position,
            n: 0,
            dropped: 0,
            additions: 0,
            early: 0,
            ended: false,
            rows: [0; ROW * LIMIT as usize],
        })
    }

    /// The latest completed sensor second, possibly still in RAM.
    pub fn observed(&self) -> Position {
        self.now
    }

    pub fn pending(&self) -> u8 {
        (RATE - self.sensor.remaining()) as u8
    }

    /// This is the prefix submitted to the transport, not a disk receipt.
    pub fn sent(&self) -> Position {
        self.start
    }

    fn publish(&mut self, cause: u8, out: &mut [u8; MAX_PACKET]) -> usize {
        out[0] = cause;
        out[1] = self.n;
        out[2] = self.pending();
        out[3] = LIMIT;
        out[4..12].copy_from_slice(&self.start.saved.to_le_bytes());
        out[12..20].copy_from_slice(&self.start.through.to_le_bytes());
        out[20..24].copy_from_slice(&self.dropped.to_le_bytes());
        out[24] = self.start.stable;
        out[25] = self.start.seen;
        out[26] = 0;
        out[27] = 0;
        out[28..32].copy_from_slice(&self.additions.to_le_bytes());
        out[32..36].copy_from_slice(&self.early.to_le_bytes());
        let len = usize::from(self.n) * ROW;
        let end = HEADER + len;
        out[HEADER..end].copy_from_slice(&self.rows[..len]);
        let check = checksum(&out[..end]);
        out[end..end + 4].copy_from_slice(&check.to_le_bytes());
        self.n = 0;
        self.start = self.now;
        self.additions = 0;
        self.early = 0;
        self.dropped = 0;
        end + 4
    }

    /// Process one complete TFCDI001 frame. A positive length must be
    /// transported before reusing out. Invalid input makes no state change.
    pub fn push(&mut self, frame: &[u8], out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        if self.ended {
            return Err(Fault::Closed);
        }
        if frame.len() != WIDTH {
            return Err(Fault::Argument);
        }
        let mut sensor = self.sensor;
        let r = sensor.push(frame).map_err(|_| Fault::Frame)?;
        let dropped = self.dropped.checked_add(r.dropped).ok_or(Fault::Overflow)?;
        let adds = self
            .additions
            .checked_add(r.additions)
            .ok_or(Fault::Overflow)?;
        let early = self.early.checked_add(r.early).ok_or(Fault::Overflow)?;
        if r.mask != PENDING && self.now.saved == i64::MAX as u64 {
            return Err(Fault::Overflow);
        }
        self.sensor = sensor;
        self.additions = adds;
        self.early = early;
        self.dropped = dropped;
        if r.mask == PENDING {
            return Ok(0);
        }
        let n = self.n + 1;
        let mask = r.mask as u8;
        let (stable, code, cause) =
            observation(self.now.stable, self.now.seen, mask, r.first != 0, n);
        let start = usize::from(self.n) * ROW;
        let row = &mut self.rows[start..start + ROW];
        row[..8].copy_from_slice(&r.stamp.to_le_bytes());
        row[8..12].copy_from_slice(&dropped.to_le_bytes());
        row[12] = code;
        self.now = Position {
            through: r.stamp,
            saved: self.now.saved + 1,
            stable,
            seen: mask,
        };
        self.dropped = 0;
        self.n = n;
        Ok(if cause == 0 {
            0
        } else {
            self.publish(cause, out)
        })
    }

    /// Emit exactly one final record, even for an empty source. Pending
    /// samples are counted but cannot advance the restart position.
    pub fn finish(&mut self, out: &mut [u8; MAX_PACKET]) -> Result<usize, Fault> {
        if self.ended {
            return Err(Fault::Closed);
        }
        self.ended = true;
        Ok(self.publish(END, out))
    }
}

const BYTES: usize = 384;
const _: () =
    assert!(core::mem::size_of::<Encoder>() <= BYTES && core::mem::align_of::<Encoder>() <= 8);

#[no_mangle]
pub extern "C" fn tfcd_edge_abi() -> u64 {
    0x5446_4344_4500_0001
}

#[no_mangle]
pub extern "C" fn tfcd_edge_size() -> usize {
    core::mem::size_of::<Encoder>()
}

/// # Safety
/// dst points to storage of len bytes aligned to 8, not shared until return.
#[no_mangle]
pub unsafe extern "C" fn tfcd_edge_init(
    dst: *mut u8,
    len: usize,
    through: i64,
    saved: u64,
    stable: u8,
    seen: u8,
) -> i32 {
    if dst.is_null() || !dst.cast::<u64>().is_aligned() || len != BYTES {
        return -(Fault::Argument as i32);
    }
    match Encoder::new(Position {
        through,
        saved,
        stable,
        seen,
    }) {
        Ok(e) => {
            unsafe { dst.cast::<Encoder>().write(e) };
            0
        }
        Err(e) => -(e as i32),
    }
}

/// # Safety
/// state is a live object created with tfcd_edge_init. A non-null frame
/// points to len readable bytes. out has capacity initialized, writable
/// bytes. All regions must be disjoint and exclusive for this call.
#[no_mangle]
pub unsafe extern "C" fn tfcd_edge_push(
    state: *mut u8,
    frame: *const u8,
    len: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    if state.is_null()
        || !state.cast::<u64>().is_aligned()
        || out.is_null()
        || capacity != MAX_PACKET
        || !((frame.is_null() && len == 0) || (!frame.is_null() && len == WIDTH))
    {
        return -(Fault::Argument as i32);
    }
    let e = unsafe { &mut *state.cast::<Encoder>() };
    let buf = unsafe { &mut *out.cast::<[u8; MAX_PACKET]>() };
    let result = if frame.is_null() {
        e.finish(buf)
    } else {
        let input = unsafe { core::slice::from_raw_parts(frame, len) };
        e.push(input, buf)
    };
    match result {
        Ok(size) => size as i32,
        Err(x) => -(x as i32),
    }
}
