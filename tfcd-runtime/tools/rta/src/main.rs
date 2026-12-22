// SPDX-License-Identifier: GPL-3.0-only
//! One aggregate higher priority IRQ stream, a 1 ms controller, no assumed ceiling lock.
use dy_wcet::{Response, Task, TaskSet};

fn analyze([core, jitter, irq, bus, arrival, irq_jitter]: [u64; 6]) -> Result<(u64, u64), String> {
    if [core, jitter, irq, bus, arrival].contains(&0) {
        return Err("missing nonzero bound".to_owned());
    }
    // Bus contention may recur. Charge the *sum per job* on every call.
    let cost = core.checked_add(bus).ok_or("CPU and bus overflow")?;
    let mut set = TaskSet::new();
    set.push(Task::new(irq, arrival).jitter(irq_jitter).named("IRQ"))
        .map_err(|e| format!("IRQ {e:?}"))?;
    set.push(Task::new(cost, 1000).jitter(jitter).named("TFCD"))
        .map_err(|e| format!("TFCD {e:?}"))?;
    let result = |index| match set.response_of(index) {
        Response::Bounded(r) => Ok(r),
        Response::Refused(why) => Err(format!("task {index} {why:?}")),
    };
    Ok((result(0)?, result(1)?))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .map(|s| s.parse::<u64>().map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let (irq, cpu) = analyze(
        args.try_into()
            .map_err(|_| "expected C J IRQ BUS PERIOD_IRQ J_IRQ in us")?,
    )?;
    println!("{irq} {cpu}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::analyze;
    #[test]
    fn recurrence_and_ceiling() {
        assert_eq!(analyze([70, 25, 10, 10, 50, 0]), Ok((10, 125)));
        assert_eq!(analyze([70, 25, 10, 10, 50, 1]), Ok((11, 135)));
        assert_eq!(analyze([989, 1, 5, 5, 2000, 0]), Ok((5, 1000)));
    }
    #[test]
    fn refuse_and_overflow() {
        assert!(analyze([990, 1, 5, 5, 2000, 0]).is_err());
        assert!(analyze([10, 10, 10, 5, 10, 0]).is_err());
        assert!(analyze([u64::MAX, 1, 2, 1, 10, 0]).is_err());
        assert!(analyze([0, 1, 2, 1, 10, 0]).is_err());
    }
}
