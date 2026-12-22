// SPDX-License-Identifier: GPL-3.0-only
//! An outer *field boundary* scanner for the existing decimal decoder.
//! Never interprets an axis or repairs a token. The strict decoder must
//! still accept the entire reordered object before any output is written.
#![cfg_attr(not(test), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]

const KEYS: [&[u8]; 4] = [b"\"at_ns\"", b"\"torso\"", b"\"arm\"", b"\"leg\""];

fn strip(input: &[u8]) -> &[u8] {
    let mut s = input;
    while let [b' ' | b'\t' | b'\r' | b'\n', tail @ ..] = s {
        s = tail;
    }
    s
}

/// Keep each entire key : value span, including internal whitespace.
/// The output has exactly four unchanged fields, three commas and braces.
/// Returns None on already ordered data, which was tried by the caller.
fn align<'a>(line: &[u8], buf: &'a mut [u8]) -> Option<&'a [u8]> {
    if line.len() > buf.len() {
        return None;
    }
    let mut rest = strip(line).strip_prefix(b"{")?;
    let mut fields = [None; 4];
    let mut different = false;
    for position in 0..4 {
        if position != 0 {
            rest = strip(rest).strip_prefix(b",")?;
        }
        let start = strip(rest);
        let index = KEYS.iter().position(|k| start.starts_with(k))?;
        if fields[index].is_some() {
            return None;
        }
        different |= index != position;
        let after_name = strip(&start[KEYS[index].len()..]);
        let value = strip(after_name.strip_prefix(b":")?);
        if index == 0 {
            let digits = value.iter().take_while(|d| d.is_ascii_digit()).count();
            if digits == 0 {
                return None;
            }
            rest = &value[digits..];
        } else {
            let axes = value.strip_prefix(b"[")?;
            let end = axes.iter().position(|&c| c == b']')?;
            // Do not allow a delimiter or a string from a nested structure
            // to become a member boundary. The decimal parser checks syntax.
            if !axes[..end].iter().all(|&c| {
                matches!(
                    c,
                    b'0'..=b'9' | b'-' | b'.' | b',' | b' ' | b'\t' | b'\r' | b'\n'
                )
            }) {
                return None;
            }
            rest = &axes[end + 1..];
        }
        fields[index] = Some(&start[..start.len() - rest.len()]);
    }
    if !different || !strip(strip(rest).strip_prefix(b"}")?).is_empty() {
        return None;
    }
    let mut n = 0;
    for span in fields {
        let field = span?;
        buf[n] = if n == 0 { b'{' } else { b',' };
        n += 1;
        buf[n..n + field.len()].copy_from_slice(field);
        n += field.len();
    }
    buf[n] = b'}';
    Some(&buf[..=n])
}

// The existing no_std dependency supplies the panic handler. Unit tests of
// the scanner use the ordinary test runtime. C and Python exercise the ABI.
#[cfg(not(test))]
mod abi {
    use super::align;
    use tfcd_decimal::{parse, LINE, WIDTH};

    #[inline(never)]
    fn permuted(line: &[u8], previous: i64, segment: bool) -> Option<(i64, [u8; WIDTH])> {
        let mut buf = [0u8; LINE];
        parse(align(line, &mut buf)?, previous, segment)
    }

    #[no_mangle]
    pub extern "C" fn tfcd_order_abi() -> u64 {
        0x5446_4344_4b00_0001
    }

    /// Return the bit-exact timestamp on success or -1 for general decoding.
    ///
    /// # Safety
    /// When len is in 1..=LINE a non-null input must point to len readable
    /// bytes. If size == WIDTH a non-null out must point to WIDTH writable
    /// bytes. These regions must be disjoint and exclusively held.
    #[no_mangle]
    pub unsafe extern "C" fn tfcd_order_packet(
        input: *const u8,
        len: usize,
        previous: i64,
        segment: u32,
        out: *mut u8,
        size: usize,
    ) -> i64 {
        if input.is_null()
            || out.is_null()
            || len == 0
            || len > LINE
            || size != WIDTH
            || segment > 1
            || previous < -1
        {
            return -1;
        }
        let line = unsafe { core::slice::from_raw_parts(input, len) };
        let Some((t, body)) =
            parse(line, previous, segment == 1).or_else(|| permuted(line, previous, segment == 1))
        else {
            return -1;
        };
        unsafe { core::ptr::copy_nonoverlapping(body.as_ptr(), out, WIDTH) };
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIELDS: [&str; 4] = [
        r#""at_ns"  : 123"#,
        r#""torso":[-1,1,3]"#,
        r#""arm" : [0.5,0,0]"#,
        r#""leg":[3, 4, 5]"#,
    ];

    #[test]
    fn all_layouts_and_duplicates() {
        let wanted = format!("{{{}}}", FIELDS.join(","));
        let mut accepted = 0;
        for i in 0..256 {
            let a = [i / 64, i / 16 % 4, i / 4 % 4, i % 4];
            let s = format!(" \n{{\t{}\r\n}} ", a.map(|j| FIELDS[j]).join(" ,\n"));
            let mut buf = vec![0u8; s.len()];
            let r = align(s.as_bytes(), &mut buf);
            let mask = a.iter().fold(0usize, |m, j| m | (1usize << j));
            if mask == 15 && a != [0, 1, 2, 3] {
                assert_eq!(r, Some(wanted.as_bytes()));
                accepted += 1;
            } else {
                assert!(r.is_none());
            }
        }
        assert_eq!(accepted, 23);
    }

    #[test]
    fn boundaries() {
        let data = format!("{{{}}}", [1, 2, 0, 3].map(|j| FIELDS[j]).join(","));
        let mut out = [0u8; 2048];
        assert!(align(data.as_bytes(), &mut out[..data.len() - 1]).is_none());
        assert_eq!(align(data.as_bytes(), &mut out).unwrap().len(), data.len());
        for n in 0..data.len() {
            assert!(align(&data.as_bytes()[..n], &mut out).is_none());
        }
        for bad in [
            data.clone() + "extra",
            data.replace("123", "123.0"),
            data.replace("123", ""),
            data.replace("arm", "leg"),
            data.replace("torso", "torsO"),
            data.replace("[3", "[[3"),
            data.replace("],\"", "]\""),
            data.replace('}', ",}"),
            data.replace("123", "1 23"),
            data.replace("0.5", "0.5e2"),
            data.replace(":", "\u{a0}:"),
        ] {
            assert!(align(bad.as_bytes(), &mut out).is_none(), "{bad}");
        }
    }
}
