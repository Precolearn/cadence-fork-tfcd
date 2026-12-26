"""Change only the number and lengths of existing contextual rings in disposable builds."""

import ctypes as ct

from context_lock_build import WRITES, build, replace_one
from fault_eval import demand
from impulse_limit_eval import variant

from tfcd.session import native

SPEC = ((3, 64), (2, 96), (2, 64), (3, 96), (1, 64), (1, 96), (1, 192))
LAYOUTS = {f"{mode}{n}x{size}": (mode, n, size) for mode in "AF" for n, size in SPEC}
LAYOUTS.update({"L3x64": ("L", 3, 64), "L2x96": ("L", 2, 96)})
OBSERVE = """
/// # Safety
/// Pass an initialized sealed actor. Read the live ring only.
#[no_mangle]
pub unsafe extern "C" fn tfcd_bank_level(ptr: *const core::ffi::c_void) -> u32 {
    if ptr.is_null() {return u32::MAX;}
    let a = unsafe { &*ptr.cast::<Actor>() };
    if a.staged || a.expected == 0 {return u32::MAX;}
    let r = &a.hot[a.context];
    (r.size as u32) | ((r.next as u32) << 8)
}
"""


def layout(key):
    demand(key in LAYOUTS, "configuration")
    mode, n, size = LAYOUTS[key]
    actor, control = variant("fastmid" if mode == "L" else "dual64")
    for old, new in [
        ("hot: [Hot<64>; 3]", f"hot: [Hot<{size}>; {n}]"),
        ("hot: [Hot::ZERO; 3]", f"hot: [Hot::ZERO; {n}]"),
        ("self.count < 3", f"self.count < {n}"),
        ("&mut self.count, 3", f"&mut self.count, {n}"),
        ("&mut self.context, 2", f"&mut self.context, {n - 1}"),
    ]:
        actor = replace_one(actor, old, new)
    if mode == "F":
        actor = replace_one(actor, WRITES, "")
    return actor, control


def instrument(path, key):
    actor, control = layout(key)
    module = native(build(path / key, actor + OBSERVE, control))
    module.tfcd_bank_level.argtypes = [ct.c_void_p]
    module.tfcd_bank_level.restype = ct.c_uint
    return module
