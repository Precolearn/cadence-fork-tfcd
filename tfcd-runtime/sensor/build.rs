fn main() {
    // The Linux shared object may use compiler-generated memory copies.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-cdylib=-lc");
    }
}
