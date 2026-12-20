fn main() {
    // Only the hosted shared object needs a provider for compiler-emitted byte moves.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-cdylib=-lc");
    }
}
