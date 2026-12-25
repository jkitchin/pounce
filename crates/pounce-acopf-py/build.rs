//! macOS refuses undefined symbols in a shared library, and only maturin
//! passes the flags that allow them. A plain `cargo build` needs them too:
//! the interpreter supplies the Python symbols at import.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-undefined");
        println!("cargo:rustc-cdylib-link-arg=dynamic_lookup");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
