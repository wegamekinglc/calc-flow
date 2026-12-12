mod changes_profile;
mod connect;
mod decompress;
mod event;
mod inner;
mod observe;
mod wire;
mod zstd_profile;

pub(super) const RAW_LIMIT: u32 = 256 * 1024;
const DECODED_LIMIT: u64 = 64 * 1024;

pub(super) use observe::execute;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Measurement {
    Raw,
    Zstd,
    Changes,
}
