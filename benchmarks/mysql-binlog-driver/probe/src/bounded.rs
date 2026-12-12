mod connect;
mod event;
mod observe;
mod wire;

pub(super) const RAW_LIMIT: u32 = 256 * 1024;
const DECODED_LIMIT: u64 = 64 * 1024;

pub(super) use observe::execute;
