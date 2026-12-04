use std::fmt;
use std::sync::Arc;

/// Stable deterministic 64-bit FNV-1a hash for on-disk binary hash tables.
#[inline]
pub fn stable_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    // Final avalanche mix for better low-bit distribution in power-of-two tables
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h
}

/// Round `offset` up to the next multiple of `align` (must be power of two).
#[inline]
pub const fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

/// Read-only immutable byte storage abstraction.
///
/// `zime-core` performs zero filesystem or OS I/O. External runtime layers (e.g. `zime-runtime`)
/// can back this trait with OS memory-mapped files (`CreateFileMappingW` / `mmap`) or in-memory
/// buffers and pass zero-copy read-only slices into `MmapLexicon` and `TrigramLM`.
pub trait ByteStorage: Send + Sync {
    fn as_bytes(&self) -> &[u8];
}

impl ByteStorage for Vec<u8> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_slice()
    }
}

impl ByteStorage for Box<[u8]> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.as_ref()
    }
}

impl ByteStorage for &'static [u8] {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self
    }
}

/// Shared, zero-copy read-only byte buffer with aligned typed slice views.
#[derive(Clone)]
pub struct ByteBuffer {
    inner: Arc<dyn ByteStorage>,
}

impl fmt::Debug for ByteBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ByteBuffer")
            .field("len", &self.len())
            .finish()
    }
}

impl ByteBuffer {
    pub fn from_storage<S: ByteStorage + 'static>(storage: S) -> Self {
        Self {
            inner: Arc::new(storage),
        }
    }

    pub fn from_arc(inner: Arc<dyn ByteStorage>) -> Self {
        Self { inner }
    }

    pub fn from_vec(data: Vec<u8>) -> Self {
        Self::from_storage(data)
    }

    pub fn from_static(data: &'static [u8]) -> Self {
        Self::from_storage(data)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.inner.as_bytes()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero-copy view of a 2-byte-aligned little-endian `u16` slice inside the buffer.
    #[inline]
    pub fn u16_slice(&self, byte_offset: usize, count: usize) -> Result<&[u16], String> {
        if !cfg!(target_endian = "little") {
            return Err("二进制零拷贝仅支持小端序平台".to_string());
        }
        let byte_len = count
            .checked_mul(2)
            .ok_or_else(|| "u16 切片长度溢出".to_string())?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "u16 切片偏移溢出".to_string())?;
        let bytes = self.as_bytes();
        if end > bytes.len() {
            return Err(format!(
                "二进制 u16 越界: offset={} len={} buf_size={}",
                byte_offset,
                byte_len,
                bytes.len()
            ));
        }
        if count == 0 {
            return Ok(&[]);
        }
        let ptr = unsafe { bytes.as_ptr().add(byte_offset) };
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<u16>()) {
            return Err(format!("二进制指针未按 2 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u16, count) })
    }

    /// Zero-copy view of a 4-byte-aligned little-endian `u32` slice inside the buffer.
    #[inline]
    pub fn u32_slice(&self, byte_offset: usize, count: usize) -> Result<&[u32], String> {
        if !cfg!(target_endian = "little") {
            return Err("二进制零拷贝仅支持小端序平台".to_string());
        }
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "u32 切片长度溢出".to_string())?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "u32 切片偏移溢出".to_string())?;
        let bytes = self.as_bytes();
        if end > bytes.len() {
            return Err(format!(
                "二进制 u32 越界: offset={} len={} buf_size={}",
                byte_offset,
                byte_len,
                bytes.len()
            ));
        }
        if count == 0 {
            return Ok(&[]);
        }
        let ptr = unsafe { bytes.as_ptr().add(byte_offset) };
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<u32>()) {
            return Err(format!("二进制指针未按 4 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u32, count) })
    }

    /// Zero-copy view of a 4-byte-aligned little-endian `f32` slice inside the buffer.
    #[inline]
    pub fn f32_slice(&self, byte_offset: usize, count: usize) -> Result<&[f32], String> {
        if !cfg!(target_endian = "little") {
            return Err("二进制零拷贝仅支持小端序平台".to_string());
        }
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| "f32 切片长度溢出".to_string())?;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| "f32 切片偏移溢出".to_string())?;
        let bytes = self.as_bytes();
        if end > bytes.len() {
            return Err(format!(
                "二进制 f32 越界: offset={} len={} buf_size={}",
                byte_offset,
                byte_len,
                bytes.len()
            ));
        }
        if count == 0 {
            return Ok(&[]);
        }
        let ptr = unsafe { bytes.as_ptr().add(byte_offset) };
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            return Err(format!("二进制指针未按 4 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, count) })
    }
}
