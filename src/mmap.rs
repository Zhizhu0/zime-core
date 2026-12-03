use std::fs::File;
use std::path::Path;

/// Stable deterministic 64-bit FNV-1a hash for on-disk mmap hash tables.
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

/// Lightweight, zero-dependency read-only memory-mapped file.
/// Uses native Win32 `CreateFileMappingW` / `MapViewOfFile` on Windows and falls back to
/// owned buffer reading on non-Windows targets.
#[derive(Debug)]
pub struct MmapFile {
    #[cfg(windows)]
    _file: File,
    #[cfg(windows)]
    mapping_handle: *mut std::ffi::c_void,
    #[cfg(windows)]
    ptr: *const u8,
    #[cfg(windows)]
    len: usize,

    #[cfg(not(windows))]
    data: Vec<u8>,
}

// Read-only immutable memory mapping is safe to share across threads.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;

    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x0004;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            hFile: *mut c_void,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;

        pub fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut c_void;

        pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub fn CloseHandle(hObject: *mut c_void) -> i32;
    }
}

impl MmapFile {
    #[cfg(windows)]
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        use std::os::windows::io::AsRawHandle;

        let file = File::open(path)
            .map_err(|e| format!("无法打开 mmap 文件 {}: {}", path.display(), e))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("无法读取文件元数据 {}: {}", path.display(), e))?;
        let len = meta.len() as usize;
        if len == 0 {
            return Err(format!("mmap 文件为空: {}", path.display()));
        }

        let handle = file.as_raw_handle();
        let mapping_handle = unsafe {
            win32::CreateFileMappingW(
                handle,
                std::ptr::null(),
                win32::PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping_handle.is_null() {
            return Err(format!(
                "CreateFileMappingW 失败 ({}): {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }

        let view = unsafe { win32::MapViewOfFile(mapping_handle, win32::FILE_MAP_READ, 0, 0, 0) };
        if view.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                win32::CloseHandle(mapping_handle);
            }
            return Err(format!("MapViewOfFile 失败 ({}): {}", path.display(), err));
        }

        Ok(Self {
            _file: file,
            mapping_handle,
            ptr: view as *const u8,
            len,
        })
    }

    #[cfg(not(windows))]
    pub fn open_readonly(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("无法读取文件 {}: {}", path.display(), e))?;
        Ok(Self { data })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        #[cfg(windows)]
        unsafe {
            std::slice::from_raw_parts(self.ptr, self.len)
        }
        #[cfg(not(windows))]
        {
            &self.data
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero-copy view of a 2-byte-aligned little-endian `u16` slice inside the mapped file.
    #[inline]
    pub fn u16_slice(&self, byte_offset: usize, count: usize) -> Result<&[u16], String> {
        if !cfg!(target_endian = "little") {
            return Err("mmap 零拷贝仅支持小端序平台".to_string());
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
                "mmap u16 越界: offset={} len={} file_size={}",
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
            return Err(format!("mmap 指针未按 2 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u16, count) })
    }

    /// Zero-copy view of a 4-byte-aligned little-endian `u32` slice inside the mapped file.
    #[inline]
    pub fn u32_slice(&self, byte_offset: usize, count: usize) -> Result<&[u32], String> {
        if !cfg!(target_endian = "little") {
            return Err("mmap 零拷贝仅支持小端序平台".to_string());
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
                "mmap 越界: offset={} len={} file_size={}",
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
            return Err(format!("mmap 指针未按 4 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const u32, count) })
    }

    /// Zero-copy view of a 4-byte-aligned little-endian `f32` slice inside the mapped file.
    #[inline]
    pub fn f32_slice(&self, byte_offset: usize, count: usize) -> Result<&[f32], String> {
        if !cfg!(target_endian = "little") {
            return Err("mmap 零拷贝仅支持小端序平台".to_string());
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
                "mmap f32 越界: offset={} len={} file_size={}",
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
            return Err(format!("mmap 指针未按 4 字节对齐: offset={}", byte_offset));
        }
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, count) })
    }
}

#[cfg(windows)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                win32::UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            }
            if !self.mapping_handle.is_null() {
                win32::CloseHandle(self.mapping_handle);
            }
        }
    }
}
