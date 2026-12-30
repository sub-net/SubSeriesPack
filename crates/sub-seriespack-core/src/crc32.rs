//! Pure-Rust `#![no_std]` `#![forbid(unsafe_code)]` Slicing-by-8 CRC-32C (Castagnoli,
//! reflected polynomial `0x82F63B78`).

const CRC32C_POLY: u32 = 0x82F6_3B78;

/// 8×256 slicing-by-8 lookup tables in `.rodata` (8 KiB total, zero heap/RAM).
const CRC32C_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ CRC32C_POLY;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }

    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

/// Incremental CRC-32C (Castagnoli) hasher using slicing-by-8 acceleration.
#[derive(Debug, Clone, Copy)]
pub struct Crc32cHasher {
    state: u32,
}

impl Crc32cHasher {
    /// Creates a new CRC-32C hasher initialized to `0xFFFF_FFFF`.
    #[inline]
    pub const fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    /// Feeds a byte slice into the checksum state (hardware SSE4.2 / AArch64 CRC-32C when
    /// `feature = "simd"` is enabled and supported; slicing-by-8 fallback otherwise).
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        #[cfg(feature = "simd")]
        if let Some(next) = crate::simd::crc32c_update_hw(self.state, data) {
            self.state = next;
            return;
        }
        self.update_scalar(data);
    }

    /// Pure-Rust slicing-by-8 CRC-32C update (zero `unsafe`).
    #[inline]
    pub fn update_scalar(&mut self, data: &[u8]) {
        let mut crc = self.state;
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
            let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
            crc = CRC32C_TABLES[7][(lo & 0xFF) as usize]
                ^ CRC32C_TABLES[6][((lo >> 8) & 0xFF) as usize]
                ^ CRC32C_TABLES[5][((lo >> 16) & 0xFF) as usize]
                ^ CRC32C_TABLES[4][(lo >> 24) as usize]
                ^ CRC32C_TABLES[3][(hi & 0xFF) as usize]
                ^ CRC32C_TABLES[2][((hi >> 8) & 0xFF) as usize]
                ^ CRC32C_TABLES[1][((hi >> 16) & 0xFF) as usize]
                ^ CRC32C_TABLES[0][(hi >> 24) as usize];
        }
        for &b in chunks.remainder() {
            let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32C_TABLES[0][idx];
        }
        self.state = crc;
    }

    /// Finalizes and returns the CRC-32C checksum.
    #[inline]
    pub const fn finalize(self) -> u32 {
        !self.state
    }
}

impl Default for Crc32cHasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Computes the CRC-32C (Castagnoli) checksum of `data`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    let mut h = Crc32cHasher::new();
    h.update(data);
    h.finalize()
}
