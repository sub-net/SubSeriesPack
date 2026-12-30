//! Pure-Rust `#![no_std]` CRC-32C (Castagnoli, reflected polynomial `0x82F63B78`).

const CRC32C_POLY: u32 = 0x82F6_3B78;

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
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
        table[i] = crc;
        i += 1;
    }
    table
};

/// Incremental CRC-32C (Castagnoli) hasher.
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

    /// Feeds a byte slice into the checksum state.
    #[inline]
    pub fn update(&mut self, data: &[u8]) {
        let mut crc = self.state;
        for &b in data {
            let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
            crc = (crc >> 8) ^ CRC32C_TABLE[idx];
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
