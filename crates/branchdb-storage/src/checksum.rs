//! Pure-Rust CRC32C (Castagnoli) checksum implementation.
//!
//! Polynomial (bit-reversed): `0x82F63B78`.
//! Used to verify every page and meta page on disk to detect torn writes and bit rot.

const CRC32C_POLY: u32 = 0x82F6_3B78;

const fn generate_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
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
}

const TABLE: [u32; 256] = generate_table();

/// Compute the CRC32C checksum over a single byte slice.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_slices(&[data])
}

/// Compute the CRC32C checksum over multiple contiguous byte slices without copying.
#[inline]
pub fn crc32c_slices(slices: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for slice in slices {
        for &byte in *slice {
            let idx = ((crc ^ (byte as u32)) & 0xFF) as usize;
            crc = TABLE[idx] ^ (crc >> 8);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3720_standard_test_vector() {
        // RFC 3720 / iSCSI standard CRC32C check value for ASCII "123456789".
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_slices(&[b"1234", b"56789"]), 0xE306_9283);
    }

    #[test]
    fn detects_single_bit_flip() {
        let mut buf = b"BranchDB single-file CoW storage engine".to_vec();
        let original = crc32c(&buf);
        buf[10] ^= 0x01;
        assert_ne!(crc32c(&buf), original);
    }
}
