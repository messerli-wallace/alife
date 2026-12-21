use super::{Lay, F};

impl Lay {
    pub(super) fn pack_weights(&self, src: &[u8], dst: &mut [u8]) {
        self.reorder_weights::<true>(src, dst);
    }

    pub(super) fn unpack_weights(&self, src: &[u8], dst: &mut [u8]) {
        self.reorder_weights::<false>(src, dst);
    }

    fn reorder_weights<const PACK: bool>(&self, src: &[u8], dst: &mut [u8]) {
        dst.copy_from_slice(src);
        let h = self.h;
        let layer2 = self.off_trait + 4;
        let layer3 = layer2 + h * (h + 1);
        for (base, rows, width) in [
            (self.off_chem - 36 * (h / 2 + 1), 36, h / 2),
            (layer2, h, h),
            (layer3, h, h),
            (self.off_t2 + 3, F, h / 2),
        ] {
            let mut copy = |logical: usize, tiled: usize, bytes: usize| {
                let (from, to) = if PACK {
                    (logical, tiled)
                } else {
                    (tiled, logical)
                };
                dst[to * 4..to * 4 + bytes].copy_from_slice(&src[from * 4..from * 4 + bytes]);
            };
            for row in 0..rows {
                let start = base + row * (width + 1);
                for col in (0..width).step_by(4) {
                    copy(start + col, base + col * rows + row * 4, 16);
                }
                copy(start + width, base + rows * width + row, 4);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_tiles_preserve_genomes_and_chemistry() {
        let lay = Lay::new(32);
        let words: Vec<u32> = (0..lay.gw as u32).collect();
        let mut packed = vec![0u32; lay.gw];
        let mut restored = vec![0u32; lay.gw];
        lay.pack_weights(
            bytemuck::cast_slice(&words),
            bytemuck::cast_slice_mut(&mut packed),
        );
        assert_eq!(
            &packed[2112..2120],
            &[2112, 2113, 2114, 2115, 2129, 2130, 2131, 2132]
        );
        assert_eq!(&packed[2688..2690], &[2128, 2145]);
        for range in [
            0..2112,
            lay.off_chem..lay.off_trait + 4,
            lay.off_t2..lay.off_t2 + 3,
            lay.off_sense..lay.gw,
        ] {
            assert_eq!(packed[range.clone()], words[range]);
        }
        lay.unpack_weights(
            bytemuck::cast_slice(&packed),
            bytemuck::cast_slice_mut(&mut restored),
        );
        assert_eq!(restored, words);
    }
}
