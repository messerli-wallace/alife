pub(super) const D: usize = 64;
pub(super) const T: f32 = 1.0;
type Feature = [f32; D];
type Centroid = (Feature, f32);

pub(super) fn dist(a: &Feature, b: &Feature) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

pub(super) fn leaders(fs: &[Feature]) -> (Vec<Centroid>, Vec<usize>) {
    let mut cen: Vec<([f32; D], f32)> = Vec::new();
    let mut of = vec![0usize; fs.len()];
    const BLOCK: usize = 64;
    const REJECT_DISTANCE_SQUARED: f32 = 0.25 * T * T * (1.0 + D as f32 * f32::EPSILON);
    let mut columns: Vec<[[f32; BLOCK]; D]> = Vec::new();
    for (i, f) in fs.iter().enumerate() {
        let mut axes = std::array::from_fn::<_, D, _>(|j| j);
        axes.select_nth_unstable_by(4, |&a, &b| f[b].abs().total_cmp(&f[a].abs()));
        let mut best = 0.5 * T;
        let mut nearest = None;
        for (block, coords) in columns.iter().enumerate() {
            let mut lower = [0.0f32; BLOCK];
            for &axis in &axes[..4] {
                for lane in 0..BLOCK {
                    let delta = f[axis] - coords[axis][lane];
                    lower[lane] += delta * delta;
                }
            }
            for (lane, bound) in lower.iter().enumerate() {
                if *bound > REJECT_DISTANCE_SQUARED {
                    continue;
                }
                let k = block * BLOCK + lane;
                if k >= cen.len() {
                    break;
                }
                let d = dist(f, &cen[k].0);
                if d < best {
                    best = d;
                    nearest = Some(k);
                }
            }
        }
        let k = if let Some(k) = nearest {
            let c = &mut cen[k];
            c.1 += 1.0;
            for d in 0..D {
                c.0[d] += (f[d] - c.0[d]) / c.1;
            }
            k
        } else {
            let k = cen.len();
            if k % BLOCK == 0 {
                columns.push([[0.0; BLOCK]; D]);
            }
            cen.push((*f, 1.0));
            k
        };
        of[i] = k;
        for d in 0..D {
            columns[k / BLOCK][d][k % BLOCK] = cen[k].0[d];
        }
    }

    (cen, of)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_distances_preserve_leader_order_and_updates() {
        let mut points = vec![[0.0; D]; 4];
        points[1][0] = 0.5;
        points[2][0] = 0.25;
        points[3][0] = 0.625;
        let mut seed = 17u32;
        for _ in 0..200 {
            let point: Feature = std::array::from_fn(|_| {
                seed = super::super::pcg(seed);
                seed as f32 / u32::MAX as f32 - 0.5
            });
            points.push(point);
            points.push(point.map(|x| x + 0.05));
        }
        let mut expected: Vec<Centroid> = Vec::new();
        let mut labels = Vec::new();
        for point in &points {
            let nearest = expected
                .iter()
                .enumerate()
                .map(|(i, (center, _))| (i, dist(point, center)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, _)) = nearest.filter(|(_, d)| *d < 0.5 * T) {
                let (center, count) = &mut expected[i];
                *count += 1.0;
                for (x, y) in center.iter_mut().zip(point) {
                    *x += (y - *x) / *count;
                }
                labels.push(i);
            } else {
                labels.push(expected.len());
                expected.push((*point, 1.0));
            }
        }
        assert_eq!(leaders(&points), (expected, labels));
    }
}
