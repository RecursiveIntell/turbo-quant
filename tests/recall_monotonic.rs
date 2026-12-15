//! Regression: compressed-domain recall@10 of the default TurboQuant mode must
//! rise with the bit budget. Before the residual-norm fix, PolarWithQjl scored
//! the QJL residual with a unit norm and recall plateaued near 0.73 at every
//! bit count.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use turbo_quant::eval::recall_at_k;
use turbo_quant::{TurboMode, TurboQuantizer};

const DIM: usize = 64;
const PROJECTIONS: usize = 32;
const K: usize = 10;

fn vectors(n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..DIM).map(|_| StandardNormal.sample(&mut rng)).collect())
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn top_k(scores: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    idx.truncate(K);
    idx
}

fn recall(q: &TurboQuantizer, db: &[Vec<f32>], probes: &[Vec<f32>]) -> f32 {
    let exact: Vec<Vec<usize>> = probes
        .iter()
        .map(|p| top_k(&db.iter().map(|v| dot(v, p)).collect::<Vec<_>>()))
        .collect();
    let codes: Vec<_> = db.iter().map(|v| q.encode(v).unwrap()).collect();
    let estimated: Vec<Vec<usize>> = probes
        .iter()
        .map(|p| {
            let prepared = q.prepare_query(p).unwrap();
            top_k(&q.score_batch_prepared(&prepared, &codes).unwrap())
        })
        .collect();
    recall_at_k(&exact, &estimated, K)
}

#[test]
fn default_mode_recall_rises_with_bits() {
    let db = vectors(300, 1);
    let probes = vectors(15, 2);
    let recalls: Vec<f32> = [4u8, 8, 12]
        .iter()
        .map(|&bits| {
            recall(
                &TurboQuantizer::new(DIM, bits, PROJECTIONS, 7).unwrap(),
                &db,
                &probes,
            )
        })
        .collect();
    assert!(
        recalls[0] < recalls[1] && recalls[1] <= recalls[2],
        "recall@10 must rise with bits, got {recalls:?}"
    );
    assert!(recalls[1] >= 0.9, "8-bit recall@10 too low: {recalls:?}");
    assert!(recalls[2] >= 0.95, "12-bit recall@10 too low: {recalls:?}");
}

#[test]
fn default_mode_is_close_to_polar_only_at_moderate_bits() {
    let db = vectors(300, 1);
    let probes = vectors(15, 2);
    let default = recall(
        &TurboQuantizer::new(DIM, 8, PROJECTIONS, 7).unwrap(),
        &db,
        &probes,
    );
    let polar_only = recall(
        &TurboQuantizer::new_with_mode(DIM, 8, PROJECTIONS, 7, TurboMode::PolarOnly).unwrap(),
        &db,
        &probes,
    );
    assert!(
        default >= polar_only - 0.05,
        "default={default:.3} polar_only={polar_only:.3}"
    );
}
