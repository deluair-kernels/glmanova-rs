use glmanova_core::grouped_interaction;
use std::{hint::black_box, time::Instant};

pub fn run(args: &[String]) {
    let batches: usize = args[1].parse().unwrap();
    let reps: usize = args[2].parse().unwrap();
    let text = std::fs::read_to_string(&args[0]).unwrap();
    let mut y = Vec::new();
    let mut offsets = Vec::new();
    for line in text.lines().skip(1) {
        let (key, value) = line.rsplit_once(',').unwrap();
        let (a, b) = key.split_once(',').unwrap();
        let cell = 2 * a.parse::<usize>().unwrap() + b.parse::<usize>().unwrap();
        if cell == offsets.len() {
            offsets.push(y.len());
        }
        assert_eq!(cell + 1, offsets.len());
        y.push(value.parse::<f64>().unwrap());
    }
    assert!(offsets.len().is_multiple_of(2));
    offsets.push(y.len());
    let pairs: Vec<_> = offsets
        .windows(3)
        .step_by(2)
        .map(|w| [&y[w[0]..w[1]], &y[w[1]..w[2]]])
        .collect();
    let fit = || grouped_interaction(black_box(&pairs)).unwrap();
    let r = fit();
    println!("{} {} {} {}", r.f, r.mse, r.df, r.error_df);
    for _ in 0..batches {
        let start = Instant::now();
        for _ in 0..reps {
            black_box(fit());
        }
        println!("{}", start.elapsed().as_secs_f64() * 1000. / reps as f64);
    }
}
