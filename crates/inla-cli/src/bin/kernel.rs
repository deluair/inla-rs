use inla_core::{Panel, Table};
use std::{
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let table = Table::read("data/ff49_daily_2000_2026.csv.gz", &[])?;
    let panel = Panel::lag_weighted(&table, 0.95, 25., 100.)?;
    let mut m = vec![0.; panel.size()];
    let mut v = m.clone();
    for run in 0..12 {
        let start = Instant::now();
        panel.smooth(&mut m, &mut v)?;
        black_box((&m, &v));
        let elapsed = start.elapsed().as_nanos();
        if run >= 3 {
            println!("{elapsed}");
        }
    }
    let mut file = BufWriter::new(std::fs::File::create("target/rust.bin")?);
    for data in [&m, &v] {
        for z in panel.unpack(data)? {
            file.write_all(&z.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}
