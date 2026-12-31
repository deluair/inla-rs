//! Named numeric columns from CSV or a JSON array of objects, optionally gzipped.
use flate2::read::MultiGzDecoder;
use serde_json::Value;
use std::{collections::HashSet, fs::File, io::Read, path::Path};

pub type TableResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Table {
    pub names: Vec<String>,
    columns: Vec<Vec<Option<f64>>>,
}

fn number(s: &str) -> TableResult<Option<f64>> {
    let s = s.trim();
    if ["", "NA", "NaN", "N/A", ".", "null"]
        .iter()
        .any(|x| s.eq_ignore_ascii_case(x))
    {
        return Ok(None);
    }
    let x: f64 = s.parse()?;
    if !x.is_finite() {
        return Err("infinite value".into());
    }
    Ok(Some(x))
}

impl Table {
    /// Select only requested columns, allowing unrelated text fields. Empty selects all.
    pub fn read(path: impl AsRef<Path>, select: &[&str]) -> TableResult<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let (input, format): (Box<dyn Read>, _) = if path.extension().is_some_and(|s| s == "gz") {
            (Box::new(MultiGzDecoder::new(file)), path.with_extension(""))
        } else {
            (Box::new(file), path.to_owned())
        };
        match format.extension().and_then(|s| s.to_str()) {
            Some("csv") => Self::csv(input, select),
            Some("json") => Self::json(input, select),
            _ => Err("expected .csv or .json, optionally .gz".into()),
        }
    }
    fn empty(all: Vec<String>, select: &[&str]) -> TableResult<Self> {
        let names = if select.is_empty() {
            all.clone()
        } else {
            select.iter().map(|s| s.to_string()).collect()
        };
        if names.is_empty()
            || all.iter().collect::<HashSet<_>>().len() != all.len()
            || names.iter().collect::<HashSet<_>>().len() != names.len()
            || names
                .iter()
                .any(|s| s.trim().is_empty() || !all.contains(s))
        {
            return Err("unknown, empty or duplicate column".into());
        }
        Ok(Self {
            columns: vec![Vec::new(); names.len()],
            names,
        })
    }
    pub fn csv(input: impl Read, select: &[&str]) -> TableResult<Self> {
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::Headers)
            .from_reader(input);
        let headers = reader.headers()?.clone();
        let mut table = Self::empty(headers.iter().map(String::from).collect(), select)?;
        let ids: Vec<_> = table
            .names
            .iter()
            .map(|s| headers.iter().position(|h| h == s).unwrap())
            .collect();
        for (i, row) in reader.records().enumerate() {
            let row = row?;
            for (col, &j) in table.columns.iter_mut().zip(&ids) {
                col.push(
                    number(&row[j])
                        .map_err(|e| format!("record {}, {}: {e}", i + 1, &headers[j]))?,
                );
            }
        }
        if table.is_empty() {
            return Err("no observations".into());
        }
        Ok(table)
    }
    pub fn json(input: impl Read, select: &[&str]) -> TableResult<Self> {
        let rows: Vec<serde_json::Map<String, Value>> = serde_json::from_reader(input)?;
        let keys: std::collections::BTreeSet<_> =
            rows.iter().flat_map(|m| m.keys().cloned()).collect();
        let mut table = Self::empty(keys.into_iter().collect(), select)?;
        for (i, row) in rows.iter().enumerate() {
            for (col, key) in table.columns.iter_mut().zip(&table.names) {
                col.push(match row.get(key) {
                    None | Some(Value::Null) => None,
                    Some(Value::Number(n)) => Some(n.as_f64().ok_or("invalid number")?),
                    Some(Value::String(s)) => number(s)?,
                    _ => return Err(format!("record {}, {key}: expected number", i + 1).into()),
                });
            }
        }
        Ok(table)
    }
    pub fn column(&self, name: &str) -> TableResult<&[Option<f64>]> {
        let i = self
            .names
            .iter()
            .position(|s| s == name)
            .ok_or_else(|| format!("unknown column {name}"))?;
        Ok(&self.columns[i])
    }
    pub fn len(&self) -> usize {
        self.columns[0].len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
