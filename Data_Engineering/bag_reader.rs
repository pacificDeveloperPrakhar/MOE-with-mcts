// Reads a ChessBench action_value .bag file and prints its records.
// Usage: bag_reader <file.bag> [how_many]

use std::env;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

// Read the u64 stored in 8 little-endian bytes at `pos`.
fn read_u64_at(file: &mut File, pos: u64) -> u64 {
    let mut buf = [0u8; 8];
    file.seek(SeekFrom::Start(pos)).unwrap();
    file.read_exact(&mut buf).unwrap();
    u64::from_le_bytes(buf)
}

// Beam varint: 7 bits per byte, top bit = "more bytes follow".
fn read_varint(bytes: &[u8], pos: &mut usize) -> usize {
    let mut value = 0usize;
    let mut shift = 0;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        value |= ((b & 0x7f) as usize) << shift;
        if b & 0x80 == 0 {
            return value;
        }
        shift += 7;
    }
}

// Beam string: varint length, then that many UTF-8 bytes.
fn read_string(bytes: &[u8], pos: &mut usize) -> String {
    let len = read_varint(bytes, pos);
    let s = String::from_utf8(bytes[*pos..*pos + len].to_vec()).unwrap();
    *pos += len;
    s
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = &args[1];
    let how_many: u64 = args.get(2).map(|n| n.parse().unwrap()).unwrap_or(10);

    let mut file = File::open(path).unwrap();
    let file_size = file.metadata().unwrap().len();

    // Index = one u64 "end offset" per record, stored after all records.
    // The last entry (last 8 bytes) is the end of the last record = where the index starts.
    let index_start = read_u64_at(&mut file, file_size - 8);
    let num_records = (file_size - index_start) / 8;
    println!("file size: {} bytes, records: {}", file_size, num_records);

    for i in 0..how_many.min(num_records) {
        let start = if i == 0 { 0 } else { read_u64_at(&mut file, index_start + (i - 1) * 8) };
        let end = read_u64_at(&mut file, index_start + i * 8);

        let mut record = vec![0u8; (end - start) as usize];
        file.seek(SeekFrom::Start(start)).unwrap();
        file.read_exact(&mut record).unwrap();

        // Record = (fen, move, win_prob)
        let mut pos = 0;
        let fen = read_string(&record, &mut pos);
        let mv = read_string(&record, &mut pos);
        let win_prob = f64::from_be_bytes(record[pos..pos + 8].try_into().unwrap());

        println!("{:>4} | {:<60} | {:<6} | {:.4}", i, fen, mv, win_prob);
    }
}