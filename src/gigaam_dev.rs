//! Однократная сборка GigaAM-Dev при установке. В распознавании остаётся
//! обычный mmap GAMC. Смещения raw_data и GAMC относятся только к указанным
//! ревизиям, поэтому до первой записи проверяем все три SHA-256.
use crate::models::ModelFile;
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

pub const ID: &str = "gigaam-dev-rnnt-c";
pub const DECODER: ModelFile = ModelFile {
    name: "decoder.onnx",
    url: "https://huggingface.co/Valeriy-P/gigaam-dev-onnx/resolve/a7f0ae4fc7f2d062db156ab7d4e5ba96663f8dfe/decoder.onnx",
    size: 4_604_445,
};
pub const JOINT: ModelFile = ModelFile {
    name: "joint.onnx",
    url: "https://huggingface.co/Valeriy-P/gigaam-dev-onnx/resolve/a7f0ae4fc7f2d062db156ab7d4e5ba96663f8dfe/joint.onnx",
    size: 2_714_634,
};

fn checked(mut input: impl Read, digest: &str, name: &str) -> Result<()> {
    let mut hash = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    ensure!(
        hash.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            == digest,
        "Неверная контрольная сумма {name}"
    );
    Ok(())
}

fn float(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

// ONNX MatMul [in, out] -> GAMC [out, in], симметричный int8 по строкам.
fn quantize(data: &[u8], inputs: usize, outputs: usize) -> Vec<u8> {
    let mut weights = Vec::with_capacity((inputs + 8) * outputs);
    let mut scales = Vec::new();
    for row in 0..outputs {
        let values = (0..inputs).map(|col| float(data, 4 * (col * outputs + row)));
        let peak = values.clone().fold(0f32, |m, x| m.max(x.abs()));
        let scale = if peak == 0. { 1. } else { peak / 127. };
        scales.extend_from_slice(&scale.to_le_bytes());
        weights.extend(values.map(|x| (x / scale).round() as i8 as u8));
    }
    weights.extend(scales);
    weights.resize((inputs + 8) * outputs, 0); // zero points
    weights
}

pub fn convert(out: &mut File, dir: &Path) -> Result<()> {
    let dec = std::fs::read(dir.join(DECODER.name))?;
    let joint = std::fs::read(dir.join(JOINT.name))?;
    checked(
        &dec[..],
        "5e3b500594b98b787a0dcb3c81863ab41567cc3ea6c27ccc619f7063cd02af36",
        DECODER.name,
    )?;
    checked(
        &joint[..],
        "cfb85e0b0813825d0e6b29faa63fece0239e99c90fac5cb87f21cf0344c24445",
        JOINT.name,
    )?;
    out.rewind()?;
    checked(
        &mut *out,
        "068f0c7eff106381303bb8f0dd61c9f8647ac387c59dec99a97a2de86f06a5f5",
        "GigaAM v4 GAMC",
    )?;
    out.seek(SeekFrom::Start(245_378_240))?;
    out.write_all(&dec[1530..1530 + 1025 * 320 * 4])?;
    // PyTorch IFCO -> ONNX IOFC, по 320 строк на гейт.
    const GATE: usize = 320 * 320 * 4;
    for start in [1_313_565, 2_952_000] {
        for gate in [0, 3, 1, 2] {
            let pos = start + gate * GATE;
            out.write_all(&dec[pos..pos + GATE])?;
        }
    }
    // val_53 уже в порядке ONNX: складываем входной и рекуррентный bias.
    for pos in (4_590_492..4_590_492 + 5120).step_by(4) {
        out.write_all(&(float(&dec, pos) + float(&dec, pos + 5120)).to_le_bytes())?;
    }
    for (offset, bias, inputs, outputs) in [
        (7481, 2049, 768, 320),
        (990_544, 748, 320, 320),
        (1_400_167, 3358, 320, 1025),
    ] {
        out.write_all(&quantize(&joint[offset..], inputs, outputs))?;
        let pos = out.stream_position()?;
        out.seek(SeekFrom::Start(pos.next_multiple_of(64)))?;
        out.write_all(&joint[bias..bias + 4 * outputs])?;
    }
    ensure!(
        out.stream_position()? == 250_668_356,
        "Неверный размер голов GAMC"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_wrong_weights_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        for file in [DECODER, JOINT] {
            std::fs::write(dir.path().join(file.name), b"invalid").unwrap();
        }
        let mut out = tempfile::tempfile().unwrap();
        out.write_all(b"GAMC").unwrap();
        assert!(convert(&mut out, dir.path()).is_err());
        assert_eq!(out.metadata().unwrap().len(), 4);
    }

    #[test]
    fn joint_layout() {
        let bytes: Vec<_> = [1f32, 0., -2., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let q = quantize(&bytes, 2, 2);
        assert_eq!(&q[..4], &[64, 129, 0, 0]);
        assert_eq!(float(&q, 4), 2. / 127.);
        assert_eq!(&q[12..], &[0; 8]);
    }
    #[test]
    #[ignore = "скачивает и устанавливает GigaAM-Dev"]
    fn install_dev() {
        let spec = crate::models::find(ID).unwrap();
        crate::models::download(spec, Default::default()).unwrap();
        crate::gigaam_native::Native::load(&spec.dir().join(crate::gigaam_native::WEIGHTS_FILE))
            .unwrap();
    }
}
