"""Streaming EDA with exact counters and explicitly bounded distribution samples."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .parquet import inspect_parquet, iter_parquet_batches, load_molecule_mapping, validate_schema
from .spectra import clean_spectrum


def _seed(seed, name):
    return seed ^ int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")


def _finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class NumericSummary:
    """Exact count/range/mean with reproducible reservoir quantiles."""

    def __init__(self, seed=42, capacity=100000):
        self.rng = random.Random(seed)
        self.capacity = capacity
        self.count = 0
        self.missing = 0
        self.total = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.sample = []

    def add(self, value):
        if not _finite(value):
            self.missing += 1
            return
        value = float(value)
        self.count += 1
        self.total += value
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        if len(self.sample) < self.capacity:
            self.sample.append(value)
        else:
            position = self.rng.randrange(self.count)
            if position < self.capacity:
                self.sample[position] = value

    def result(self):
        qs = [0, .01, .25, .5, .75, .95, .99, 1]
        values = np.quantile(self.sample, qs).tolist() if self.sample else [None] * len(qs)
        return {
            "finite_count": self.count, "missing_or_nonfinite_count": self.missing,
            "min": self.minimum if self.count else None,
            "max": self.maximum if self.count else None,
            "mean": self.total / self.count if self.count else None,
            "quantiles": {str(q): v for q, v in zip(qs, values)},
            "quantile_sample_size": len(self.sample),
            "quantiles_exact": self.count <= self.capacity,
        }


class LibraryAccumulator:
    def __init__(self, name, sample_limit, seed, scalar_capacity):
        self.name = name
        self.spectra = 0
        self.keys = set()
        self.mapping_failed_rows = 0
        self.counts = {name: Counter() for name in ("instrument_type", "adduct", "ionization_mode")}
        self.numeric = {
            name: NumericSummary(_seed(seed, f"{self.name}/{name}"), scalar_capacity)
            for name in ("num_peaks", "precursor_error_ppm", "collision_energy_list_length",
                         "collision_energy_ev", "base_peak_intensity")
        }
        self.abs_ppm_over_20 = 0
        self.abs_ppm_over_50 = 0
        self.malformed_energy_rows = 0
        self.sample_limit = sample_limit
        self.spectrum_sample = []
        self.rng = random.Random(_seed(seed, f"{name}/spectra"))

    def add_metadata(self, row, canonical_key, observed_peak_count):
        self.spectra += 1
        if canonical_key:
            self.keys.add(canonical_key)
        elif self.name != "<test>":
            self.mapping_failed_rows += 1
        for field, counts in self.counts.items():
            value = row.get(field)
            counts["<null>" if value is None else str(value)] += 1
        self.numeric["num_peaks"].add(observed_peak_count)
        self.numeric["base_peak_intensity"].add(row.get("base_peak_intensity"))
        ppm = row.get("precursor_error_ppm")
        self.numeric["precursor_error_ppm"].add(ppm)
        if _finite(ppm):
            self.abs_ppm_over_20 += abs(float(ppm)) > 20
            self.abs_ppm_over_50 += abs(float(ppm)) > 50
        energy = row.get("collision_energy_ev")
        if energy is None:
            self.numeric["collision_energy_list_length"].add(None)
        elif isinstance(energy, (list, tuple)):
            self.numeric["collision_energy_list_length"].add(len(energy))
            for value in energy:
                self.numeric["collision_energy_ev"].add(value)
        else:
            self.malformed_energy_rows += 1
            self.numeric["collision_energy_list_length"].add(None)
        if len(self.spectrum_sample) < self.sample_limit:
            return len(self.spectrum_sample)
        candidate = self.rng.randrange(self.spectra)
        return candidate if candidate < self.sample_limit else None

    def sample_result(self):
        sample_size = len(self.spectrum_sample)
        noise = NumericSummary(capacity=max(sample_size, 1))
        minimum = NumericSummary(capacity=max(sample_size, 1))
        kept = NumericSummary(capacity=max(sample_size, 1))
        fragments, losses = Counter(), Counter()
        malformed = 0
        for spectrum in self.spectrum_sample:
            try:
                intensity = np.asarray(spectrum["ms2_normalized_intensities"], dtype=float)
                good = intensity[np.isfinite(intensity) & (intensity > 0)]
                if good.size:
                    norm = good / good.max()
                    noise.add(float(np.mean(norm < 1e-4)))
                    minimum.add(float(norm.min()))
                else:
                    noise.add(None)
                    minimum.add(None)
                cleaned = clean_spectrum(spectrum["ms2_mzs"], spectrum["ms2_normalized_intensities"],
                                         spectrum["precursor_mz"])
                kept.add(len(cleaned.mzs))
                fragments.update({int(math.floor(value + .5)) for value in cleaned.mzs})
                losses.update({int(math.floor(value + .5)) for value in cleaned.neutral_losses if value >= 0})
            except (ValueError, TypeError):
                malformed += 1
        top = lambda counts: [
            {"nominal_da_bin": key, "spectra_with_bin": value,
             "fraction_of_sample": value / sample_size if sample_size else None}
            for key, value in counts.most_common(20)
        ]
        return {
            "sampled_spectra": sample_size,
            "sampling": "uniform reservoir per source library, fixed seed",
            "malformed_sampled_spectra": malformed,
            "weak_peak_fraction_below_1e-4": noise.result(),
            "minimum_positive_relative_intensity": minimum.result(),
            "cleaned_peak_count_top256_floor1e-4": kept.result(),
            "common_fragment_bins": top(fragments), "common_neutral_loss_bins": top(losses),
            "binning": "nearest nominal Da, each bin counted at most once per sampled spectrum",
        }

    def result(self):
        finite_ppm = self.numeric["precursor_error_ppm"].count
        return {
            "spectra": self.spectra, "unique_tautomer_inchikey14": len(self.keys),
            "canonical_mapping_failed_rows": self.mapping_failed_rows,
            **{field: dict(sorted(counts.items())) for field, counts in self.counts.items()},
            **{field: summary.result() for field, summary in self.numeric.items()},
            "abs_precursor_ppm_over_20": self.abs_ppm_over_20,
            "abs_precursor_ppm_over_50": self.abs_ppm_over_50,
            "abs_precursor_ppm_over_20_fraction_of_finite": self.abs_ppm_over_20 / finite_ppm if finite_ppm else None,
            "abs_precursor_ppm_over_50_fraction_of_finite": self.abs_ppm_over_50 / finite_ppm if finite_ppm else None,
            "malformed_energy_rows": self.malformed_energy_rows,
            "spectrum_sample": self.sample_result(),
        }


def _scan_dataset(path, kind, mapping, batch_size, sample_limit, seed, scalar_capacity):
    validate_schema(path, kind)
    library_accumulators = {}
    original_key_changed_smiles, comparable_smiles = set(), set()
    unique_test_molecules, unique_spectrum_ids = set(), set()
    test_counts = Counter()
    for batch in iter_parquet_batches(path, batch_size=batch_size):
        meta_names = [name for name in batch.schema.names
                      if name not in {"ms2_mzs", "ms2_normalized_intensities"}]
        rows = batch.select(meta_names).to_pylist()
        mz_column = batch.column(batch.schema.get_field_index("ms2_mzs"))
        int_column = batch.column(batch.schema.get_field_index("ms2_normalized_intensities"))
        lengths = pc.list_value_length(mz_column).to_pylist()
        for index, row in enumerate(rows):
            name = str(row.get("ingest_lib") or "<null>") if kind == "train" else "<test>"
            if name not in library_accumulators:
                library_accumulators[name] = LibraryAccumulator(name, sample_limit, seed, scalar_capacity)
            molecule = mapping.get(row.get("normalized_smiles"), {})
            key = molecule.get("tautomer_inchikey14")
            if "normalization_status" in molecule and molecule["normalization_status"] != "ok":
                key = None
            position = library_accumulators[name].add_metadata(row, key, lengths[index])
            if position is not None:
                sample = {"ms2_mzs": mz_column[index].as_py(),
                          "ms2_normalized_intensities": int_column[index].as_py(),
                          "precursor_mz": row.get("precursor_mz")}
                reservoir = library_accumulators[name].spectrum_sample
                if position == len(reservoir):
                    reservoir.append(sample)
                else:
                    reservoir[position] = sample
            original = row.get("inchikey14")
            smiles = row.get("normalized_smiles")
            if key and original and smiles:
                comparable_smiles.add(smiles)
                if key != original:
                    original_key_changed_smiles.add(smiles)
            if kind == "test":
                molecule_id = row.get("molecule_id")
                spectrum_id = row.get("spectrum_id")
                if molecule_id is not None:
                    unique_test_molecules.add(str(molecule_id))
                    test_counts[str(molecule_id)] += 1
                if spectrum_id is not None:
                    unique_spectrum_ids.add(str(spectrum_id))
    libraries = {name: value.result() for name, value in sorted(library_accumulators.items())}
    result = {
        "file": inspect_parquet(path), "schema_check": validate_schema(path, kind),
        "libraries": libraries,
        "unique_tautomer_inchikey14": len(set().union(*(x.keys for x in library_accumulators.values())))
        if library_accumulators else 0,
        "canonicalization_change": {
            "unit": "unique normalized_smiles with valid canonical key and nonnull original inchikey14",
            "comparable_unique_smiles": len(comparable_smiles),
            "changed_unique_smiles": len(original_key_changed_smiles),
            "changed_fraction": len(original_key_changed_smiles) / len(comparable_smiles) if comparable_smiles else None,
            "note": "A SMILES counts changed if any observed original key differs; no prompt percentage assumed.",
        },
    }
    if kind == "test":
        result["unique_molecule_ids"] = len(unique_test_molecules)
        result["unique_spectrum_ids"] = len(unique_spectrum_ids)
        result["spectra_per_molecule"] = {
            "min": min(test_counts.values()) if test_counts else None,
            "max": max(test_counts.values()) if test_counts else None,
            "median": float(np.median(list(test_counts.values()))) if test_counts else None,
        }
    return result


def _write_csv(path, fields, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_eda(train_path, test_path, molecule_map_path, report_dir, batch_size=65536,
            sample_spectra_per_library=2000, seed=42, scalar_reservoir_size=100000) -> dict:
    """Audit actual files and save safe aggregates, never fabricate absent inputs.

    Counts and canonical unique counts cover the whole files. Quantiles use a
    fixed-size scalar reservoir once its capacity is exceeded. Peak-content
    diagnostics use a separately documented spectrum reservoir per library.
    """
    if sample_spectra_per_library < 1 or scalar_reservoir_size < 1:
        raise ValueError("Sampling limits must be positive")
    train_path, test_path, molecule_map_path = map(Path, (train_path, test_path, molecule_map_path))
    for path in (train_path, test_path, molecule_map_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    mapping = load_molecule_mapping(molecule_map_path)
    results = {
        "status": "measured_from_supplied_files", "seed": seed, "batch_size": batch_size,
        "method": {
            "exact": "schema, rows, source/category counts, canonical unique keys, ppm threshold counts, range and means",
            "quantiles": f"uniform scalar reservoir, at most {scalar_reservoir_size} values per field per library; exact below limit",
            "peak_diagnostics": f"uniform reservoir up to {sample_spectra_per_library} spectra per library",
            "memory": "bounded Parquet batches; stores molecule keys and bounded reservoirs; never explodes all peak arrays",
        },
        "molecule_mapping": {
            "path": str(molecule_map_path.resolve()), "unique_input_smiles": len(mapping),
            "normalization_status_counts": dict(Counter(str(x.get("normalization_status", "unreported")) for x in mapping.values())),
        },
        "train": _scan_dataset(train_path, "train", mapping, batch_size,
                               sample_spectra_per_library, seed, scalar_reservoir_size),
        "test": _scan_dataset(test_path, "test", {}, batch_size,
                              sample_spectra_per_library, seed, scalar_reservoir_size),
    }
    report = Path(report_dir)
    report.mkdir(parents=True, exist_ok=True)
    (report / "stage1_eda_stats.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    library_rows, category_rows, fragment_rows = [], [], []
    for dataset in ("train", "test"):
        for name, lib in results[dataset]["libraries"].items():
            library_rows.append({
                "dataset": dataset, "ingest_lib": name, "spectra": lib["spectra"],
                "unique_tautomer_inchikey14": lib["unique_tautomer_inchikey14"],
                "canonical_mapping_failed_rows": lib["canonical_mapping_failed_rows"],
                "median_num_peaks": lib["num_peaks"]["quantiles"]["0.5"],
                "p95_num_peaks": lib["num_peaks"]["quantiles"]["0.95"],
                "num_peaks_quantiles_exact": lib["num_peaks"]["quantiles_exact"],
                "abs_ppm_over20_fraction_of_finite": lib["abs_precursor_ppm_over_20_fraction_of_finite"],
                "abs_ppm_over50_fraction_of_finite": lib["abs_precursor_ppm_over_50_fraction_of_finite"],
                "sampled_spectra": lib["spectrum_sample"]["sampled_spectra"],
                "sample_mean_weak_peak_fraction": lib["spectrum_sample"]["weak_peak_fraction_below_1e-4"]["mean"],
            })
            for field in ("instrument_type", "adduct", "ionization_mode"):
                for value, count in lib[field].items():
                    category_rows.append({"dataset": dataset, "ingest_lib": name, "field": field,
                                          "value": value, "count": count, "fraction": count / lib["spectra"]})
            for field in ("common_fragment_bins", "common_neutral_loss_bins"):
                for value in lib["spectrum_sample"][field]:
                    fragment_rows.append({"dataset": dataset, "ingest_lib": name, "feature": field, **value})
    _write_csv(report / "stage1_library_summary.csv", list(library_rows[0]) if library_rows else
               ["dataset", "ingest_lib", "spectra"], library_rows)
    _write_csv(report / "stage1_category_distributions.csv",
               ["dataset", "ingest_lib", "field", "value", "count", "fraction"], category_rows)
    _write_csv(report / "stage1_sampled_fragments_losses.csv",
               ["dataset", "ingest_lib", "feature", "nominal_da_bin", "spectra_with_bin", "fraction_of_sample"], fragment_rows)
    _write_markdown(results, report / "stage1_eda_report.md")
    return results


def _format(value, digits=4):
    return "NA" if value is None else f"{value:.{digits}g}"


def _write_markdown(stats, path):
    train, test = stats["train"], stats["test"]
    change = train["canonicalization_change"]
    lines = [
        "# Stage 1 数据实测报告", "",
        "本报告由传入的实际 Parquet 文件生成。不是从比赛介绍或提示词复制的统计。",
        "公开 test 是流程样例，Kaggle 隐藏评测时会替换；这里的测试统计不代表隐藏测试。", "",
        "## 文件与 schema", "",
        f"- Train: {train['file']['rows']:,} 行，{len(train['file']['columns'])} 列，{train['file']['size_bytes']:,} 字节。",
        f"- Test: {test['file']['rows']:,} 行，{len(test['file']['columns'])} 列，{test['unique_molecule_ids']:,} 分子。",
        "- Schema 与文件绝对路径见 `stage1_eda_stats.json`；训练 ID 列不作预设。", "",
        "## 规范化与质量", "",
        f"- 有效 canonical 分子数：{train['unique_tautomer_inchikey14']:,}。",
        f"- 与原始键可比较的唯一 SMILES：{change['comparable_unique_smiles']:,}；变化 {change['changed_unique_smiles']:,}，比例 {_format(change['changed_fraction'])}。",
        "- 变化比例为本次测量结果，不预先采纳提示词中的 1.82%。规范化失败数量独立记录，不计入有效结构。",
        "- ppm 超阈值的分母仅为有限且非空的 ppm 值；缺失不视为已观测的质量错误。", "",
        "## 来源库对比", "",
        "| 来源 | 谱图 | canonical 结构 | 峰数中位数 | 峰数 P95 | abs ppm>20 比例 | abs ppm>50 比例 | 峰诊断样本数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, lib in train["libraries"].items():
        lines.append(f"| {name} | {lib['spectra']} | {lib['unique_tautomer_inchikey14']} | "
                     f"{_format(lib['num_peaks']['quantiles']['0.5'])} | {_format(lib['num_peaks']['quantiles']['0.95'])} | "
                     f"{_format(lib['abs_precursor_ppm_over_20_fraction_of_finite'])} | {_format(lib['abs_precursor_ppm_over_50_fraction_of_finite'])} | "
                     f"{lib['spectrum_sample']['sampled_spectra']} |")
    lines += ["", "## 域对齐与谱峰特征", "",
              "`enveda-np-examples` 与 `enveda-180` 应分别对比其他来源，不能把仪器匹配等同于化学空间匹配。",
              "仪器、加合物和正负模式的完整计数/比例见 `stage1_category_distributions.csv`。",
              "碰撞能量保持列表：JSON 分别统计列表长度、展开的有限能量值和缺失情况，不将列表误读成标量。",
              "每个来源的弱峰比例、最小正强度、清洗后峰数和常见碎片/中性丢失来自固定种子均匀抽样，详见 JSON 与 `stage1_sampled_fragments_losses.csv`。",
              "名义质量 bin 每张谱图最多记一次，表示出现频率，不是精确化学碎片注释。", "",
              "## 计算与复现范围", ""]
    lines += [f"- {key}: {value}" for key, value in stats["method"].items()]
    lines += [f"- 随机种子：{stats['seed']}；batch_size：{stats['batch_size']}。",
              "- 此报告包含 EDA；清洗索引及五折无泄漏断言由对应流水线另行产生。", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
