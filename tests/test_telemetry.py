"""Prometheus parsing and delta-encoded telemetry files."""
import gzip
import json

from lenlat.telemetry import metric_value, parse_prometheus, read_telemetry

SAMPLE = """# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 3.0
vllm:num_requests_waiting{engine="0",model_name="m"} 12.0
vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.25
vllm:request_queue_time_seconds_sum{engine="0",model_name="m"} 4.5
vllm:request_queue_time_seconds_count{engine="0",model_name="m"} 9.0
vllm:request_queue_time_seconds_bucket{engine="0",le="0.3",model_name="m"} 2.0
vllm:request_queue_time_seconds_created{engine="0",model_name="m"} 1.7e+09
python_gc_objects_collected_total{generation="0"} 100.0
process_resident_memory_bytes 1.0e+09
"""


def test_parse_keeps_only_vllm_samples_and_drops_created():
    """The Prometheus parser must keep only vllm: samples without _created, match metric
    names exactly, and return None for a metric that is absent."""
    m = parse_prometheus(SAMPLE)
    assert all(k.startswith("vllm:") for k in m)
    assert not any(k.split("{")[0].endswith("_created") for k in m)
    assert metric_value(m, "vllm:num_requests_running") == 3.0
    assert metric_value(m, "vllm:num_requests_waiting") == 12.0
    assert metric_value(m, "vllm:kv_cache_usage_perc") == 0.25
    assert metric_value(m, "vllm:request_queue_time_seconds_sum") == 4.5
    # exact-name matching: `_sum` must not swallow `_count` or buckets
    assert metric_value(m, "vllm:request_queue_time_seconds_count") == 9.0
    assert metric_value(m, "vllm:does_not_exist") is None      # unavailable => None, never invented


def test_metric_value_sums_over_label_sets():
    """metric_value must sum a metric over its label sets without adding a metric whose
    name merely starts the same."""
    m = parse_prometheus('vllm:x{engine="0"} 2\nvllm:x{engine="1"} 5\nvllm:xy{engine="0"} 100\n')
    assert metric_value(m, "vllm:x") == 7.0


def test_read_telemetry_forward_fills_delta_encoded_records(tmp_path):
    """read_telemetry must forward-fill delta-encoded samples, keep the header, scrape
    errors and GPU fields, and ignore a truncated last line."""
    p = tmp_path / "t.jsonl"
    recs = [
        {"type": "header", "mono": 1.0, "wall": 10.0, "gpu_unavailable": ["fan_pct: NVMLError"]},
        {"type": "sample", "mono": 1.0, "wall": 10.0, "scrape_s": 0.01,
         "m": {"vllm:a{e=\"0\"}": 1.0, "vllm:b{e=\"0\"}": 5.0}, "gpu": {"temp_c": 50}},
        {"type": "sample", "mono": 1.5, "wall": 10.5, "scrape_s": 0.01, "m": {"vllm:a{e=\"0\"}": 2.0}},
        {"type": "sample", "mono": 2.0, "wall": 11.0, "scrape_error": "URLError: down"},
        {"type": "sample", "mono": 2.5, "wall": 11.5, "scrape_s": 0.01, "m": {}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in recs) + '\n{"type": "sample", "mono": 3.0, "wal')
    header, samples = read_telemetry(p)
    assert header["gpu_unavailable"] == ["fan_pct: NVMLError"]
    assert len(samples) == 4                                    # truncated last line ignored
    assert [metric_value(s["metrics"], "vllm:a") for s in samples] == [1.0, 2.0, 2.0, 2.0]
    assert [metric_value(s["metrics"], "vllm:b") for s in samples] == [5.0, 5.0, 5.0, 5.0]
    assert samples[2]["scrape_error"] == "URLError: down" and samples[0]["gpu"] == {"temp_c": 50}


def test_read_telemetry_gz_twin_parses_identically(tmp_path):
    """After scripts/compress_raw_logs.py replaces x.jsonl by x.jsonl.gz, callers that still
    pass the plain path (or the .gz path) get exactly the same parse."""
    recs = [{"type": "header", "mono": 1.0, "wall": 10.0},
            {"type": "sample", "mono": 1.0, "wall": 10.0, "scrape_s": 0.01, "m": {"vllm:a": 1.0}},
            {"type": "sample", "mono": 1.5, "wall": 10.5, "scrape_s": 0.01, "m": {"vllm:a": 3.0}}]
    raw = ("\n".join(json.dumps(r) for r in recs) + "\n").encode("utf-8")
    plain = tmp_path / "telemetry.jsonl"
    plain.write_bytes(raw)
    expected = read_telemetry(plain)

    (tmp_path / "telemetry.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    plain.unlink()
    assert read_telemetry(plain) == expected                       # plain path, only .gz on disk
    assert read_telemetry(tmp_path / "telemetry.jsonl.gz") == expected
    assert [metric_value(s["metrics"], "vllm:a") for s in expected[1]] == [1.0, 3.0]


def test_compress_raw_logs_script_round_trips_and_records_hashes(tmp_path):
    """scripts/compress_raw_logs.py on a scratch tree: plain file replaced by a verified,
    reproducible .gz, hashes recorded, and the reader still finds it under the plain name."""
    import hashlib
    import subprocess
    import sys
    from pathlib import Path

    root = tmp_path / "runs"
    run = root / "main" / "r1"
    run.mkdir(parents=True)
    raw = ('{"type": "header", "mono": 1.0, "wall": 1.0}\n'
           '{"type": "sample", "mono": 1.0, "wall": 1.0, "m": {"vllm:a": 2.0}}\n').encode()
    (run / "telemetry.jsonl").write_bytes(raw)
    (run / "requests.jsonl").write_text("{}\n")                    # must be left alone
    expected = read_telemetry(run / "telemetry.jsonl")
    script = Path(__file__).resolve().parents[1] / "scripts" / "compress_raw_logs.py"
    subprocess.run([sys.executable, str(script), "--root", str(root)], check=True, capture_output=True)

    assert not (run / "telemetry.jsonl").exists() and (run / "requests.jsonl").exists()
    gz = run / "telemetry.jsonl.gz"
    assert gzip.decompress(gz.read_bytes()) == raw
    rec = json.loads((root / "COMPRESSION.json").read_text())["files"]["main/r1/telemetry.jsonl.gz"]
    assert rec["original_sha256"] == hashlib.sha256(raw).hexdigest()
    assert rec["gz_sha256"] == hashlib.sha256(gz.read_bytes()).hexdigest()
    assert read_telemetry(run / "telemetry.jsonl") == expected
