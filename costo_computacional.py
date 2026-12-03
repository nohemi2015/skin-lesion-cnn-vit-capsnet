"""
costo_computacional.py

Computational cost of the pipelines (reviewer request): number of parameters,
trainable parameters, GFLOPs per image, CPU inference time and memory.

Inference cost does not depend on the trained weights, so the models are
built with the same builders used in the experiments (modelos_v3.py); no
trained model files are needed. Frozen and fine-tuned ViT have the same
inference cost; they differ only in the number of trainable parameters.

Put this file in the same folder as modelos_v3.py and run:
    python costo_computacional.py
It runs each model in its own process (so memory is measured separately) and
writes costo_computacional.csv and costo_computacional.txt.
Close other heavy programs while it runs. Takes about 5-10 minutes.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

MODELS = ["efficientnetb1_ft", "vit32_frozen_ckpt", "vit32_ft_ckpt", "capsnet_r3_revised"]
N_SINGLE = 50      # timed runs with batch size 1
N_BATCH = 10       # timed runs with batch size 16


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def flops_per_image(model, framework):
    """FLOPs of one forward pass (batch 1) with the TensorFlow profiler."""
    import tensorflow as tf
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    try:
        spec = tf.TensorSpec([1, 224, 224, 3], tf.float32)
        fn = tf.function(lambda x: model(x, training=False)).get_concrete_function(spec)
        frozen = convert_variables_to_constants_v2(fn)
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts["output"] = "none"
        prof = tf.compat.v1.profiler.profile(graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(), cmd="op", options=opts)
        return prof.total_float_ops / 1e9          # GFLOPs (multiply and add counted separately)
    except Exception as e:                          # profiler not supported for this graph
        print("  FLOPs not available:", type(e).__name__, e)
        return float("nan")


def child(name):
    import numpy as np
    import tensorflow as tf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import modelos_v3 as M

    mem0 = rss_mb()
    kw = {"input_norm": "imagenet", "lr": 1e-4} if name == "capsnet_r3_revised" else {}
    model, framework = M.build_pipeline(name, **kw)
    mem_model = rss_mb()
    total = int(sum(np.prod(w.shape) for w in model.weights))
    trainable = M.count_trainable(model)

    infer = tf.function(lambda x: model(x, training=False))
    rng = np.random.default_rng(0)
    x1 = tf.constant(rng.random((1, 224, 224, 3), dtype=np.float32))
    x16 = tf.constant(rng.random((16, 224, 224, 3), dtype=np.float32))
    for _ in range(5):                               # warm-up (graph tracing)
        infer(x1); infer(x16)
    t1 = []
    for _ in range(N_SINGLE):
        t = time.perf_counter(); infer(x1).numpy(); t1.append((time.perf_counter() - t) * 1000)
    t16 = []
    for _ in range(N_BATCH):
        t = time.perf_counter(); infer(x16).numpy(); t16.append((time.perf_counter() - t) * 1000 / 16)
    mem_peak = rss_mb()
    try:
        import psutil
        peak = getattr(psutil.Process(os.getpid()).memory_info(), "peak_wset", None)
        if peak:
            mem_peak = max(mem_peak, peak / 2**20)
    except ImportError:
        pass
    # FLOPs are counted after the memory measurement: the profiler copies the
    # whole graph with its weights and would inflate the peak memory.
    gflops = flops_per_image(model, framework)
    res = {"pipeline": name, "params_total_M": total / 1e6, "params_trainable_M": trainable / 1e6,
           "weights_MB_float32": total * 4 / 2**20, "GFLOPs_per_image": gflops,
           "ms_per_image_batch1_median": statistics.median(t1),
           "ms_per_image_batch1_p90": sorted(t1)[int(0.9 * len(t1)) - 1],
           "ms_per_image_batch16_median": statistics.median(t16),
           "RAM_process_after_build_MB": mem_model, "RAM_process_peak_MB": mem_peak,
           "RAM_increase_MB": mem_peak - mem0, "RAM_model_build_MB": mem_model - mem0}
    print("RESULT " + json.dumps(res))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2]); return
    import tensorflow as tf
    rows = []
    for name in MODELS:
        print(f"\n=== {name} ===", flush=True)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", name],
                           capture_output=True, text=True)
        out = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not out:
            print(p.stdout[-2000:], p.stderr[-3000:]); continue
        r = json.loads(out[-1][7:]); rows.append(r)
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    env = (f"CPU: {platform.processor()} | {os.cpu_count()} logical cores | {platform.system()} {platform.release()} | "
           f"Python {platform.python_version()} | TensorFlow {tf.__version__}")
    import csv
    with open("costo_computacional.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open("costo_computacional.txt", "w", encoding="utf-8") as f:
        f.write(env + "\n\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n" + env)
    print("Saved costo_computacional.csv and costo_computacional.txt")


if __name__ == "__main__":
    main()
