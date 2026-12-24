FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    RAY_USAGE_STATS_ENABLED=0 OPENBLAS_NUM_THREADS=1
WORKDIR /work
RUN pip install --no-cache-dir "ray==2.56.0" "numpy==2.2.6" "prometheus-client==0.22.1" && \
    pip install --no-cache-dir "torch==2.7.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
COPY ray_ascend ray_ascend
COPY tests/__init__.py tests/test_capabilities.py tests/test_actor_survey.py tests/test_site_plan.py tests/test_workload_fit.py tests/test_cpu_pools.py tests/
COPY ci/cpu_runtime.py ci/test_cpu_runtime.py .
COPY ci/cpu_load.py ci/test_cpu_load.py .
COPY ci/cpu_batching.py ci/test_cpu_batching.py .
COPY ci/cpu_attention_table.py ci/test_cpu_attention_table.py ./
COPY ci/cpu_last_query.py ci/test_cpu_last_query.py .
COPY ci/cpu_cluster.py ci/cpu_sequence.py ci/test_cpu_sequence.py .
COPY ci/cpu_sandbox.py ci/cpu_harness.py ci/test_cpu_harness.py .
COPY ci/cpu_lease.py ci/test_cpu_lease.py .
COPY ci/cpu_shadow.py ci/test_cpu_shadow.py .
COPY ci/cpu_peer.py ci/test_cpu_peer.py .
COPY ci/cpu_metrics.py ci/cpu_quota.py ci/test_cpu_quota.py .
COPY ci/cpu_portfolio.py ci/test_cpu_portfolio.py .
COPY ci/cpu_trajectory.py ci/test_cpu_trajectory.py .
COPY ci/cpu_control.py ci/test_cpu_control.py .
COPY ci/cpu_recovery.py ci/cpu_tenants.py ci/test_cpu_tenants.py .
RUN python -m unittest -v tests.test_capabilities tests.test_actor_survey tests.test_site_plan tests.test_workload_fit tests.test_cpu_pools test_cpu_sequence test_cpu_last_query test_cpu_attention_table test_cpu_harness test_cpu_lease test_cpu_shadow test_cpu_portfolio test_cpu_quota test_cpu_trajectory test_cpu_control test_cpu_tenants test_cpu_batching test_cpu_peer test_cpu_load test_cpu_runtime
