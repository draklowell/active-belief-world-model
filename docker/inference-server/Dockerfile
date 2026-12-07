ARG VLLM_OMNI_IMAGE=vllm/vllm-omni:v0.30.0
FROM ${VLLM_OMNI_IMAGE}

RUN python3 -m pip install --no-cache-dir python-decouple==3.8

COPY --chmod=0755 serve.py /opt/inference-server/serve.py

EXPOSE 8000 8001

ENTRYPOINT ["python3", "/opt/inference-server/serve.py"]
