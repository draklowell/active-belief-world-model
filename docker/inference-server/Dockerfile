ARG VLLM_OMNI_IMAGE=vllm/vllm-omni:v0.30.0
FROM ${VLLM_OMNI_IMAGE}

COPY --chmod=0755 entrypoint.sh /opt/inference-server/entrypoint.sh

EXPOSE 8000 8001

ENTRYPOINT ["/opt/inference-server/entrypoint.sh"]
