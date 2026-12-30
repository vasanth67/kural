#!/usr/bin/env bash
# Create a local cluster (if needed), then build and deploy Kural to it.
# Needs docker, kind and kubectl.
set -euo pipefail
cd "$(dirname "$0")/.."
METRICS_SERVER=v0.8.0
k() { kubectl --context kind-kural "$@"; }

kind get clusters 2>/dev/null | grep -qx kural || kind create cluster --config deploy/kind.yaml --wait 90s

# A new tag for every build, so Kubernetes sees a change and rolls it out.
tag=kural:$(date +%Y%m%d%H%M%S)
docker build -t "$tag" .
kind load docker-image "$tag" --name kural

# The autoscaler gets CPU figures from metrics-server. The flag is only for kind,
# whose nodes have self-signed certificates.
if ! k -n kube-system get deployment metrics-server >/dev/null 2>&1; then
  k apply -f "https://github.com/kubernetes-sigs/metrics-server/releases/download/$METRICS_SERVER/components.yaml"
  k -n kube-system patch deployment metrics-server --type json \
    -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
fi

kubectl kustomize deploy/k8s | sed "s|image: kural:dev|image: $tag|" | k apply -f -
k -n kural rollout status deployment/kural --timeout 180s
echo "Kural is running at http://127.0.0.1:8090"
